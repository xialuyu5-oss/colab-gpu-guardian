#!/usr/bin/env python3
"""Policy, schedule, and anti-burn cost-guard engine for colab-gpu-guardian."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import os
import re
import sys
import time
from typing import Any


VALID_MODES = {"hybrid", "always_on", "idle_stop", "work_hours"}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def load_json(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def load_config(
    config_path: str,
    preset_name: str | None = None,
    presets_dir: str | None = None,
) -> dict[str, Any]:
    cfg = load_json(config_path)
    if preset_name:
        if not presets_dir:
            presets_dir = os.path.join(os.path.dirname(os.path.abspath(config_path)), "presets")
        preset_file = os.path.join(presets_dir, f"{preset_name}.json")
        if not os.path.exists(preset_file):
            raise FileNotFoundError(f"Preset not found: {preset_file}")
        cfg = deep_merge(cfg, load_json(preset_file))
    return cfg


def validate_config(cfg: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    gpu = cfg.get("gpu", {})
    if not isinstance(gpu.get("order"), list) or not gpu["order"]:
        errs.append("gpu.order must be a non-empty list")
    if float(gpu.get("keepalive_seconds", 0)) < 10:
        errs.append("gpu.keepalive_seconds must be >= 10")
    if float(gpu.get("grab_retry_seconds", 0)) < 5:
        errs.append("gpu.grab_retry_seconds must be >= 5")

    model = cfg.get("model", {})
    if not model.get("repo_id"):
        errs.append("model.repo_id is required")
    if not model.get("served_model_name"):
        errs.append("model.served_model_name is required")
    port = int(model.get("port", 8000))
    if not (1 <= port <= 65535):
        errs.append("model.port must be in 1..65535")

    keepalive = cfg.get("keepalive", {})
    if keepalive.get("mode") not in VALID_MODES:
        errs.append(f"keepalive.mode must be one of {sorted(VALID_MODES)}")

    sched = keepalive.get("schedule", {})
    for idx, win in enumerate(sched.get("windows", [])):
        days = win.get("days", [])
        if not isinstance(days, list) or any(d not in (1, 2, 3, 4, 5, 6, 7) for d in days):
            errs.append(f"keepalive.schedule.windows[{idx}].days must contain integers 1..7")
        for key in ("start", "end"):
            val = str(win.get(key, ""))
            if not re.match(r"^\d{2}:\d{2}$", val):
                errs.append(f"keepalive.schedule.windows[{idx}].{key} must be HH:MM")
            else:
                hh, mm = int(val[:2]), int(val[3:])
                if hh > 23 or mm > 59:
                    errs.append(f"keepalive.schedule.windows[{idx}].{key} out of range")

    cg = cfg.get("cost_guard", {})
    if float(cg.get("min_compute_units_balance", 0)) < 0:
        errs.append("cost_guard.min_compute_units_balance must be >= 0")
    if float(cg.get("max_daily_compute_units", 0)) < 0:
        errs.append("cost_guard.max_daily_compute_units must be >= 0")
    if float(cg.get("max_session_hours", 0)) < 0:
        errs.append("cost_guard.max_session_hours must be >= 0")
    idle = cg.get("idle_auto_release", {})
    if idle.get("enabled", False) and float(idle.get("idle_minutes", 0)) < 1:
        errs.append("cost_guard.idle_auto_release.idle_minutes must be >= 1")
    return errs


def _parse_hhmm(hhmm: str) -> int:
    return int(hhmm[:2]) * 60 + int(hhmm[3:5])


def is_within_schedule(schedule_cfg: dict[str, Any], now_ts: float) -> tuple[bool, str | None]:
    if not schedule_cfg.get("enabled", False):
        return True, None
    tz_hours = float(schedule_cfg.get("timezone_offset_hours", 8))
    tz = timezone(timedelta(hours=tz_hours))
    dt = datetime.fromtimestamp(now_ts, tz=tz)
    cur_min = dt.hour * 60 + dt.minute
    weekday = dt.isoweekday()
    prev_dt = dt - timedelta(days=1)
    prev_weekday = prev_dt.isoweekday()

    for idx, win in enumerate(schedule_cfg.get("windows", [])):
        days = set(win.get("days", [1, 2, 3, 4, 5, 6, 7]))
        start_s = str(win.get("start", "00:00"))
        end_s = str(win.get("end", "23:59"))
        start_min = _parse_hhmm(start_s)
        end_min = _parse_hhmm(end_s)

        if start_min == end_min:
            if weekday in days:
                return True, f"{dt.date().isoformat()}#{idx}@{start_s}-{end_s}"
        elif start_min < end_min:
            if weekday in days and start_min <= cur_min < end_min:
                return True, f"{dt.date().isoformat()}#{idx}@{start_s}-{end_s}"
        else:
            # Cross-midnight window, e.g., 22:00 - 02:00
            if weekday in days and cur_min >= start_min:
                return True, f"{dt.date().isoformat()}#{idx}@{start_s}-{end_s}"
            if prev_weekday in days and cur_min < end_min:
                return True, f"{prev_dt.date().isoformat()}#{idx}@{start_s}-{end_s}"

    return False, None


def parse_colab_usage(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "balance": None,
        "usage_rate": None,
        "active_assignments": None,
    }
    if not text:
        return out
    m_bal = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", text, re.IGNORECASE)
    if m_bal:
        out["balance"] = float(m_bal.group(1))
    m_rate = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)", text, re.IGNORECASE)
    if m_rate:
        out["usage_rate"] = float(m_rate.group(1))
    m_act = re.search(r"Active assignments:\s*(\d+)", text, re.IGNORECASE)
    if m_act:
        out["active_assignments"] = int(m_act.group(1))
    return out


def default_state() -> dict[str, Any]:
    return {
        "status": "ACTIVE",
        "session_name": None,
        "session_started_at": None,
        "last_activity_at": None,
        "last_total_tokens": None,
        "budget_day": None,
        "day_start_balance": None,
        "last_seen_balance": None,
        "daily_units_spent": 0.0,
        "last_window_key": None,
        "low_balance_alerted": False,
        "last_action": None,
        "last_reason": None,
        "updated_at": None,
    }


def evaluate_policy(
    cfg: dict[str, Any],
    state: dict[str, Any],
    now_ts: float,
    has_session: bool,
    usage_info: dict[str, Any] | None = None,
    metrics_info: dict[str, Any] | None = None,
    session_name: str = "",
) -> dict[str, Any]:
    ns = deep_merge(default_state(), state or {})
    keepalive_cfg = cfg.get("keepalive", {})
    sched_cfg = keepalive_cfg.get("schedule", {})
    cost_guard = cfg.get("cost_guard", {})
    cost_enabled = bool(cost_guard.get("enabled", True))
    idle_cfg = cost_guard.get("idle_auto_release", {})

    tz_hours = float(sched_cfg.get("timezone_offset_hours", 8))
    tz = timezone(timedelta(hours=tz_hours))
    today = datetime.fromtimestamp(now_ts, tz=tz).strftime("%Y-%m-%d")

    balance = (usage_info or {}).get("balance")
    if ns.get("budget_day") != today:
        ns["budget_day"] = today
        ns["day_start_balance"] = balance
        ns["daily_units_spent"] = 0.0
        ns["low_balance_alerted"] = False
    elif balance is not None:
        if ns.get("day_start_balance") is None:
            ns["day_start_balance"] = balance
        prev_bal = ns.get("last_seen_balance")
        if prev_bal is not None and balance > prev_bal + 0.05:
            # Handle mid-day compute unit top-ups without losing spent tally.
            ns["day_start_balance"] = float(ns["day_start_balance"]) + (balance - prev_bal)
        ns["daily_units_spent"] = round(max(0.0, float(ns["day_start_balance"]) - balance), 4)

    if balance is not None:
        ns["last_seen_balance"] = balance

    running = int((metrics_info or {}).get("running", 0) or 0)
    waiting = int((metrics_info or {}).get("waiting", 0) or 0)
    active_requests = running > 0 or waiting > 0

    cur_tokens: int | None = None
    if metrics_info and (
        metrics_info.get("prompt_tokens") is not None or metrics_info.get("gen_tokens") is not None
    ):
        cur_tokens = int(metrics_info.get("prompt_tokens") or 0) + int(metrics_info.get("gen_tokens") or 0)

    if has_session:
        is_new_session = (
            ns.get("session_started_at") is None
            or (session_name and ns.get("session_name") != session_name)
        )
        if is_new_session:
            ns["session_name"] = session_name or ns.get("session_name")
            ns["session_started_at"] = now_ts
            ns["last_activity_at"] = now_ts
            ns["last_total_tokens"] = cur_tokens
        else:
            prev_tokens = ns.get("last_total_tokens")
            if active_requests or (
                cur_tokens is not None and prev_tokens is not None and cur_tokens != prev_tokens
            ):
                ns["last_activity_at"] = now_ts
            if cur_tokens is not None:
                ns["last_total_tokens"] = cur_tokens
            if ns.get("last_activity_at") is None:
                ns["last_activity_at"] = now_ts
    else:
        ns["session_name"] = None
        ns["session_started_at"] = None
        ns["last_total_tokens"] = None

    sched_enabled = bool(sched_cfg.get("enabled", False))
    in_window, win_key = is_within_schedule(sched_cfg, now_ts) if sched_enabled else (True, None)

    if sched_enabled and in_window and win_key and win_key != ns.get("last_window_key"):
        ns["last_window_key"] = win_key
        if sched_cfg.get("reset_standby_on_new_window", True) and ns.get("status") in (
            "STANDBY_SCHEDULE",
            "STANDBY_IDLE",
        ):
            ns["status"] = "ACTIVE"

    if not has_session and sched_enabled and in_window and ns.get("status") == "STANDBY_SCHEDULE":
        ns["status"] = "ACTIVE"

    alert: str | None = None
    alert_thresh = float(cost_guard.get("alert_balance_threshold", 0) or 0)
    if cost_enabled and balance is not None and alert_thresh > 0 and balance <= alert_thresh:
        if not ns.get("low_balance_alerted"):
            alert = f"Colab balance low: {balance:.2f} <= alert threshold {alert_thresh:.2f}"
            ns["low_balance_alerted"] = True

    def finalize(action: str, reason: str) -> dict[str, Any]:
        ns["last_action"] = action
        ns["last_reason"] = reason
        ns["updated_at"] = now_ts
        return {"action": action, "reason": reason, "next_state": ns, "alert": alert}

    # 1. Hard budget circuit breakers (always override keepalive).
    if cost_enabled:
        min_bal = float(cost_guard.get("min_compute_units_balance", 0) or 0)
        if balance is not None and min_bal > 0 and balance < min_bal:
            ns["status"] = "HALTED_BUDGET"
            return finalize(
                "RELEASE_BUDGET" if has_session else "WAIT_BUDGET",
                f"balance {balance:.2f} < min_compute_units_balance {min_bal:.2f}",
            )

        max_daily = float(cost_guard.get("max_daily_compute_units", 0) or 0)
        if max_daily > 0 and float(ns.get("daily_units_spent", 0.0)) >= max_daily:
            ns["status"] = "HALTED_BUDGET"
            return finalize(
                "RELEASE_BUDGET" if has_session else "WAIT_BUDGET",
                f"daily_units_spent {ns['daily_units_spent']:.2f} >= max_daily_compute_units {max_daily:.2f}",
            )

        if ns.get("status") == "HALTED_BUDGET":
            ns["status"] = "ACTIVE"

    # 2. Session active checks.
    if has_session:
        max_hours = float(cost_guard.get("max_session_hours", 0) or 0)
        if cost_enabled and max_hours > 0 and ns.get("session_started_at") is not None:
            uptime_h = (now_ts - float(ns["session_started_at"])) / 3600.0
            if uptime_h >= max_hours:
                ns["status"] = "STANDBY_IDLE" if idle_cfg.get("enabled", False) else "ACTIVE"
                return finalize(
                    "RELEASE_MAX_DURATION",
                    f"session uptime {uptime_h:.2f}h >= max_session_hours {max_hours:.2f}h",
                )

        if sched_enabled and not in_window and sched_cfg.get("auto_release_outside_window", True):
            if sched_cfg.get("grace_if_active_requests", True) and active_requests:
                ns["status"] = "ACTIVE"
                return finalize("KEEPALIVE", "outside_schedule_grace_active_requests")
            ns["status"] = "STANDBY_SCHEDULE"
            return finalize("RELEASE_SCHEDULE", "outside configured schedule window")

        if cost_enabled and idle_cfg.get("enabled", False):
            idle_min = float(idle_cfg.get("idle_minutes", 45) or 45)
            idle_elapsed_min = (now_ts - float(ns.get("last_activity_at") or now_ts)) / 60.0
            if not active_requests and idle_elapsed_min >= idle_min:
                if not idle_cfg.get("regrab_after_idle_release", False):
                    ns["status"] = "STANDBY_IDLE"
                return finalize(
                    "RELEASE_IDLE",
                    f"idle {idle_elapsed_min:.1f}m >= idle_minutes {idle_min:.1f}m",
                )

        ns["status"] = "ACTIVE"
        return finalize("KEEPALIVE", "session healthy and within policy")

    # 3. No active session checks (grab vs standby).
    if ns.get("status") == "STANDBY_IDLE" and not idle_cfg.get("regrab_after_idle_release", False):
        return finalize("WAIT_STANDBY", "released due to idle; awaiting --wake or next window")

    if sched_enabled and not in_window:
        ns["status"] = "STANDBY_SCHEDULE"
        return finalize("WAIT_SCHEDULE", "outside configured schedule window")

    if sched_enabled and in_window and not sched_cfg.get("auto_grab_in_window", True):
        return finalize("WAIT_STANDBY", "auto_grab_in_window is disabled")

    ns["status"] = "ACTIVE"
    return finalize("GRAB", "no active session and policy permits acquiring GPU")


def load_state(state_path: str) -> dict[str, Any]:
    if not state_path or not os.path.exists(state_path):
        return default_state()
    try:
        return deep_merge(default_state(), load_json(state_path))
    except Exception:
        return default_state()


def save_state(state_path: str, state: dict[str, Any]) -> None:
    parent = os.path.dirname(os.path.abspath(state_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = state_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, state_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate colab-gpu-guardian policy state.")
    parser.add_argument("--config", required=True, help="Path to config JSON")
    parser.add_argument("--preset", default="", help="Optional preset name (always_on, idle_stop, work_hours)")
    parser.add_argument("--state", default="", help="Override state JSON path")
    parser.add_argument("--validate", action="store_true", help="Validate config and exit")
    parser.add_argument("--print-merged", action="store_true", help="Print merged config JSON")
    parser.add_argument("--wake", action="store_true", help="Clear STANDBY_IDLE/STANDBY_SCHEDULE to ACTIVE")
    parser.add_argument("--status", action="store_true", help="Print current persisted state")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate action and update state file")
    parser.add_argument("--has-session", type=int, default=0, help="1 if GPU session active, else 0")
    parser.add_argument("--session-name", default="", help="Active session name")
    parser.add_argument("--usage-file", default="", help="Path to captured `colab usage` output")
    parser.add_argument("--metrics-json", default="", help="JSON string {running,waiting,prompt_tokens,gen_tokens}")
    parser.add_argument("--now", type=float, default=0.0, help="Override Unix timestamp for deterministic testing")
    args = parser.parse_args()

    cfg = load_config(args.config, args.preset or None)
    errs = validate_config(cfg)

    if args.validate:
        if errs:
            print(json.dumps({"valid": False, "errors": errs}, ensure_ascii=False, indent=2))
            return 1
        print(json.dumps({"valid": True, "mode": cfg["keepalive"]["mode"]}, ensure_ascii=False))
        return 0

    if errs:
        print(json.dumps({"error": "Invalid config", "details": errs}, ensure_ascii=False), file=sys.stderr)
        return 2

    if args.print_merged:
        print(json.dumps(cfg, ensure_ascii=False, indent=2))
        return 0

    state_path = os.path.expanduser(args.state or cfg["output"].get("state_path", "~/.colab-gpu-guardian/state.json"))
    state = load_state(state_path)

    if args.wake:
        if state.get("status") in ("STANDBY_IDLE", "STANDBY_SCHEDULE"):
            state["status"] = "ACTIVE"
        state["last_activity_at"] = time.time()
        save_state(state_path, state)
        print(json.dumps({"woken": True, "status": state["status"]}, ensure_ascii=False))
        return 0

    if args.status:
        print(json.dumps(state, ensure_ascii=False, indent=2))
        return 0

    if args.evaluate:
        now_ts = args.now if args.now > 0 else time.time()
        usage_info: dict[str, Any] = {}
        if args.usage_file and os.path.exists(args.usage_file):
            with open(args.usage_file, "r", encoding="utf-8", errors="replace") as uf:
                usage_info = parse_colab_usage(uf.read())
        metrics_info = json.loads(args.metrics_json) if args.metrics_json else None
        res = evaluate_policy(
            cfg=cfg,
            state=state,
            now_ts=now_ts,
            has_session=bool(args.has_session),
            usage_info=usage_info,
            metrics_info=metrics_info,
            session_name=args.session_name,
        )
        save_state(state_path, res["next_state"])
        print(json.dumps(res, ensure_ascii=False))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
