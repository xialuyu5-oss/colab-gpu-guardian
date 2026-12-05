#!/usr/bin/env python3
"""Unit tests for policy_engine.py covering presets, schedule windows, cost guard, and standby."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
sys.path.insert(0, SCRIPTS_DIR)

import policy_engine as pe  # noqa: E402


EXAMPLE_CFG = os.path.join(REPO_ROOT, "config", "config.example.json")
PRESETS_DIR = os.path.join(REPO_ROOT, "config", "presets")


def ts_bjt(year: int, month: int, day: int, hour: int, minute: int = 0) -> float:
    tz = timezone(timedelta(hours=8))
    return datetime(year, month, day, hour, minute, tzinfo=tz).timestamp()


class PolicyEngineTests(unittest.TestCase):
    def test_validate_example_and_all_presets(self) -> None:
        base = pe.load_config(EXAMPLE_CFG)
        self.assertEqual(pe.validate_config(base), [])
        for name in ("always_on", "idle_stop", "work_hours"):
            merged = pe.load_config(EXAMPLE_CFG, name, PRESETS_DIR)
            self.assertEqual(pe.validate_config(merged), [], msg=f"Preset {name} invalid")
            self.assertEqual(merged["keepalive"]["mode"], name)

    def test_cross_midnight_schedule_window(self) -> None:
        sched = {
            "enabled": True,
            "timezone_offset_hours": 8,
            "windows": [{"days": [1], "start": "22:00", "end": "02:00"}],  # Monday 22:00 -> Tuesday 02:00
        }
        # 2026-12-07 is Monday
        self.assertTrue(pe.is_within_schedule(sched, ts_bjt(2026, 12, 7, 23, 15))[0])
        # Tuesday 01:30 belongs to Monday's cross-midnight window
        in_win, win_key = pe.is_within_schedule(sched, ts_bjt(2026, 12, 8, 1, 30))
        self.assertTrue(in_win)
        self.assertTrue(str(win_key).startswith("2026-12-07#0"))
        # Tuesday 02:05 is outside
        self.assertFalse(pe.is_within_schedule(sched, ts_bjt(2026, 12, 8, 2, 5))[0])

    def test_idle_release_enters_standby_and_prevents_regrab_loop(self) -> None:
        cfg = pe.load_config(EXAMPLE_CFG, "idle_stop", PRESETS_DIR)
        t0 = ts_bjt(2026, 12, 5, 14, 0)
        usage = {"balance": 1000.0, "usage_rate": 12.35, "active_assignments": 1}
        metrics_idle = {"running": 0, "waiting": 0, "prompt_tokens": 5000, "gen_tokens": 200}

        # Tick 1: new session starts
        r1 = pe.evaluate_policy(cfg, pe.default_state(), t0, True, usage, metrics_idle, "llm-g4-1")
        self.assertEqual(r1["action"], "KEEPALIVE")

        # Tick 2: 20 min later, new tokens processed -> resets idle timer
        r2 = pe.evaluate_policy(
            cfg,
            r1["next_state"],
            t0 + 20 * 60,
            True,
            usage,
            {"running": 0, "waiting": 0, "prompt_tokens": 5500, "gen_tokens": 250},
            "llm-g4-1",
        )
        self.assertEqual(r2["action"], "KEEPALIVE")
        self.assertEqual(r2["next_state"]["last_activity_at"], t0 + 20 * 60)

        # Tick 3: 46 min after last activity with same token count -> RELEASE_IDLE
        r3 = pe.evaluate_policy(
            cfg,
            r2["next_state"],
            t0 + 66 * 60,
            True,
            usage,
            {"running": 0, "waiting": 0, "prompt_tokens": 5500, "gen_tokens": 250},
            "llm-g4-1",
        )
        self.assertEqual(r3["action"], "RELEASE_IDLE")
        self.assertEqual(r3["next_state"]["status"], "STANDBY_IDLE")

        # Tick 4: session is now gone; guardian MUST stay WAIT_STANDBY instead of grabbing again
        r4 = pe.evaluate_policy(
            cfg,
            r3["next_state"],
            t0 + 67 * 60,
            False,
            {"balance": 990.0, "usage_rate": 0.0, "active_assignments": 0},
            None,
        )
        self.assertEqual(r4["action"], "WAIT_STANDBY")

        # Tick 5: user wakes manually -> grabs GPU
        woken_state = dict(r4["next_state"])
        woken_state["status"] = "ACTIVE"
        r5 = pe.evaluate_policy(cfg, woken_state, t0 + 68 * 60, False, {"balance": 990.0}, None)
        self.assertEqual(r5["action"], "GRAB")

    def test_schedule_active_request_grace_and_new_window_wake(self) -> None:
        cfg = pe.load_config(EXAMPLE_CFG, "work_hours", PRESETS_DIR)
        t_in = ts_bjt(2026, 12, 5, 10, 0)
        usage = {"balance": 800.0}

        r_in = pe.evaluate_policy(
            cfg, pe.default_state(), t_in, True, usage, {"running": 1, "waiting": 0}, "llm-g4-1"
        )
        self.assertEqual(r_in["action"], "KEEPALIVE")

        # Outside window (23:40), but 1 request is still running -> grace keeps alive
        t_out_busy = ts_bjt(2026, 12, 5, 23, 40)
        r_grace = pe.evaluate_policy(
            cfg, r_in["next_state"], t_out_busy, True, usage, {"running": 1, "waiting": 0}, "llm-g4-1"
        )
        self.assertEqual(r_grace["action"], "KEEPALIVE")
        self.assertEqual(r_grace["reason"], "outside_schedule_grace_active_requests")

        # Request finished at 23:42 -> releases cleanly
        r_rel = pe.evaluate_policy(
            cfg, r_grace["next_state"], ts_bjt(2026, 12, 5, 23, 42), True, usage, {"running": 0, "waiting": 0}, "llm-g4-1"
        )
        self.assertEqual(r_rel["action"], "RELEASE_SCHEDULE")
        self.assertEqual(r_rel["next_state"]["status"], "STANDBY_SCHEDULE")

        # Next morning at 09:05 -> auto grabs again
        r_next = pe.evaluate_policy(
            cfg, r_rel["next_state"], ts_bjt(2026, 12, 6, 9, 5), False, {"balance": 790.0}, None
        )
        self.assertEqual(r_next["action"], "GRAB")

    def test_budget_circuit_breakers_and_low_balance_alert(self) -> None:
        cfg = pe.load_config(EXAMPLE_CFG, "always_on", PRESETS_DIR)
        t0 = ts_bjt(2026, 12, 5, 11, 0)

        # Start day with 350 units -> spend 100 -> crosses 300 alert threshold
        r1 = pe.evaluate_policy(cfg, pe.default_state(), t0, True, {"balance": 350.0}, None, "llm-g4-1")
        self.assertIsNone(r1["alert"])

        r2 = pe.evaluate_policy(cfg, r1["next_state"], t0 + 3600, True, {"balance": 290.0}, None, "llm-g4-1")
        self.assertIsNotNone(r2["alert"])
        self.assertEqual(r2["action"], "KEEPALIVE")

        # Hit min_compute_units_balance (< 200) -> immediate release
        r3 = pe.evaluate_policy(cfg, r2["next_state"], t0 + 7200, True, {"balance": 195.0}, None, "llm-g4-1")
        self.assertEqual(r3["action"], "RELEASE_BUDGET")
        self.assertEqual(r3["next_state"]["status"], "HALTED_BUDGET")

        # Without session stays WAIT_BUDGET
        r4 = pe.evaluate_policy(cfg, r3["next_state"], t0 + 7300, False, {"balance": 195.0}, None)
        self.assertEqual(r4["action"], "WAIT_BUDGET")

    def test_daily_budget_cap_and_max_session_duration(self) -> None:
        cfg = pe.load_config(EXAMPLE_CFG, "always_on", PRESETS_DIR)
        t0 = ts_bjt(2026, 12, 5, 1, 0)

        r1 = pe.evaluate_policy(cfg, pe.default_state(), t0, True, {"balance": 1000.0}, None, "llm-g4-1")
        # Spent 200 units today (max_daily_compute_units = 200 in always_on)
        r2 = pe.evaluate_policy(cfg, r1["next_state"], t0 + 5 * 3600, True, {"balance": 799.0}, None, "llm-g4-1")
        self.assertEqual(r2["action"], "RELEASE_BUDGET")

        # Next calendar day resets daily budget
        r3 = pe.evaluate_policy(cfg, r2["next_state"], ts_bjt(2026, 12, 6, 1, 0), False, {"balance": 799.0}, None)
        self.assertEqual(r3["action"], "GRAB")

        # Max session hours check (24h in always_on)
        r4 = pe.evaluate_policy(cfg, r3["next_state"], ts_bjt(2026, 12, 6, 1, 5), True, {"balance": 799.0}, None, "llm-g4-2")
        r5 = pe.evaluate_policy(cfg, r4["next_state"], ts_bjt(2026, 12, 7, 1, 10), True, {"balance": 750.0}, None, "llm-g4-2")
        self.assertEqual(r5["action"], "RELEASE_MAX_DURATION")

    def test_parse_colab_usage(self) -> None:
        raw = "Current balance: 1307.10 compute units\nUsage rate: 12.35/hr\nActive assignments: 1\n"
        parsed = pe.parse_colab_usage(raw)
        self.assertEqual(parsed["balance"], 1307.10)
        self.assertEqual(parsed["usage_rate"], 12.35)
        self.assertEqual(parsed["active_assignments"], 1)


if __name__ == "__main__":
    unittest.main()
