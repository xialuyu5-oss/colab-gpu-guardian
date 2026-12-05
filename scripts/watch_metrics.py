#!/usr/bin/env python3
"""Real-time Prometheus /metrics follower for Colab vLLM deployments."""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

DEFAULT_ENDPOINT_PATH = os.path.expanduser("~/.colab-gpu-guardian/endpoint.json")
METRIC_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[+-]?Inf|NaN)\s*$"
)
LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"])*)"')


def configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def load_endpoint_config(cfg_path: str) -> dict:
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def parse_prometheus(text: str) -> list[tuple[str, dict[str, str], float]]:
    samples: list[tuple[str, dict[str, str], float]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = METRIC_LINE_RE.match(line)
        if not m:
            continue
        name, label_str, val_str = m.groups()
        try:
            val = float(val_str)
        except ValueError:
            continue
        labels: dict[str, str] = {}
        if label_str:
            for lk, lv in LABEL_RE.findall(label_str):
                labels[lk] = lv
        samples.append((name, labels, val))
    return samples


def sum_metric(
    samples: list[tuple[str, dict[str, str], float]],
    name: str,
    label_filter: dict[str, str] | None = None,
) -> float:
    total = 0.0
    for s_name, s_labels, val in samples:
        if s_name != name:
            continue
        if label_filter and any(s_labels.get(k) != v for k, v in label_filter.items()):
            continue
        if val == val:
            total += val
    return total


def max_metric(samples: list[tuple[str, dict[str, str], float]], name: str) -> float:
    vals = [v for n, _, v in samples if n == name and v == v]
    return max(vals) if vals else 0.0


def extract_snapshot(samples: list[tuple[str, dict[str, str], float]]) -> dict[str, float]:
    prompt_total = sum_metric(samples, "vllm:prompt_tokens_total")
    cached_tokens = sum_metric(samples, "vllm:prompt_tokens_by_source_total", {"source": "local_cache_hit"})
    computed_tokens = sum_metric(samples, "vllm:prompt_tokens_by_source_total", {"source": "local_compute"})
    if cached_tokens == 0.0:
        cached_tokens = sum_metric(samples, "vllm:prompt_tokens_cached_total")
    if computed_tokens == 0.0 and prompt_total >= cached_tokens:
        computed_tokens = prompt_total - cached_tokens

    return {
        "running": sum_metric(samples, "vllm:num_requests_running"),
        "waiting": sum_metric(samples, "vllm:num_requests_waiting"),
        "kv_perc": max_metric(samples, "vllm:kv_cache_usage_perc") * 100.0,
        "prompt_tokens": prompt_total,
        "prompt_cached": cached_tokens,
        "prompt_computed": computed_tokens,
        "gen_tokens": sum_metric(samples, "vllm:generation_tokens_total"),
        "prefix_queries": sum_metric(samples, "vllm:prefix_cache_queries_total"),
        "prefix_hits": sum_metric(samples, "vllm:prefix_cache_hits_total"),
        "spec_accepted": sum_metric(samples, "vllm:spec_decode_num_accepted_tokens_total"),
        "spec_verified": sum_metric(samples, "vllm:spec_decode_num_verified_tokens_total"),
        "ttft_sum": sum_metric(samples, "vllm:time_to_first_token_seconds_sum"),
        "ttft_cnt": sum_metric(samples, "vllm:time_to_first_token_seconds_count"),
        "itl_sum": sum_metric(samples, "vllm:inter_token_latency_seconds_sum"),
        "itl_cnt": sum_metric(samples, "vllm:inter_token_latency_seconds_count"),
        "e2e_sum": sum_metric(samples, "vllm:e2e_request_latency_seconds_sum"),
        "e2e_cnt": sum_metric(samples, "vllm:e2e_request_latency_seconds_count"),
    }


def fmt_num(val: float) -> str:
    if val >= 1_000_000:
        return f"{val / 1_000_000:.2f}M"
    if val >= 10_000:
        return f"{val / 1_000:.1f}K"
    return f"{int(round(val)):,}"


def pct(num: float, den: float) -> float:
    return (num / den * 100.0) if den > 0 else 0.0


def progress_bar(perc: float, width: int = 20) -> str:
    clamped = max(0.0, min(100.0, perc))
    filled = int(round(clamped / 100.0 * width))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def fetch_metrics(base_url: str, timeout: float) -> tuple[str, float]:
    url = base_url.rstrip("/") + "/metrics"
    req = urllib.request.Request(url, headers={"User-Agent": "colab-gpu-guardian-watch/1.0"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    ms = (time.perf_counter() - t0) * 1000.0
    return raw, ms


def format_dashboard(
    cfg: dict,
    base_url: str,
    poll_ms: float,
    curr: dict[str, float],
    prev: dict[str, float] | None,
    dt: float,
    history: deque[str],
    interval: float,
) -> tuple[str, str | None]:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    session = cfg.get("session") or "-"
    gpu = cfg.get("gpu") or "-"
    model = cfg.get("model") or "vllm-model"

    cum_hit_pct = pct(curr["prefix_hits"], curr["prefix_queries"])
    cum_mtp_pct = pct(curr["spec_accepted"], curr["spec_verified"])
    cum_mtp_step = 1.0 + (curr["spec_accepted"] / curr["spec_verified"]) if curr["spec_verified"] > 0 else 1.0
    cum_ttft = (curr["ttft_sum"] / curr["ttft_cnt"]) if curr["ttft_cnt"] > 0 else 0.0
    cum_itl_ms = (curr["itl_sum"] / curr["itl_cnt"] * 1000.0) if curr["itl_cnt"] > 0 else 0.0
    cum_e2e = (curr["e2e_sum"] / curr["e2e_cnt"]) if curr["e2e_cnt"] > 0 else 0.0
    cum_eff_tps = (curr["gen_tokens"] / curr["itl_sum"]) if curr["itl_sum"] > 0 else 0.0

    d_prompt = d_gen = d_queries = d_hits = d_reqs = d_ttft_sum = d_ttft_cnt = 0.0
    p_tps = g_tps = win_hit_pct = win_ttft = 0.0
    has_delta = prev is not None and dt > 0

    if has_delta and prev is not None:
        d_prompt = max(0.0, curr["prompt_tokens"] - prev["prompt_tokens"])
        d_gen = max(0.0, curr["gen_tokens"] - prev["gen_tokens"])
        d_queries = max(0.0, curr["prefix_queries"] - prev["prefix_queries"])
        d_hits = max(0.0, curr["prefix_hits"] - prev["prefix_hits"])
        d_reqs = max(0.0, curr["e2e_cnt"] - prev["e2e_cnt"])
        d_ttft_sum = max(0.0, curr["ttft_sum"] - prev["ttft_sum"])
        d_ttft_cnt = max(0.0, curr["ttft_cnt"] - prev["ttft_cnt"])

        p_tps = d_prompt / dt
        g_tps = d_gen / dt
        win_hit_pct = pct(d_hits, d_queries)
        win_ttft = (d_ttft_sum / d_ttft_cnt) if d_ttft_cnt > 0 else 0.0

    active_line = None
    if has_delta and (d_prompt > 0 or d_gen > 0 or d_reqs > 0):
        hit_label = f"{win_hit_pct:5.1f}%" if d_queries > 0 else "  --  "
        ttft_label = f"{win_ttft:.2f}s" if d_ttft_cnt > 0 else "  -- "
        active_line = (
            f"  {datetime.now().strftime('%H:%M:%S')} | "
            f"+reqs={int(d_reqs):<2d} | in={fmt_num(d_prompt):>7s} (hit {hit_label}) | "
            f"out={fmt_num(d_gen):>6s} ({g_tps:6.1f} tok/s) | TTFT={ttft_label} | KV={curr['kv_perc']:4.1f}%"
        )

    lines = [
        "=" * 84,
        f"  Colab vLLM Live Metrics Follow  |  {now_str}  |  Interval: {interval:.1f}s",
        "=" * 84,
        f"  Session: {session} ({gpu})  |  Model: {model}  |  Poll: {poll_ms:.0f} ms",
        f"  Tunnel : {base_url}",
        "-" * 84,
        f"  [Concurrency & KV]  Running: {int(curr['running']):<3d}  |  Waiting: {int(curr['waiting']):<3d}  |  KV Pool: {progress_bar(curr['kv_perc'])} {curr['kv_perc']:5.1f}%",
        f"  [Instant Speed   ]  Prompt: {p_tps:8.1f} tok/s  |  Gen: {g_tps:7.1f} tok/s  |  Win Hit: {(f'{win_hit_pct:5.1f}%' if d_queries > 0 else '  --  ')}",
        f"  [Total Tokens    ]  Prompt: {fmt_num(curr['prompt_tokens']):>9s} (cached {fmt_num(curr['prompt_cached'])} / computed {fmt_num(curr['prompt_computed'])}) | Gen: {fmt_num(curr['gen_tokens']):>8s}",
        f"  [Cache & Spec    ]  Prefix Hit: {cum_hit_pct:5.2f}%  |  MTP Accept: {cum_mtp_pct:5.2f}% ({cum_mtp_step:.2f} tok/step)",
        f"  [Latency & Reqs  ]  Completed: {int(curr['e2e_cnt']):,}  |  Avg TTFT: {cum_ttft:.2f}s | ITL: {cum_itl_ms:.1f}ms (~{cum_eff_tps:.1f} tok/s) | E2E: {cum_e2e:.2f}s",
        "-" * 84,
        "  [Recent Activity] (Ctrl+C to exit)",
    ]
    if history:
        lines.extend(history)
    else:
        lines.append("  (Waiting for inference traffic...)")
    return "\n".join(lines), active_line


def clear_screen() -> None:
    if sys.stdout.isatty():
        sys.stdout.write("\x1b[2J\x1b[H")
        sys.stdout.flush()


def main() -> int:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Live /metrics follower for Colab vLLM deployments")
    parser.add_argument("--config", default=DEFAULT_ENDPOINT_PATH, help="Path to endpoint JSON")
    parser.add_argument("--url", default="", help="Override tunnel base URL")
    parser.add_argument("--interval", type=float, default=2.0, help="Poll interval in seconds")
    parser.add_argument("--timeout", type=float, default=10.0, help="HTTP request timeout in seconds")
    parser.add_argument("--once", action="store_true", help="Fetch once and exit")
    parser.add_argument("--samples", type=int, default=0, help="Stop after N polls (0 = infinite)")
    parser.add_argument("--scroll", action="store_true", help="Append output without clearing screen")
    args = parser.parse_args()

    prev: dict[str, float] | None = None
    prev_t = 0.0
    history: deque[str] = deque(maxlen=8)
    count = 0

    try:
        while True:
            cfg = load_endpoint_config(args.config)
            base_url = (args.url or cfg.get("base_url") or "").strip()
            now_t = time.perf_counter()

            if not base_url:
                if not args.scroll:
                    clear_screen()
                print(f"[{datetime.now().strftime('%H:%M:%S')}] Waiting for base_url in {args.config} ...")
            else:
                try:
                    raw, poll_ms = fetch_metrics(base_url, args.timeout)
                    samples = parse_prometheus(raw)
                    curr = extract_snapshot(samples)

                    if prev is not None and curr["prompt_tokens"] < prev["prompt_tokens"]:
                        prev = None
                        history.clear()

                    dt = now_t - prev_t if prev is not None else 0.0
                    screen, active_line = format_dashboard(
                        cfg, base_url, poll_ms, curr, prev, dt, history, args.interval
                    )
                    if active_line:
                        history.append(active_line)
                        screen, _ = format_dashboard(
                            cfg, base_url, poll_ms, curr, prev, dt, history, args.interval
                        )

                    if not args.scroll:
                        clear_screen()
                    print(screen, flush=True)
                    prev = curr
                    prev_t = now_t
                except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
                    if not args.scroll:
                        clear_screen()
                    print(
                        f"[{datetime.now().strftime('%H:%M:%S')}] Tunnel /metrics unreachable ({base_url}): {exc}",
                        flush=True,
                    )

            count += 1
            if args.once or (args.samples > 0 and count >= args.samples):
                break
            time.sleep(max(0.5, args.interval))
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
