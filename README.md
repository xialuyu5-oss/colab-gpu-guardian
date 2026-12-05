# colab-gpu-guardian

**English** | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

> **Joint participation.** ChatGPT, Grok Build, Devin, and Antigravity worked on this project together. The maintainer set the goals, reviewed the results, and decided what to keep. This is an independent project, not an official product of OpenAI, xAI, Cognition, or Google.

![GPU Guardian overview: grab, heartbeat, cost guard, and release around a GPU](docs/images/colab-guardian-map.jpg)

*Overview illustration, not a screenshot of Colab. The diagram under it is the order the policy actually uses.*

![The cost guard answers before a GPU is kept, released, or grabbed](docs/diagrams/cost-guard.svg)

A configurable kit for **grabbing a Google Colab GPU, keeping the session alive, cutting spend before it runs away, deploying vLLM, and watching throughput**. It includes a selection guide for `Qwen4-35B-A3B` and for multi-GPU inference.

> The tension it is built for: an unattended machine should grab a GPU, reconnect after a drop, and keep a 60-second heartbeat inside and outside the session, without burning the account while nobody is using it.

## How a tick is decided

```mermaid
flowchart TD
    T["Poll on a timer (60s heartbeat / 30s grab)"] --> S{"Managed GPU session?"}
    S -- "Orphan compute" --> AD["adopt_orphan.py claims it"] --> CG
    S -- "Yes" --> HB["remote_heartbeat.py\nwrite /content/client_hb and scrape /metrics"]
    HB --> CG{"Cost guard\nbalance at or above the floor, and today's spend under the cap?"}
    S -- "No" --> CG0{"Cost guard open?"}

    CG -- "Over limit" --> RB["RELEASE_BUDGET: stop now\nstate -> HALTED_BUDGET"]
    CG0 -- "Over limit" --> WB["WAIT_BUDGET: stop grabbing"]

    CG -- "Open" --> MD{"Past the duration cap or outside working hours?"}
    MD -- "Yes, and no active request (or grace ignored)" --> RS["RELEASE_SCHEDULE / RELEASE_MAX_DURATION"]
    MD -- "No" --> ID{"Idle release is on, and\nidle_minutes passed with no request and no new tokens?"}
    ID -- "Yes" --> RI["RELEASE_IDLE\nstate -> STANDBY_IDLE (do not grab again)"]
    ID -- "No" --> KA["KEEPALIVE: check the public tunnel\nredeploy if it is unhealthy"]

    CG0 -- "Open" --> ST{"STANDBY_IDLE, or outside working hours?"}
    ST -- "Yes" --> WS["WAIT_STANDBY / WAIT_SCHEDULE"]
    ST -- "No" --> GR["GRAB: walk gpu.order\non success, deploy_vllm_remote.py and a Cloudflare tunnel"]
```

## Four built-in presets, plus the default mix

Switch by editing `config/config.local.json` or by passing `-Preset <name>`:

| Mode / preset | Use it when | Window (`09:00–23:30`) | Idle release (`45m`) | Balance and daily cap |
|---|---|---|---|---|
| **`hybrid`** (default, `config.example.json`) | Day-to-day work that should stay responsive and cheap | On (an active request can wait out the window) | On (after stop, `STANDBY_IDLE` blocks a grab loop) | Always on |
| **`always_on`** (`-Preset always_on`) | A long-lived service or a soak test | Off | Off | **Still on** (floor, daily budget, and a per-session cap) |
| **`idle_stop`** (`-Preset idle_stop`) | Open it to work, and let it stop if you forget | Off | On (no inference for 45 minutes releases the GPU) | Always on |
| **`work_hours`** (`-Preset work_hours`) | Daytime only, released overnight | On (a new window clears standby and grabs again) | Off (kept alive for the whole window) | Always on |

### Four spend rails (Cost Guard)

1. **Balance floor (`min_compute_units_balance`).** When `colab usage` drops below the floor (default `200.0`), the session stops, the state becomes `HALTED_BUDGET`, and further grabs are refused.
2. **Daily cap (`max_daily_compute_units`).** Spend is tracked on the local date. A top-up during the day is recognized, so it is not mistaken for a reset. The default cap is `120.0`.
3. **Idle release, then a lock against grabbing it straight back (`idle_auto_release`).** Each heartbeat reads vLLM `/metrics` for `running`, `waiting`, and the token counters. With no active request and no new tokens for `idle_minutes`, the GPU is released and the state becomes `STANDBY_IDLE`. It does not grab again 30 seconds later. Grabbing resumes on `--wake`, or when the next scheduled window opens.
4. **Grace for a live request (`grace_if_active_requests`) and a maximum continuous run (`max_session_hours`).** If the window ends while a request is still streaming, the session waits for that request, then releases. A single instance past the maximum runtime is reclaimed.

## Start here (Windows + `colab-cli`)

### Before you run it

1. Install and sign in to the official [colab-cli](https://pypi.org/project/google-colab-cli/), so `colab usage` and `colab sessions` work in the terminal.
2. Install **Python 3.10+** and **PowerShell 5.1+**.

### Five steps

```powershell
# 1. Clone
git clone https://github.com/xialuyu5-oss/colab-gpu-guardian.git
cd colab-gpu-guardian

# 2. Local config. config.local.json is gitignored.
copy config\config.example.json config\config.local.json

# 3. Check that the config parses
python scripts\policy_engine.py --config config\config.local.json --validate

# 4. One dry-run tick. This does not buy or stop a GPU.
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\colab_guardian.ps1 -Once -DryRun

# 5. Start the daemon, or pass -Preset always_on / idle_stop / work_hours
scripts\windows\start-guardian.cmd
```

### Commands you will actually use

- **Wake a standby session** (`STANDBY_IDLE` may grab again):

  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\colab_guardian.ps1 -Wake -Once
  ```

- **Stop the daemon.** The second form also releases the Colab GPU:

  ```cmd
  scripts\windows\stop-guardian.cmd
  scripts\windows\stop-guardian.cmd --release
  ```

- **Register a sign-in task:**

  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\install-task.ps1 -TaskName "ColabGpuGuardian"
  ```

## Live inference board (`/metrics` follow mode)

This does not take the Colab Jupyter kernel. Every 2 seconds it reads the current public tunnel from `endpoint.json` and pulls Prometheus `/metrics`:

```cmd
scripts\windows\watch-metrics.cmd
```

The board shows:

- `Running` / `Waiting`, and a bar for KV pool use
- Instant input and output `tok/s`, plus cumulative `cached` and `computed` prompt tokens
- Prefix-cache hit rate, and MTP speculative-decode acceptance (`tok/step`)
- TTFT, inter-token latency, and the last eight active windows

Extra flags: `--interval 1`, `--once`, `--scroll`, `--url https://...`.

## Config and which model fits

- Fields live in [`config/config.example.json`](config/config.example.json) and [`config/presets/`](config/presets/).
- Model choice for **Colab G4 / A100 / L4** and for a **local 2×RTX 3090 NVLink** pair (standard and unrestricted builds), including Engram CPU offload and a concurrency memory estimate, is in [**`docs/MODEL_SELECTION_GUIDE.md`**](docs/MODEL_SELECTION_GUIDE.md).

## Layout

```text
colab-gpu-guardian/
├── config/
│   ├── config.example.json          # default hybrid config
│   └── presets/
│       ├── always_on.json           # stay up
│       ├── idle_stop.json           # release when idle
│       └── work_hours.json          # working-hours window
├── docs/
│   └── MODEL_SELECTION_GUIDE.md     # Colab and dual 3090 NVLink notes
├── scripts/
│   ├── policy_engine.py             # policy, schedule, and budget state machine
│   ├── deploy_vllm_remote.py        # config-driven remote deploy, with PTX fallback
│   ├── remote_heartbeat.py          # 60s kernel heartbeat and /metrics sample
│   ├── adopt_orphan.py              # claim an orphan Colab GPU
│   ├── watch_metrics.py             # terminal follow mode for /metrics
│   ├── colab_guardian.ps1           # Windows daemon loop
│   └── windows/                     # start, stop, sign-in task, metrics entry
└── tests/
    └── test_policy_engine.py        # state machine, midnight window, budget halt, no grab loop
```

## Tests

```powershell
python -m unittest discover -s tests -v
```
