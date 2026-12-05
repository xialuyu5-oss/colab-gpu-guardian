# colab-gpu-guardian

[English](README.md) | **简体中文** | [日本語](README.ja.md)

> **共同参与。** 本项目由 ChatGPT、Grok Build、Devin 与 Antigravity 共同参与完成。维护者设定目标、审阅结果，并决定最终取舍。这是独立项目，并非 OpenAI、xAI、Cognition 或 Google 的官方产品。

![GPU Guardian 总览：抢卡、心跳、费用熔断与释放](docs/images/colab-guardian-map.jpg)

*总览插图，不是 Colab 界面截图。实际判断顺序以下图为准。*

![费用熔断先于保活、释放或抢卡](docs/diagrams/cost-guard.svg)

可配置的 **Google Colab GPU 自动抢卡、长效保活、防烧费熔断、vLLM 自动部署与实时吞吐监控** 套件，内置适配 `Qwen4-35B-A3B` 与多卡推理的最适选型指南。

> 解决的核心痛点：既要无人值守时能自动抢卡、掉线重拉并维持 60s 内外双心跳保活，又要防止人不在或空闲时持续扣算力点把账户烧穿。

---

## 策略架构总览

```mermaid
flowchart TD
    T["定时轮询 (60s 心跳 / 30s 抢卡)"] --> S{"存在受管 GPU 会话?"}
    S -- "孤立算力 (?)" --> AD["adopt_orphan.py 自动认领"] --> CG
    S -- "是" --> HB["remote_heartbeat.py\n写 /content/client_hb + 采集 /metrics"]
    HB --> CG{"Cost Guard 成本熔断检查\n余额 >= 下限 且 今日消耗 < 上限?"}
    S -- "否" --> CG0{"Cost Guard 熔断?"}

    CG -- "超限" --> RB["RELEASE_BUDGET: 立即停卡\n状态 -> HALTED_BUDGET"]
    CG0 -- "超限" --> WB["WAIT_BUDGET: 停止抢卡"]

    CG -- "正常" --> MD{"时长超限 / 超出工作时段?"}
    MD -- "是且无活跃请求(或忽略宽限)" --> RS["RELEASE_SCHEDULE / RELEASE_MAX_DURATION"]
    MD -- "否" --> ID{"空闲自动释放开启 且\n连续 idle_minutes 无请求/无新Token?"}
    ID -- "是" --> RI["RELEASE_IDLE\n状态 -> STANDBY_IDLE (不再自动重抢)"]
    ID -- "否" --> KA["KEEPALIVE: 校验公网隧道\n异常则触发自愈重部署"]

    CG0 -- "正常" --> ST{"状态为 STANDBY_IDLE\n或处于非工作时段?"}
    ST -- "是" --> WS["WAIT_STANDBY / WAIT_SCHEDULE"]
    ST -- "否" --> GR["GRAB: 按 gpu.order 顺序抢卡\n成功 -> deploy_vllm_remote.py + Cloudflare 隧道"]
```

---

## 三套内置预设（加默认混合智能模式）

通过修改 `config/config.local.json` 或传入 `-Preset <name>` 一键切换：

| 模式 / 预设 | 适用场景 | 定时窗口 (`09:00–23:30`) | 空闲自动释放 (`45m`) | 余额/单日熔断保护 |
|---|---|---|---|---|
| **`hybrid`（默认 `config.example.json`）** | 个人主力开发（兼顾响应与省钱） | 开启（窗口外有活跃请求宽限等待） | 开启（停卡后进 `STANDBY_IDLE` 防死循环重抢） | 强制开启 |
| **`always_on`** (`-Preset always_on`) | 24/7 长期保活服务 / 持续压测 | 关闭 | 关闭 | **依然开启**（余额底线 + 单日预算 + 单次上限兜底） |
| **`idle_stop`** (`-Preset idle_stop`) | 随用随开、用完忘关自动停卡 | 关闭 | 开启（45 分钟无推理即停卡） | 强制开启 |
| **`work_hours`** (`-Preset work_hours`) | 固定白天开机、深夜自动释卡 | 开启（跨新窗口自动重置待机并抢卡） | 关闭（窗口内一直保活） | 强制开启 |

### 四重防烧费护栏（Cost Guard）
1. **余额硬熔断（`min_compute_units_balance`）**：一旦 `colab usage` 余额低于底线（默认 `200.0`），立即停卡进入 `HALTED_BUDGET` 并拒绝再抢。
2. **单日消耗上限（`max_daily_compute_units`）**：按本地日期跟踪当日累计消耗算力点（支持识别日内充值不误判），达到预算上限（默认 `120.0`）自动熔断。
3. **空闲自动停卡 + 防重抢锁（`idle_auto_release`）**：每次心跳同时拉取 vLLM `/metrics` 的 `running` / `waiting` 与累计 Token 数；无活跃请求且连续 `idle_minutes` 无新 Token 生成时自动释放 GPU，并置为 `STANDBY_IDLE`（**不会刚释放 30 秒后又自动抢回来**），直到手动 `--wake` 或跨入下一个定时窗口才会恢复抢卡。
4. **优雅停卡宽限（`grace_if_active_requests`） & 最长连续运行兜底（`max_session_hours`）**：到达下班时间但还有请求正在输出时先等待跑完再释卡；单实例超过最大连续时长强制回收防止失控挂载。

---

## 快速开始（Windows + `colab-cli`）

### 前置准备
1. 安装并登录 Google 官方 [colab-cli](https://pypi.org/project/google-colab-cli/)（确保终端可执行 `colab usage` 与 `colab sessions`）。
2. 本地安装 **Python 3.10+** 与 **PowerShell 5.1+**。

### 5 步启用
```powershell
# 1. 克隆仓库
git clone https://github.com/xialuyu5-oss/colab-gpu-guardian.git
cd colab-gpu-guardian

# 2. 复制并按需修改本地配置（config.local.json 已被 .gitignore 忽略，不会误提交）
copy config\config.example.json config\config.local.json

# 3. 验证配置合法性
python scripts\policy_engine.py --config config\config.local.json --validate

# 4. 单轮 Dry-Run 验证策略决策（不实际买卡/停卡）
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\colab_guardian.ps1 -Once -DryRun

# 5. 启动后台守护（或切换预设：-Preset always_on / idle_stop / work_hours）
scripts\windows\start-guardian.cmd
```

### 常用控制命令
- **手动唤醒待机态（从 `STANDBY_IDLE` 恢复抢卡）**：
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\colab_guardian.ps1 -Wake -Once
  ```
- **停止守护（不关 Colab 卡 / 连卡一起释放）**：
  ```cmd
  scripts\windows\stop-guardian.cmd
  scripts\windows\stop-guardian.cmd --release
  ```
- **注册 Windows 开机自启计划任务**：
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\install-task.ps1 -TaskName "ColabGpuGuardian"
  ```

---

## 实时推理看板（`/metrics` Follow Mode）

无需占用 Colab Jupyter 内核，本地每 2 秒自动读取 `endpoint.json` 的最新公网隧道拉取 Prometheus `/metrics`：

```cmd
scripts\windows\watch-metrics.cmd
```

支持实时显示：
- `Running` / `Waiting` 并发与 **KV Pool 占用率进度条**
- 瞬时输入/输出 `tok/s`、累计 `cached` vs `computed` Prompt Tokens
- **Prefix Cache 命中率** & **MTP 投机解码接受率（tok/step）**
- **TTFT（首字延迟）**、步间 ITL 与近 8 个活动窗口波动历史

支持附加参数：`--interval 1`、`--once`、`--scroll`、`--url https://...`。

---

## 配置与最适模型选型

- 详细配置字段见 [`config/config.example.json`](config/config.example.json) 与 [`config/presets/`](config/presets/)。
- **Colab G4 / A100 / L4** 以及 **本地 2×RTX 3090 NVLink（标准版 & 破限版）** 的模型选型、Engram CPU Offload 原理与并发显存估算，请阅读 [**`docs/MODEL_SELECTION_GUIDE.md`**](docs/MODEL_SELECTION_GUIDE.md)。

---

## 目录结构

```text
colab-gpu-guardian/
├── config/
│   ├── config.example.json          # 默认 hybrid 混合智能配置
│   └── presets/
│       ├── always_on.json           # 24/7 长保活预设
│       ├── idle_stop.json           # 空闲自动停卡防烧费预设
│       └── work_hours.json          # 定时工作窗口预设
├── docs/
│   └── MODEL_SELECTION_GUIDE.md     # Colab + 双 3090 NVLink 最适选型与并发指南
├── scripts/
│   ├── policy_engine.py             # 策略 / 调度 / 预算状态机核心（纯 Python 标准库）
│   ├── deploy_vllm_remote.py        # 配置驱动的 Colab 远端部署与 PTX 自动回退脚本
│   ├── remote_heartbeat.py          # 远端 60s 内核保活 + vLLM /metrics 采样
│   ├── adopt_orphan.py              # 孤立 Colab GPU 实例自动认领
│   ├── watch_metrics.py             # 终端实时 /metrics Follow 看板
│   ├── colab_guardian.ps1           # Windows 主守护循环
│   └── windows/                     # 一键启停、开机计划任务注册与看板入口
└── tests/
    └── test_policy_engine.py        # 状态机 / 跨午夜窗口 / 预算熔断 / 防重抢死循环测试
```

## 测试

```powershell
python -m unittest discover -s tests -v
```
