# colab-gpu-guardian

[English](README.md) | [简体中文](README.zh-CN.md) | **日本語**

> **共同参加。** このプロジェクトは ChatGPT、Grok Build、Devin、Antigravity が共同で参加して作られています。メンテナーが目標を定め、結果を確認し、採用を決めています。OpenAI、xAI、Cognition、Google の公式製品ではありません。

![GPU Guardian の概要。確保、心拍、費用ガード、解放](docs/images/colab-guardian-map.jpg)

*概要の図です。Colab の画面写真ではありません。実際の判断順は下の図です。*

![費用ガードが、維持・解放・確保の前に答える](docs/diagrams/cost-guard.svg)

**Google Colab の GPU を自動で確保し、セッションを生かし、費用が膨らむ前に止め、vLLM を配備し、スループットを見る**ための設定可能な一式です。`Qwen4-35B-A3B` と複数 GPU 推論の選び方も同梱しています。

> 解く緊張はこれです。人が見ていなくても GPU を確保し、切れたら引き戻し、セッションの内外で 60 秒の心拍を保つ。同時に、誰も使っていない時間にアカウントを燃やさなくする。

## 1回の判断

```mermaid
flowchart TD
    T["タイマーで見る（心拍 60s / 確保 30s）"] --> S{"管理中の GPU セッションがある?"}
    S -- "孤立した計算資源" --> AD["adopt_orphan.py が引き取る"] --> CG
    S -- "ある" --> HB["remote_heartbeat.py\n/content/client_hb を書き /metrics を読む"]
    HB --> CG{"費用ガード\n残高は下限以上、かつ今日の消費は上限未満?"}
    S -- "ない" --> CG0{"費用ガードは開いている?"}

    CG -- "超過" --> RB["RELEASE_BUDGET: すぐ停止\n状態 -> HALTED_BUDGET"]
    CG0 -- "超過" --> WB["WAIT_BUDGET: 確保を止める"]

    CG -- "開いている" --> MD{"連続時間の上限、または勤務時間の外?"}
    MD -- "はい。実行中リクエストなし（または猶予を無視）" --> RS["RELEASE_SCHEDULE / RELEASE_MAX_DURATION"]
    MD -- "いいえ" --> ID{"アイドル解放がオン、かつ\nidle_minutes のあいだリクエストも新トークンもなし?"}
    ID -- "はい" --> RI["RELEASE_IDLE\n状態 -> STANDBY_IDLE（すぐには確保し直さない）"]
    ID -- "いいえ" --> KA["KEEPALIVE: 公開トンネルを確認\n異常なら再配備"]

    CG0 -- "開いている" --> ST{"STANDBY_IDLE、または勤務時間の外?"}
    ST -- "はい" --> WS["WAIT_STANDBY / WAIT_SCHEDULE"]
    ST -- "いいえ" --> GR["GRAB: gpu.order の順に確保\n成功したら deploy_vllm_remote.py と Cloudflare トンネル"]
```

## 4つのプリセットと、初期の混合

`config/config.local.json` を編集するか、`-Preset <name>` を渡して切り替えます。

| モード / プリセット | 向いている使い方 | 時間窓（`09:00–23:30`） | アイドル解放（`45m`） | 残高と1日の上限 |
|---|---|---|---|---|
| **`hybrid`**（初期値、`config.example.json`） | 応答と費用の両方を見る日常の開発 | オン（実行中のリクエストは窓の外でも待てる） | オン（停止後は `STANDBY_IDLE` で確保の往復を止める） | 常にオン |
| **`always_on`**（`-Preset always_on`） | 長く生かすサービス、または耐久試験 | オフ | オフ | **それでもオン**（残高の床、1日の予算、1回の上限） |
| **`idle_stop`**（`-Preset idle_stop`） | 使うときだけ開き、止め忘れを回収する | オフ | オン（45分推論がなければ GPU を放す） | 常にオン |
| **`work_hours`**（`-Preset work_hours`） | 日中だけ。夜は放す | オン（次の窓で待機を解き、再び確保する） | オフ（窓のあいだは生かし続ける） | 常にオン |

### 費用を止める4本のレール（Cost Guard）

1. **残高の床（`min_compute_units_balance`）。** `colab usage` が床（初期値 `200.0`）を下回るとセッションを止め、状態を `HALTED_BUDGET` にし、それ以上の確保を拒みます。
2. **1日の上限（`max_daily_compute_units`）。** 消費はローカルの日付で追います。日中のチャージはリセットと取り違えません。初期上限は `120.0` です。
3. **アイドルで放したあと、すぐ確保し直さない錠（`idle_auto_release`）。** 心拍のたびに vLLM `/metrics` の `running`、`waiting`、トークン累計を見ます。実行中リクエストがなく、`idle_minutes` のあいだ新しいトークンもなければ GPU を放し、`STANDBY_IDLE` にします。30秒後に取り返すことはありません。`--wake`、または次の時間窓で再開します。
4. **実行中リクエストへの猶予（`grace_if_active_requests`）と、連続稼働の上限（`max_session_hours`）。** 窓が終わっても出力中のリクエストがあれば、それが終わるのを待ってから放します。最大連続時間を超えたインスタンスは回収します。

## 始め方（Windows + `colab-cli`）

### 事前

1. 公式の [colab-cli](https://pypi.org/project/google-colab-cli/) を入れ、ログインします。端末で `colab usage` と `colab sessions` が動く状態にします。
2. **Python 3.10+** と **PowerShell 5.1+** を入れます。

### 5つの手順

```powershell
# 1. クローン
git clone https://github.com/xialuyu5-oss/colab-gpu-guardian.git
cd colab-gpu-guardian

# 2. ローカル設定。config.local.json は gitignore されます。
copy config\config.example.json config\config.local.json

# 3. 設定が読めるか確認
python scripts\policy_engine.py --config config\config.local.json --validate

# 4. 1回だけドライラン。GPU の購入も停止もしません。
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\colab_guardian.ps1 -Once -DryRun

# 5. 常駐を開始。-Preset always_on / idle_stop / work_hours も渡せます。
scripts\windows\start-guardian.cmd
```

### 実際に使うコマンド

- **待機を起こす**（`STANDBY_IDLE` から再び確保できる）:

  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\colab_guardian.ps1 -Wake -Once
  ```

- **常駐を止める。** 2行目は Colab の GPU も放します:

  ```cmd
  scripts\windows\stop-guardian.cmd
  scripts\windows\stop-guardian.cmd --release
  ```

- **サインイン時のタスクを登録する:**

  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\install-task.ps1 -TaskName "ColabGpuGuardian"
  ```

## 推論のライブ板（`/metrics` のフォロー）

Colab の Jupyter カーネルは使いません。2秒ごとに `endpoint.json` の公開トンネルを読み、Prometheus の `/metrics` を取ります。

```cmd
scripts\windows\watch-metrics.cmd
```

表示するもの:

- `Running` / `Waiting` と、KV プール使用率のバー
- 瞬間の入力・出力 `tok/s`、累計の `cached` と `computed` プロンプトトークン
- プレフィックスキャッシュのヒット率と、MTP 投機デコードの受理率（`tok/step`）
- TTFT、トークン間隔、直近8つの活動窓

追加フラグ: `--interval 1`、`--once`、`--scroll`、`--url https://...`。

## 設定と、どのモデルが合うか

- フィールドは [`config/config.example.json`](config/config.example.json) と [`config/presets/`](config/presets/) にあります。
- **Colab G4 / A100 / L4** と、**ローカルの 2×RTX 3090 NVLink**（標準と制限を外した構成）のモデル選択、Engram の CPU オフロード、同時実行のメモリ見積もりは [**`docs/MODEL_SELECTION_GUIDE.md`**](docs/MODEL_SELECTION_GUIDE.md) にあります。

## 構成

```text
colab-gpu-guardian/
├── config/
│   ├── config.example.json          # 初期の hybrid
│   └── presets/
│       ├── always_on.json           # 長く生かす
│       ├── idle_stop.json           # アイドルで放す
│       └── work_hours.json          # 勤務時間の窓
├── docs/
│   └── MODEL_SELECTION_GUIDE.md     # Colab と 3090 NVLink 2枚のメモ
├── scripts/
│   ├── policy_engine.py             # 方針、スケジュール、予算の状態機械
│   ├── deploy_vllm_remote.py        # 設定駆動の遠隔配備。PTX への後退あり
│   ├── remote_heartbeat.py          # 60秒のカーネル心拍と /metrics の採取
│   ├── adopt_orphan.py              # 孤立した Colab GPU を引き取る
│   ├── watch_metrics.py             # 端末で /metrics を追う
│   ├── colab_guardian.ps1           # Windows の常駐ループ
│   └── windows/                     # 開始、停止、サインインタスク、メトリクス入口
└── tests/
    └── test_policy_engine.py        # 状態機械、日付をまたぐ窓、予算停止、確保の往復禁止
```

## テスト

```powershell
python -m unittest discover -s tests -v
```
