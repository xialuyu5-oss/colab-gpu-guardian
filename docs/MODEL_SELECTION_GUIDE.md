# Qwen4-35B-A3B 硬件与量化最适选型指南（2026-12-05）

本指南基于实测与 Hugging Face 最新公开权重配方整理，分别给出 **Google Colab 云端算力** 与 **本地双 RTX 3090（NVLink, TP=2）** 的最佳配置方案。

---

## 一、为什么 42.6 GiB 模型在显卡里只需要 ~23 GiB？

`Qwen4-35B-A3B` 实际参数组成与传统稠密/MoE 模型不同（总计约 56B+ 参数）：

| 组件 | 参数 / 体积 | 存放位置 | 原因 |
|---|---|---|---|
| **主干计算权重**（256 路由专家 W4A16 + Attention / Gated DeltaNet + 共享专家 + 路由 + 视觉 + MTP） | ~35B / **~22–23 GiB** | **GPU 显存** | 每个解码步均参与高带宽矩阵运算，必须驻留显存 |
| **PLE / Engram N-gram 大表**（Layer-1 FP8 E4M3） | 20.5B / **~19–20 GiB** | **宿主机内存（CPU RAM）** | 仅做稀疏哈希查表；每 token 经 PCIe 传输数 KB 向量，`pinned=True` 锁页内存异步传输几乎 **0 掉速** |

- 在 vLLM 中开启 `--engram-config '{"cpu_offload":true}'` 即可将 PLE 表锁定在宿主机内存，不在显卡占用宝贵 KV 显存。
- **96 GB 宿主机内存实测结论**：单卡/双卡加载稳态占用约 **40–55 GiB**（含 ~20 GiB PLE 锁页表 + PyTorch 共享缓存），96 GB 内存余量充足。

---

## 二、Google Colab GPU 最适选型

| Colab GPU | 显存 / 速率参考 | 首选模型（标准 / 破限） | 关键启动要点 |
|---|---|---|---|
| **G4（96GB RTX PRO 6000 Blackwell）** ⭐ | 96 GiB VRAM / ~12.35 units/hr | 标准：`Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE`<br>或 `RadixArk/Qwen4-35B-A3B-NVFP4`（SGLang/Blackwell 原生）<br>破限：`darrellbest/Qwen4-35B-A3B-Heretic-FP8` / `Heretic-W4A16` | Colab 驱动为 580.x（CUDA 13.0），nightly vLLM 需开启：`--attention-backend TRITON_ATTN`、`--mm-encoder-attn-backend TORCH_SDPA`、`--kernel-config.moe_backend triton` 与 `ir_op_priority` 规避 PTX 版本报错；262K 满血上下文 KV 池实测 **3.88M tokens（14.8x 最大并发）** |
| **A100-80GB / H100-80GB** | 80 GiB VRAM | `Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE` 或 FP8 版（需关闭/压缩上下文至 128K–262K） | 建议配合 `--kv-cache-dtype fp8`、`--engram-config '{"cpu_offload":true}'` |
| **L4（24GB Ada）** | 24 GiB VRAM | `ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound` 或 GGUF | 权重压至 ~19 GiB，配 `--engram-config '{"disk_offload":true}'` 可塞入单卡 24GB，适合低成本轻量测试 |

---

## 三、本地 2×RTX 3090（48GB NVLink, Ampere SM 8.6）最适选型

RTX 3090 无 Blackwell FP4/Hopper 原生 FP8 Tensor Core，跑 vLLM 必须优先选择 **W4A16（`compressed-tensors` / GPTQ / AutoRound INT4 对称量化）**，避免选择 `*-NVFP4` 与 `*-MLX`。

### 1. 标准版梯队
| 顺位 | HF 仓库 | 磁盘 / 每卡权重 | 量化配方与适用场景 |
|---|---|---|---|
| **🥇 首选基线** | **`Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE`** | 42.58 GiB / **12.0 GiB/卡** | 仅路由专家 INT4 (`g=32`, MSE) + 官方 FP8 PLE + 其余全 BF16；原版 `vllm/vllm-openai:qwen4` 零补丁运行，社区双 3090 实证最完整（TP2 + MTP=1 单流 163–187 tok/s，4 并发 499–572 tok/s，FP8 KV 池 684K tokens） |
| **🥈 高精备选（Merlin）** | **`halt95/Qwen4-35B-A3B-W4A16-Merlin`** | 42.25 GiB / **11.7 GiB/卡** | 仅路由专家 Intel AutoRound 200 轮 INT4 (`g=128`) + 校准 FP8 KV + 其余全 BF16；需搭配 `Merlin 3.0.2.4+`（vLLM SM86 优化分支），作者实测双 3090 单流 178.3 tok/s 且通过 1M 召回 |
| **🥉 省显存备选** | **`ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound`**<br>`wasifb/Qwen4-35B-A3B-AutoRound-W4A16` | ~39.4 GiB / **~10 GiB/卡** | 路由专家 + Attention + DeltaNet 均为 AutoRound 200 轮 INT4 (`g=128`)，比 Tech2wild 多留 ~4 GiB 显存给 KV Cache |
| **👀 观望高精** | `jakejb53/Qwen4-35B-A3B-W4A16-G32-asym-AutoRound` | 63.20 GiB / ~23 GiB 总显存 | `AutoRound 0.17` 600 轮 + `g=32` 非对称 INT4 AWQ + **完整 BF16 PLE**（41 GiB 放内存/NVMe）；需观望 vLLM 对非对称 AWQ Qwen4 MoE kernel 的兼容性 |
| **❌ 不推荐 3090** | `RadixArk/Qwen4-35B-A3B-NVFP4` | 43.66 GiB | W4A4 NVFP4（SGLang + Blackwell RTX 5090/PRO 6000 专用），3090 无硬件 FP4 单元 |

### 2. 破限版（Uncensored / Heretic）梯队
| 顺位 | HF 仓库 | 磁盘 / 审核 | 特点 |
|---|---|---|---|
| **🥇 破限首选** | **`darrellbest/Qwen4-35B-A3B-Heretic-W4A16`** | 42.25 GiB / 免审核 | Heretic (ARA) 保智商消融，仅路由专家 INT4 (`g=128`, `imatrix_mse`) + FP8 PLE + 其余全 BF16 |
| **🥈 同款稳态** | **`OpenferenceLabs/Qwen4-35B-A3B-Uncensored-W4A16`** | 42.58 GiB / 免审核 | 与 `Tech2wild` 相同 34 分片 `g=32` 配方 + 官方 FP8 PLE，可直接沿用 `Tech2wild` 启动脚本 |
| **🥉 GGUF（llama.cpp）** | `synthetic0x/Qwen4-35B-A3B-Heretic-GGUF`（`IQ4_NL`）<br>`orcarouter/Qwen4-35B-A3B-abliterated-GGUF` | 29–33 GiB | 单人高保真长文对话或角色扮演，可切换 `llama.cpp` |

---

## 四、并发容量与内存 Offload 黄金法则

1. **先用 8K / 单请求 / 关 MTP 过基线**：验证驱动、`P2P=1`（NVLink）、Marlin W4A16 与 Engram 卸载稳定后，再依次启用 `--engram-config '{"cpu_offload":true}'` → `--speculative-config` (MTP) → `--kv-cache-dtype fp8` → 长上下文。
2. **绝不要把 MoE 专家权重卸载到内存**：12 并发时 256 个专家几乎每步全命中，跨 PCIe 搬运或 CPU 算专家会让总吞吐暴跌 **80%–95%**。
3. **应该用富余内存做 KV Cache CPU Offload**：在 96 GB 宿主机内存扣除 20 GiB PLE 表后，剩余 40+ GB 空间开启 `--kv-offloading-backend native --kv-offloading-size 32` + `--enable-prefix-caching`，把等待工具调用的 Agent 会话状态暂存到内存，可稳稳跑通 `64K×8 + 128K×2 + 256K×2` 多并发 Agent 场景且几乎零吞吐损失。
