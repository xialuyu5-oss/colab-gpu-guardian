#!/usr/bin/env python3
"""Config-driven remote Colab vLLM deployment script with PTX compatibility fallbacks."""

from __future__ import annotations

import glob
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request

EMBEDDED_DEPLOY_CONFIG = """__COLAB_GUARDIAN_DEPLOY_JSON__"""


def load_deploy_config() -> dict:
    defaults = {
        "repo_id": "Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE",
        "served_model_name": "qwen4-35b-a3b",
        "port": 8000,
        "min_vram_gb": 44.0,
        "vllm": {
            "gpu_memory_utilization": 0.85,
            "max_model_len": 262144,
            "kv_cache_dtype": "fp8",
            "engram_cpu_offload": True,
            "enable_prefix_caching": True,
            "mtp_tokens": 1,
            "tool_call_parser": "qwen4",
            "reasoning_parser": "qwen4",
            "rust_frontend": True,
            "auto_ptx_fallback": True,
            "attention_backend": "TRITON_ATTN",
            "mm_encoder_attn_backend": "TORCH_SDPA",
            "moe_backend": "triton",
        },
    }
    raw_env = os.environ.get("COLAB_GUARDIAN_DEPLOY_JSON", "").strip()
    raw = raw_env or (EMBEDDED_DEPLOY_CONFIG.strip() if EMBEDDED_DEPLOY_CONFIG.strip().startswith("{") else "")
    if not raw:
        return defaults
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            vllm_merged = dict(defaults["vllm"])
            if isinstance(parsed.get("vllm"), dict):
                vllm_merged.update(parsed["vllm"])
            merged = dict(defaults)
            merged.update(parsed)
            merged["vllm"] = vllm_merged
            return merged
    except Exception as exc:
        print(f"[WARN] Failed parsing injected deploy config ({exc}); using defaults.", flush=True)
    return defaults


def run(cmd: list[str] | str, check: bool = True, shell: bool = False) -> int:
    print(">>>", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd,
        shell=shell,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line.rstrip(), flush=True)
    rc = proc.wait()
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return rc


def main() -> None:
    cfg = load_deploy_config()
    repo_id = str(cfg["repo_id"])
    served_model = str(cfg["served_model_name"])
    port = int(cfg.get("port", 8000))
    min_vram_mib = int(float(cfg.get("min_vram_gb", 20.0)) * 1024)
    vcfg = cfg["vllm"]

    repo_slug = "models--" + repo_id.replace("/", "--")
    model_cache_dir = os.path.expanduser(f"~/.cache/huggingface/hub/{repo_slug}")
    log_path = "/content/vllm_llm.log"
    cf_log = "/content/cloudflared_llm.log"

    print("=== [1/5] Check GPU, RAM, disk & local keepalive ===", flush=True)
    csv_out = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        )
        .strip()
        .splitlines()[0]
    )
    gpu_name, vram_mib_str = [x.strip() for x in csv_out.split(",")]
    vram_mib = int(float(vram_mib_str))
    print(f"[OK] GPU: {gpu_name} ({vram_mib} MiB)", flush=True)
    if vram_mib < min_vram_mib:
        raise RuntimeError(
            f"{repo_id} configured min_vram_gb={cfg.get('min_vram_gb')} ({min_vram_mib} MiB), got {gpu_name} ({vram_mib} MiB)"
        )

    run("free -h", check=False, shell=True)
    run("df -h /", check=False, shell=True)

    keepalive_code = (
        "import subprocess, time\n"
        "while True:\n"
        "    try:\n"
        "        subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used', '--format=csv,noheader'], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
        "        with open('/content/keepalive.hb', 'w') as hb:\n"
        "            hb.write(str(int(time.time())) + '\\n')\n"
        "    except Exception:\n"
        "        pass\n"
        "    time.sleep(60)\n"
    )
    with open("/content/keepalive.py", "w") as kf:
        kf.write(keepalive_code)
    kp = subprocess.run(["pgrep", "-f", "/content/keepalive.py"], capture_output=True, text=True)
    if kp.returncode != 0:
        subprocess.Popen(["bash", "-c", "nohup python3 /content/keepalive.py > /content/keepalive.log 2>&1 &"])
        print("[OK] Started /content/keepalive.py (60s GPU heartbeat)", flush=True)
    else:
        print(f"[OK] /content/keepalive.py running (PID={kp.stdout.strip()})", flush=True)

    existing_bytes = 0
    seen_realpaths: set[str] = set()
    for sd in glob.glob(os.path.join(model_cache_dir, "snapshots", "*")):
        for root, _, files in os.walk(sd):
            for fn in files:
                rp = os.path.realpath(os.path.join(root, fn))
                if rp not in seen_realpaths and os.path.isfile(rp):
                    seen_realpaths.add(rp)
                    existing_bytes += os.path.getsize(rp)
    existing_gib = existing_bytes / (1024 ** 3)
    est_total_gib = 44.0 if "w4a16" in repo_id.lower() or "nvfp4" in repo_id.lower() else 58.0
    need_gib = max(0.0, est_total_gib - existing_gib)
    free_gib = shutil.disk_usage("/").free / (1024 ** 3)
    print(f"[DISK] cached={existing_gib:.2f} GiB | est_need={need_gib:.2f} GiB | free={free_gib:.2f} GiB", flush=True)

    if free_gib < need_gib + 5.0:
        print("[CLEAN] Disk space low; pruning pip/uv/stale model caches...", flush=True)
        for stale in ("/root/.cache/uv", "/root/.cache/pip", "/root/.cache/huggingface/xet"):
            if os.path.exists(stale):
                shutil.rmtree(stale, ignore_errors=True)
        hf_hub_dir = os.path.expanduser("~/.cache/huggingface/hub")
        if os.path.isdir(hf_hub_dir):
            for entry in os.listdir(hf_hub_dir):
                if entry.startswith("models--") and repo_slug not in entry:
                    target = os.path.join(hf_hub_dir, entry)
                    print(f"[CLEAN] Removing stale repo cache: {target}", flush=True)
                    shutil.rmtree(target, ignore_errors=True)
            blobs_dir = os.path.join(hf_hub_dir, "blobs")
            if os.path.isdir(blobs_dir):
                shutil.rmtree(blobs_dir, ignore_errors=True)
        free_gib = shutil.disk_usage("/").free / (1024 ** 3)
        print(f"[DISK] free after cleanup={free_gib:.2f} GiB", flush=True)

    print("\n=== [2/5] Verify/install vLLM (with Qwen4 support if needed) & cloudflared ===", flush=True)
    needs_qwen4 = "qwen4" in repo_id.lower()
    check_expr = (
        "import vllm; "
        + ("from vllm.model_executor.models.registry import _MULTIMODAL_MODELS; assert 'Qwen4MoeForConditionalGeneration' in _MULTIMODAL_MODELS; " if needs_qwen4 else "")
        + "print(vllm.__version__)"
    )
    vllm_check = subprocess.run([sys.executable, "-c", check_expr], capture_output=True, text=True)
    if vllm_check.returncode != 0:
        run([sys.executable, "-m", "pip", "install", "-q", "-U", "uv"])
        run("uv pip install --system -U --pre vllm --extra-index-url https://wheels.vllm.ai/nightly", check=True, shell=True)
        run("uv pip install --system -U huggingface_hub hf_transfer openai requests", check=True, shell=True)
        vllm_check = subprocess.run([sys.executable, "-c", check_expr], capture_output=True, text=True)
        if vllm_check.returncode != 0:
            raise RuntimeError(f"vLLM validation failed: {vllm_check.stderr}")
    vllm_ver = vllm_check.stdout.strip()
    print(f"[OK] vLLM version={vllm_ver}", flush=True)

    if not os.path.exists("/usr/local/bin/cloudflared"):
        run(
            "curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 "
            "-o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared",
            check=True,
            shell=True,
        )

    print(f"\n=== [3/5] Download/verify {repo_id} ===", flush=True)
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    from huggingface_hub import snapshot_download

    model_dir = snapshot_download(repo_id)
    shutil.rmtree(os.path.expanduser("~/.cache/huggingface/xet"), ignore_errors=True)
    print(f"[OK] Model ready at: {model_dir}", flush=True)

    print(f"\n=== [4/5] Start or reuse vLLM ({served_model}) ===", flush=True)

    def is_vllm_healthy() -> bool:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as resp:
                if resp.status == 200:
                    return served_model in resp.read().decode("utf-8", errors="ignore")
        except Exception:
            pass
        return False

    def tail_log(n: int = 240) -> str:
        if not os.path.exists(log_path):
            return "<no log>"
        with open(log_path, "r", errors="replace") as lf:
            lines = lf.readlines()
        tail = "".join(lines[-n:])
        for idx, line in enumerate(lines):
            if "Traceback (most recent call last):" in line or ("EngineCore" in line and "ERROR" in line):
                head_err = "".join(lines[max(0, idx - 5) : min(len(lines), idx + 90)])
                if head_err not in tail:
                    return f"[FIRST TRACEBACK]\n{head_err}\n[LOG TAIL]\n{tail}"
                break
        return tail

    def remove_flag(args: list[str], flag: str, has_value: bool = True) -> list[str]:
        out: list[str] = []
        skip_next = False
        for a in args:
            if skip_next:
                skip_next = False
                continue
            if a == flag:
                if has_value:
                    skip_next = True
                continue
            if a.startswith(flag + "="):
                continue
            out.append(a)
        return out

    def set_flag(args: list[str], flag: str, val: str) -> list[str]:
        out = list(args)
        if flag in out:
            idx = out.index(flag)
            if idx + 1 < len(out):
                out[idx + 1] = val
                return out
        return out + [flag, val]

    def has_flag(args: list[str], flag: str) -> bool:
        return any(a == flag or a.startswith(flag + "=") for a in args)

    def get_flag(args: list[str], flag: str) -> str | None:
        for i, a in enumerate(args):
            if a == flag and i + 1 < len(args):
                return args[i + 1]
            if a.startswith(flag + "="):
                return a.split("=", 1)[1]
        return None

    ir_prio = json.dumps(
        {
            "rms_norm": ["native"],
            "fused_add_rms_norm": ["native"],
            "gelu_and_mul_sparse": ["triton", "native"],
            "rotary_embedding": ["native"],
            "rotary_embedding_query_only": ["native"],
        },
        separators=(",", ":"),
    )

    cur_args = [
        "vllm",
        "serve",
        repo_id,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        served_model,
        "--trust-remote-code",
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        str(vcfg.get("gpu_memory_utilization", 0.85)),
        "--max-model-len",
        str(vcfg.get("max_model_len", 262144)),
        "--disable-flashinfer-autotune",
    ]
    if vcfg.get("enable_prefix_caching", True):
        cur_args.append("--enable-prefix-caching")
    kv_dtype = str(vcfg.get("kv_cache_dtype", "auto"))
    if kv_dtype:
        cur_args += ["--kv-cache-dtype", kv_dtype]
    if vcfg.get("attention_backend"):
        cur_args += ["--attention-backend", str(vcfg["attention_backend"])]
    if vcfg.get("mm_encoder_attn_backend"):
        cur_args += ["--mm-encoder-attn-backend", str(vcfg["mm_encoder_attn_backend"])]
    if vcfg.get("moe_backend"):
        cur_args += ["--kernel-config.moe_backend", str(vcfg["moe_backend"])]
    if vcfg.get("auto_ptx_fallback", True):
        cur_args += ["--kernel-config.ir_op_priority", ir_prio]
    if vcfg.get("engram_cpu_offload", False):
        cur_args += ["--engram-config", json.dumps({"cpu_offload": True}, separators=(",", ":"))]
    if vcfg.get("tool_call_parser"):
        cur_args += ["--enable-auto-tool-choice", "--tool-call-parser", str(vcfg["tool_call_parser"])]
    if vcfg.get("reasoning_parser"):
        cur_args += ["--reasoning-parser", str(vcfg["reasoning_parser"])]
    mtp_tokens = int(vcfg.get("mtp_tokens", 0) or 0)
    if mtp_tokens > 0:
        cur_args += ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": mtp_tokens}, separators=(",", ":"))]

    use_rust_frontend = bool(vcfg.get("rust_frontend", True))
    cur_extra_env: dict[str, str] = {}
    active_args = list(cur_args)

    def launch_and_wait(args: list[str], rust_frontend: bool, timeout_s: int = 900, extra_env: dict[str, str] | None = None) -> tuple[bool, str]:
        subprocess.run("pkill -f 'vllm serve' || true; pkill -9 -f 'VLLM::EngineCore' || true", shell=True)
        time.sleep(3)
        env = os.environ.copy()
        if rust_frontend:
            env["VLLM_USE_RUST_FRONTEND"] = "1"
        else:
            env.pop("VLLM_USE_RUST_FRONTEND", None)
        if extra_env:
            env.update(extra_env)
        print(f">>> [RUST={int(rust_frontend)}] " + " ".join(shlex.quote(a) for a in args), flush=True)
        with open(log_path, "w") as lf:
            proc = subprocess.Popen(args, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        dl = time.time() + timeout_s
        while time.time() < dl:
            if proc.poll() is not None:
                return False, f"vLLM exited early (rc={proc.returncode}):\n" + tail_log(240)
            if is_vllm_healthy():
                print("[OK] vLLM is ready!", flush=True)
                return True, ""
            time.sleep(5)
        return False, f"vLLM startup timeout ({timeout_s}s):\n" + tail_log(240)

    if is_vllm_healthy():
        print("[SKIP] Reusing healthy local vLLM instance.", flush=True)
    else:
        max_attempts = 6 if vcfg.get("auto_ptx_fallback", True) else 1
        ok = False
        err_msg = ""
        for attempt in range(1, max_attempts + 1):
            ok, err_msg = launch_and_wait(cur_args, use_rust_frontend, timeout_s=900, extra_env=cur_extra_env)
            if ok:
                active_args = list(cur_args)
                break
            print(f"[WARN] vLLM attempt {attempt}/{max_attempts} failed; applying fallback rules...", flush=True)
            low = err_msg.lower()
            next_args = list(cur_args)
            changed = False

            if ("mm_encoder" in low or "_vllm_fa2_c" in low or "--mm-encoder-attn-backend" in low) and not has_flag(next_args, "--limit-mm-per-prompt"):
                if "unrecognized arguments: --mm-encoder-attn-backend" in low and has_flag(next_args, "--mm-encoder-attn-backend"):
                    next_args = remove_flag(next_args, "--mm-encoder-attn-backend", True)
                next_args = next_args + ["--limit-mm-per-prompt", json.dumps({"image": 0, "video": 0}, separators=(",", ":"))]
                changed = True

            if ("gdn" in low or "fused_gdn" in low or "causal_conv1d" in low) and cur_extra_env.get("VLLM_GDN_DECODE_KERNEL") != "triton":
                cur_extra_env["VLLM_GDN_DECODE_KERNEL"] = "triton"
                changed = True

            if "flashinfer" in low and cur_extra_env.get("VLLM_USE_FLASHINFER_SAMPLER") != "0":
                cur_extra_env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
                changed = True

            if "cudaerrorunsupportedptxversion" in low:
                if not has_flag(next_args, "--attention-backend"):
                    next_args = next_args + ["--attention-backend", "TRITON_ATTN"]
                    changed = True
                if not has_flag(next_args, "--kernel-config.moe_backend"):
                    next_args = next_args + ["--kernel-config.moe_backend", "triton"]
                    changed = True
                if cur_extra_env.get("VLLM_GDN_DECODE_KERNEL") != "triton":
                    cur_extra_env["VLLM_GDN_DECODE_KERNEL"] = "triton"
                    changed = True
                if cur_extra_env.get("VLLM_USE_FLASHINFER_SAMPLER") != "0":
                    cur_extra_env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
                    changed = True
                if not has_flag(next_args, "--enforce-eager"):
                    next_args = next_args + ["--enforce-eager"]
                    changed = True

            if ("cutlass" in low or "cuda graph" in low or "cudagraph" in low or "inductor" in low) and not has_flag(next_args, "--enforce-eager"):
                next_args = next_args + ["--enforce-eager"]
                changed = True

            if ("mtp" in low or "speculative" in low) and has_flag(next_args, "--speculative-config"):
                next_args = remove_flag(next_args, "--speculative-config", True)
                changed = True

            if "fp8" in low and "kv" in low and get_flag(next_args, "--kv-cache-dtype") == "fp8":
                next_args = set_flag(next_args, "--kv-cache-dtype", "auto")
                changed = True

            if ("kv cache" in low or "out of memory" in low) and get_flag(next_args, "--max-model-len") == "262144":
                next_args = set_flag(next_args, "--max-model-len", "131072")
                changed = True

            if use_rust_frontend and ("rust_frontend" in low or "rust-frontend" in low or "panicked" in low or "grpc" in low):
                use_rust_frontend = False
                changed = True

            if not changed:
                if has_flag(next_args, "--speculative-config"):
                    next_args = remove_flag(next_args, "--speculative-config", True)
                    changed = True
                elif not has_flag(next_args, "--enforce-eager"):
                    next_args = next_args + ["--enforce-eager"]
                    changed = True
                elif use_rust_frontend:
                    use_rust_frontend = False
                    changed = True

            cur_args = next_args
            if not changed:
                break

        if not ok:
            print(err_msg[-6000:], flush=True)
            raise RuntimeError(f"vLLM startup failed for {repo_id}")

    print(f"[ACTIVE_VLLM_VER] {vllm_ver}", flush=True)
    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()
    print(f"[VRAM] {gpu_info}", flush=True)
    run("free -h", check=False, shell=True)

    print("\n=== [5/5] Reuse or start cloudflared tunnel & smoke test ===", flush=True)
    public_url = None
    cf_alive = subprocess.run(["pgrep", "-x", "cloudflared"], capture_output=True).returncode == 0
    if cf_alive and os.path.exists(cf_log):
        matches = re.findall(r"https://[-a-zA-Z0-9]+\.trycloudflare\.com", open(cf_log, "r", errors="replace").read())
        if matches:
            public_url = matches[-1]
            print(f"[OK] Reusing tunnel: {public_url}", flush=True)

    if not public_url:
        for attempt in range(1, 4):
            run("pkill -x cloudflared || true", check=False, shell=True)
            time.sleep(1)
            open(cf_log, "w").close()
            subprocess.Popen(
                ["/usr/local/bin/cloudflared", "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
                stdout=open(cf_log, "a"),
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            dl = time.time() + 45
            while time.time() < dl:
                txt = open(cf_log, "r", errors="replace").read()
                matches = re.findall(r"https://[-a-zA-Z0-9]+\.trycloudflare\.com", txt)
                if matches:
                    public_url = matches[-1]
                    break
                if "429" in txt:
                    print(f"[WARN] cloudflared attempt {attempt} hit 429, retrying...", flush=True)
                    break
                time.sleep(1)
            if public_url:
                break
            time.sleep(5)

    if not public_url:
        print(open(cf_log, "r", errors="replace").read()[-1500:], flush=True)
        raise RuntimeError("Failed to obtain trycloudflare.com URL after 3 attempts")

    t0 = time.time()
    req_body = json.dumps(
        {
            "model": served_model,
            "messages": [{"role": "user", "content": "Reply with exactly: 2+2=4"}],
            "max_tokens": 64,
            "temperature": 0.0,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=req_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        smoke_json = json.loads(resp.read().decode("utf-8", errors="replace"))
    latency_ms = int((time.time() - t0) * 1000)
    choice = (smoke_json.get("choices") or [{}])[0].get("message", {})
    snippet = (choice.get("content") or choice.get("reasoning_content") or choice.get("reasoning") or json.dumps(choice))[:200]
    print(f"[SMOKE_OK] latency={latency_ms}ms | response={snippet}", flush=True)
    print(f"DEPLOY_URL={public_url}", flush=True)
    print(f"DEPLOY_API={public_url}/v1", flush=True)


if __name__ == "__main__":
    main()
