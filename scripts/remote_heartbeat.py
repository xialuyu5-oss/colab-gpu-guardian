import json
import os
import re
import subprocess
import time
import urllib.request

PORT = int(os.environ.get("GUARDIAN_PORT", "8000"))
SERVED_MODEL = os.environ.get("GUARDIAN_SERVED_MODEL", "qwen4-35b-a3b")
CF_LOG = os.environ.get("GUARDIAN_CF_LOG", "/content/cloudflared_llm.log")

with open("/content/client_hb", "w") as f:
    f.write(str(int(time.time())) + "\n")

vllm_up = 0
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=3) as r:
        if r.status == 200 and SERVED_MODEL in r.read().decode("utf-8", "ignore"):
            vllm_up = 1
except Exception:
    pass

cf_up = 1 if subprocess.run(["pgrep", "-x", "cloudflared"], capture_output=True).returncode == 0 else 0
url = "none"
if os.path.exists(CF_LOG):
    txt = open(CF_LOG, "r", errors="replace").read()
    matches = re.findall(r"https://[-a-zA-Z0-9]+\.trycloudflare\.com", txt)
    if matches:
        url = matches[-1]

running = 0
waiting = 0
prompt_tokens = None
gen_tokens = None

if vllm_up:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=3) as mr:
            mtxt = mr.read().decode("utf-8", "replace")
        for line in mtxt.splitlines():
            if not line or line.startswith("#"):
                continue
            if line.startswith("vllm:num_requests_running"):
                running += int(float(line.rsplit(None, 1)[-1]))
            elif line.startswith("vllm:num_requests_waiting"):
                waiting += int(float(line.rsplit(None, 1)[-1]))
            elif line.startswith("vllm:prompt_tokens_total"):
                prompt_tokens = int(float(line.rsplit(None, 1)[-1])) + (prompt_tokens or 0)
            elif line.startswith("vllm:generation_tokens_total"):
                gen_tokens = int(float(line.rsplit(None, 1)[-1])) + (gen_tokens or 0)
    except Exception:
        pass

reason = "ok"
if not (vllm_up and cf_up and url != "none"):
    if not vllm_up:
        reason = "vllm_down"
    elif not cf_up:
        reason = "cloudflared_down"
    else:
        reason = "tunnel_url_missing"

payload = {
    "healthy": bool(vllm_up and cf_up and url != "none"),
    "reason": reason,
    "vllm": vllm_up,
    "cf": cf_up,
    "url": url,
    "metrics": {
        "running": running,
        "waiting": waiting,
        "prompt_tokens": prompt_tokens,
        "gen_tokens": gen_tokens,
    },
}
print("HB_JSON=" + json.dumps(payload, separators=(",", ":")))
