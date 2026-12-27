#!/usr/bin/env bash
#
# Boot a RunPod serverless (load-balancer) worker for the hosted LingBot demo.
#
# The endpoint runs RunPod's stock image (runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404, the same
# torch 2.9.1 + CUDA 12.8 the paper used and already cached on their hosts) with this start command:
#
#   bash -c "curl -fsSL https://raw.githubusercontent.com/eaglstun/ml-fastframes/main/apps/lingbot/cloud/boot.sh | bash"
#
# so a code change ships with a git push and a worker restart, and no image is built or pushed.
# Cold start, measured on RTX PRO 6000 / H100 pods: ~25 s of pip, ~60-90 s to download ~19 GB of
# weights, then loading. Baking the weights into an image is the upgrade path if that hurts.
#
# Env (set on the endpoint): PORT (demo + /ping, default 8000), FF_REF (git ref, default main),
# FF_REPO (default the eaglstun fork), FF_SIZE (default 832x464).
set -euo pipefail

PORT=${PORT:-8000}
FF_REF=${FF_REF:-main}
FF_REPO=${FF_REPO:-https://github.com/eaglstun/ml-fastframes}
FF_SIZE=${FF_SIZE:-832x464}
ROOT=/workspace/ff
LINGBOT_PIN=1895d300d8ac936401689b26389f51cbd36530eb  # docs/lingbot.md
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1
export HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DISABLE_TELEMETRY=1

log() { echo "[boot $(date +%T)] $*"; }
# wait for every background job except the placeholder server; fail if any of them failed
wait_jobs() { local job; for job in $(jobs -p); do [ "$job" = "${PLACEHOLDER:-}" ] || wait "$job"; done; }

# Until demo.py owns the port, answer the load balancer's /ping with 204 ("initializing") instead
# of a refused connection, which RunPod can read as an unhealthy worker.
python3 - "$PORT" <<'PY' &
import http.server, sys
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(204); self.end_headers()
    def log_message(self, *a): pass
http.server.ThreadingHTTPServer(("0.0.0.0", int(sys.argv[1])), H).serve_forever()
PY
PLACEHOLDER=$!
log "placeholder /ping on :$PORT (pid $PLACEHOLDER)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if [ ! -d "$ROOT/.git" ]; then
  git clone -q --depth 1 --branch "$FF_REF" "$FF_REPO" "$ROOT" 2>/dev/null \
    || { git clone -q "$FF_REPO" "$ROOT" && git -C "$ROOT" checkout -q "$FF_REF"; }
else
  # FlashBoot can hand back a previous worker's disk: update it, or a push never reaches production
  git -C "$ROOT" fetch -q --depth 1 origin "$FF_REF" && git -C "$ROOT" checkout -q --force FETCH_HEAD
fi
cd "$ROOT"
log "code at $(git rev-parse --short HEAD)"
if [ ! -d upstream/lingbot-world-v2 ]; then
  git clone -q https://github.com/robbyant/lingbot-world-v2 upstream/lingbot-world-v2
  git -C upstream/lingbot-world-v2 checkout -q "$LINGBOT_PIN"
fi

# The base image has torch 2.9.1+cu128 but no torchvision, which upstream's image2video imports.
pip install -q --no-deps torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128 &
pip install -q "transformers>=5.10" safetensors einops ftfy regex pyyaml numpy "diffusers==0.31.0" easydict \
  imageio scipy tqdm "websockets>=15,<17" "Pillow>=12.3" "huggingface_hub[hf_xet]" &
wait_jobs
pip install -q -e . --no-deps
log "python deps installed"

download() { hf download "$@" >/dev/null; }
download apple/FastFrames-S --include 'lingbot-1.3b/*' --local-dir checkpoints &
download robbyant/lingbot-world-v2-1.3b-causal-fast \
  --local-dir checkpoints/lingbot-world-v2-1.3b-causal-fast/transformers &
download robbyant/lingbot-world-v2-14b-causal-fast \
  --include 'models_t5_umt5-xxl-enc-bf16.pth' --include 'Wan2.1_VAE.pth' --include 'google/umt5-xxl/*' \
  --local-dir checkpoints/lingbot-world-v2-14b-causal-fast &
wait_jobs
log "weights downloaded ($(du -sh checkpoints | cut -f1))"

kill "$PLACEHOLDER"; wait "$PLACEHOLDER" 2>/dev/null || true
log "starting demo.py on :$PORT"
# --public: bundled scenes only. --eager: no compile/autotune at cold start. --preload: /ping says
# 200 only once the model is loaded. --save-dir '': visitors' sessions are not recorded.
exec python apps/lingbot/demo.py --gpus 1 --host 0.0.0.0 --port "$PORT" --size "$FF_SIZE" \
  --lingbot-root upstream/lingbot-world-v2 --checkpoint-dir checkpoints \
  --examples-dir apps/lingbot/cloud/scenes --public --eager --preload --save-dir '' --idle-timeout 60
