#!/usr/bin/env bash
#
# Create the RunPod serverless endpoint for the hosted LingBot demo (API v2: v1 can't make a
# LOAD_BALANCER endpoint).
#
#   RUNPOD_API_KEY=... apps/lingbot/cloud/create-endpoint.sh [git-ref]
#
# Cost guardrails (lessons from refusal-gpt's endpoint, docs/cost.md there):
#   * A worker starts as soon as the endpoint exists, before any request. Create it when you're
#     ready to test, and write the ledger line first.
#   * workersMax 1: one GPU, ever. The gateway's daily cap assumes it.
#   * idleTimeout 300 s: visitors who arrive inside five minutes skip a 2-3 minute cold start.
#     The gateway's ENDPOINT_IDLE_TIMEOUT_S must match it, since it bills that tail per session.
#   * PORT and PORT_HEALTH set explicitly: without them RunPod injects 80, which nothing listens on.
#   * Teardown is only real when a re-query no longer lists the endpoint.
set -euo pipefail
: "${RUNPOD_API_KEY:?set RUNPOD_API_KEY}"
REF=${1:-main}
POOL=${POOL:-BLACKWELL_96} # RTX PRO 6000 (96 GB): 596 ms per 832x464 chunk eager, $3.69/hr (MAC.md#hosted-demo)
IMAGE=runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404
LEDGER="$(cd "$(dirname "$0")/../../.." && pwd)/deploy/runpod/ledger.jsonl"
START="curl -fsSL https://raw.githubusercontent.com/eaglstun/ml-fastframes/${REF}/apps/lingbot/cloud/boot.sh | bash"

BODY=$(python3 - "$REF" "$POOL" "$IMAGE" "$START" <<'PY'
import json, sys
ref, pool, image, start = sys.argv[1:]
print(json.dumps({
    "name": "fastframes-lingbot", "image": image, "type": "LOAD_BALANCER",
    "gpu": {"pools": [pool], "count": 1},
    "workers": {"min": 0, "max": 1, "idleTimeout": 300},
    "flashboot": "FLASHBOOT", "scaling": {"type": "REQUEST_COUNT", "requestCount": 1},
    "disk": 60, "ports": ["8000/http"],
    "args": f"bash -c {json.dumps(start)}",
    "env": {"PORT": "8000", "PORT_HEALTH": "8000", "FF_REF": ref, "FF_SIZE": "832x464"},
}))
PY
)
echo "{\"date\": \"$(date -u +%F)\", \"action\": \"runpod_endpoint_create\", \"resource\": \"fastframes-lingbot LOAD_BALANCER $POOL max 1 idle 300s ref $REF\", \"state\": \"PENDING\", \"cost_usd\": null}" >> "$LEDGER"
RESP=$(curl -sS -X POST https://api.runpod.io/v2/serverless -H "Authorization: Bearer $RUNPOD_API_KEY" \
  -H "Content-Type: application/json" -d "$BODY")
ID=$(printf '%s' "$RESP" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("id",""))' 2>/dev/null || true)
if [ -z "$ID" ]; then
  echo "CREATE FAILED (nothing should be billing; verify with a GET on /v2/serverless):"
  printf '%s\n' "$RESP" | head -c 1200
  exit 1
fi
echo "{\"date\": \"$(date -u +%F)\", \"action\": \"runpod_endpoint_create\", \"resource_id\": \"$ID\", \"state\": \"CREATED\", \"note\": \"a worker is booting now and bills until idle; teardown: DELETE /v2/serverless/$ID then re-query\"}" >> "$LEDGER"
echo "endpoint: $ID"
echo "gateway:  UPSTREAM_URL=https://$ID.api.runpod.ai"
echo "ping:     curl -H \"Authorization: Bearer \$RUNPOD_API_KEY\" https://$ID.api.runpod.ai/ping"
