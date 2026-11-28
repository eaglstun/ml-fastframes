#!/usr/bin/env bash
# Deploy the demo gateway to the pinecone droplet under PM2, as `eric` (no sudo, so it runs from
# Claude Code). The one-time nginx vhost needs sudo in a real terminal: see nginx/README in ../README.md.
#
# Never touches .env on the box: the RunPod key is put there once by hand (chmod 600) and survives
# every deploy.
set -euo pipefail
HOST="${DEPLOY_HOST:-eric@68.183.63.41}"
REMOTE=/home/eric/fastframes-gateway
APP=fastframes-gateway
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

node --check "$HERE/server.mjs"
ssh "$HOST" "mkdir -p $REMOTE"
rsync -az "$HERE/server.mjs" "$HERE/package.json" "$HERE/package-lock.json" "$HOST:$REMOTE/"
ssh "$HOST" "cd $REMOTE && npm ci --omit=dev --no-audit --no-fund --silent"
if ! ssh "$HOST" "test -f $REMOTE/.env"; then
  cat >&2 <<MSG
No .env on the droplet; the gateway would start with no upstream. Create it once:
  ssh $HOST
  cp $REMOTE/.env.example $REMOTE/.env  # (or write it by hand) then set UPSTREAM_URL and RUNPOD_API_KEY
  chmod 600 $REMOTE/.env
MSG
  rsync -az "$HERE/.env.example" "$HOST:$REMOTE/"
  exit 1
fi
# --max-memory-restart: a 2 GB box with ~20 sites; a leak here must not take them down
ssh "$HOST" "cd $REMOTE && (pm2 describe $APP >/dev/null 2>&1 \
  && pm2 restart $APP --update-env \
  || pm2 start server.mjs --name $APP --node-args='--env-file=.env' --max-memory-restart 150M --time) && pm2 save >/dev/null"
sleep 2
ssh "$HOST" "curl -s http://127.0.0.1:3011/healthz; echo"
