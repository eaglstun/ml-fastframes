# Hosted LingBot demo (World Explorer)

A public page where visitors steer a camera through a world LingBot-World 1.3B generates as they move.

```
GitHub Pages (apps/lingbot/site)          pinecone droplet                 RunPod Serverless
 scene picker + Three.js steering map  ─▶  fastframes.pinecone.website ─▶  LOAD_BALANCER endpoint, max 1 worker
 16 fps playback, WASD / touch pad   wss    gateway/server.mjs (PM2)   wss  RTX PRO 6000, stock runpod/pytorch
                                            key, daily cap, idle kick        boot.sh → demo.py --public --eager
```

- **Worker** (`boot.sh`): RunPod's stock `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404` image (torch
  2.9.1 + CUDA 12.8, as in the paper) clones this repo at `FF_REF`, installs the extras, downloads ~19 GB
  of weights and runs `apps/lingbot/demo.py --public --eager --preload`. The WebSocket protocol is the
  demo's own. A code change ships with a push plus a worker restart; no image is built.
- **Gateway** (`gateway/`): holds the RunPod key (browsers can't put headers on a WebSocket), wakes the
  worker by polling `/ping`, relays the socket, and ends idle (90 s) or long (10 min) sessions. It keeps the
  daily cap by modelling what RunPod bills.
- **Page** (`../site/`): built by `site/build.py` together with `scenes/`, the same directory the worker
  offers, and published by `.github/workflows/pages.yml`.
- **Scenes** (`scenes/<id>/`): `image.jpg` (Z-Image Turbo, 1280×704), `prompt.txt` (the LingBot prompt;
  `--public` ignores visitors' text), `label.txt`, `depth.png` (`make_depth.py`, for the steering map only),
  `image_prompt.txt` (what made the image).

## Measured (2026-11-28)

`apps/lingbot/latency.py`, 832×464 unless noted, one chunk = 16 frames = 1 s of video:

| GPU (serverless $/hr) |  eager | compiled | compiled 576×320 | peak memory |
| --------------------- | -----: | -------: | ---------------: | ----------: |
| RTX PRO 6000 ($3.69)  | 596 ms |   566 ms |           191 ms |       37 GB |
| H100 SXM ($5.89)      | 438 ms |   362 ms |           138 ms |       38 GB |
| B200 ($12.19, README) |      — |   221 ms |                — |           — |

24 GB cards (4090) don't fit. Compilation took 4-5 minutes per size for a 5-20% gain, so the worker runs
eager. A WebSocket through RunPod's load balancer held for 120 s of 200 KB echoes and across 50 s gaps
(the 30 s limit refusal-gpt hits is per HTTP request). The `BLACKWELL_96` pool also contains the
power-limited Max-Q workstation card, which will be somewhat slower than the server card measured here.

## Costs and limits

- $3.69/hr while a worker is up, which is while anyone is connected and 300 s after the last visitor.
  A lone 2-minute visit costs about $0.43 with that tail; back-to-back visits about $0.12 each.
- `DAILY_CAP_USD=20` in the gateway, with a 1.15 margin: about 280 worker-minutes a day. Visitors are
  refused once the cap (plus what admitting them could cost) is reached; it resets at 00:00 UTC.
- The cap is the gateway's estimate. The truth is `runpodctl billing serverless`.
- Hard backstops: `workersMax` 1 (at most $88.56/day if something held a worker up all day) and the
  account's RunPod spend limit.

## Runbook

```bash
# endpoint (writes deploy/runpod/ledger.jsonl before anything can bill)
RUNPOD_API_KEY=... apps/lingbot/cloud/create-endpoint.sh main

# gateway: first time, create /home/eric/fastframes-gateway/.env from gateway/.env.example (chmod 600),
# install the vhost (needs sudo, so a real terminal), then deploy
sudo cp apps/lingbot/cloud/gateway/nginx-fastframes.pinecone.website /etc/nginx/sites-available/fastframes.pinecone.website
sudo ln -s ../sites-available/fastframes.pinecone.website /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx
apps/lingbot/cloud/gateway/deploy.sh

# health: budget, worker-minutes and refusals today
curl -s https://fastframes.pinecone.website/healthz
# real spend
runpodctl billing serverless
# end to end (costs GPU time)
node apps/lingbot/site/e2e.mjs https://eaglstun.github.io/ml-fastframes/
# local: demo.py on a Mac + gateway + built site, no GPU bill
.venv/bin/python apps/lingbot/demo.py --gpus 1 --size 576x320 --lingbot-root upstream/lingbot-world-v2 \
    --examples-dir apps/lingbot/cloud/scenes --public --preload --save-dir ''
(cd apps/lingbot/cloud/gateway && UPSTREAM_URL=http://127.0.0.1:8000 RUNPOD_API_KEY=x \
    ALLOWED_ORIGINS=http://127.0.0.1:8080 node server.mjs)
python3 apps/lingbot/site/build.py _site && python3 -m http.server -d _site 8080
# open http://127.0.0.1:8080/?gateway=http://127.0.0.1:3011
```

Teardown: `DELETE https://api.runpod.io/v2/serverless/<id>`, then re-query until it is gone. A delete call
that returned 204 is not proof.
