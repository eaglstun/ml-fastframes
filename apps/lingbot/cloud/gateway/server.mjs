// Gateway between the GitHub Pages demo and the RunPod serverless LingBot worker.
//
// Browsers can't put an Authorization header on a WebSocket, and the RunPod endpoint needs one, so
// the key lives here. Per visitor: check the budget, wake the worker (poll /ping until 200), open
// wss://<endpoint>.api.runpod.ai/ws with the key, relay both ways (demo.py's protocol, unchanged),
// and close idle or overlong sessions.
//
// The daily cap models what RunPod bills: a worker is up while any visitor is connected and for the
// endpoint's idle timeout after the last one leaves (workersMax is 1, so there is never a second
// one). Spend = up-time x the tier's $/hr x a safety margin. It is an estimate: settle it against
// `runpodctl billing serverless`, the only authoritative number.
import fs from "node:fs";
import http from "node:http";
import { WebSocket, WebSocketServer } from "ws";

const env = process.env;
const num = (name, fallback) => (env[name] === undefined || env[name] === "" ? fallback : Number(env[name]));
const config = {
  host: env.HOST || "127.0.0.1",
  port: num("PORT", 3011),
  upstream: (env.UPSTREAM_URL || "").replace(/\/+$/, ""), // https://<endpoint-id>.api.runpod.ai
  token: env.RUNPOD_API_KEY || "",
  origins: (env.ALLOWED_ORIGINS || "https://eaglstun.github.io").split(",").map((s) => s.trim()).filter(Boolean),
  ratePerHour: num("GPU_RATE_PER_HOUR", 3.69), // RTX PRO 6000 serverless tier, 2026-11-26 price page
  capUsd: num("DAILY_CAP_USD", 20),
  margin: num("SPEND_MARGIN", 1.15), // overestimate on purpose: cold starts bill before /ping says 200
  endpointIdleS: num("ENDPOINT_IDLE_TIMEOUT_S", 300), // must match the endpoint's idleTimeout
  coldStartS: num("COLD_START_S", 240), // reserved when admitting a visitor to a cold worker
  idleKickS: num("IDLE_KICK_S", 90), // no camera input for this long ends a session
  maxSessionS: num("MAX_SESSION_S", 600),
  wakeTimeoutS: num("WAKE_TIMEOUT_S", 480),
  perIpDaily: num("PER_IP_DAILY_SESSIONS", 15),
  perIpConcurrent: num("PER_IP_CONCURRENT", 2),
  maxConnections: num("MAX_CONNECTIONS", 24),
  ledger: env.SPEND_FILE || new URL("./spend.json", import.meta.url).pathname,
};
const ALLOWED_TYPES = new Set(["start", "action", "displayed", "stop", "join_queue", "leave_queue", "activity"]);
const INPUT_TYPES = new Set(["start", "action", "join_queue"]); // what counts as a visitor being present

const log = (...args) => console.log(new Date().toISOString(), ...args);
const today = () => new Date().toISOString().slice(0, 10); // budgets reset at 00:00 UTC

// ---- spend model ---------------------------------------------------------------------------------
const spend = loadSpend();
let aliveUntil = 0; // ms: the worker is (or is about to be) up until then
let lastTick = Date.now();
let lastSaved = "";

function loadSpend() {
  try {
    const saved = JSON.parse(fs.readFileSync(config.ledger, "utf8"));
    if (saved.day === today()) return saved;
  } catch {}
  return { day: today(), billedS: 0, sessions: 0, refused: {} };
}

function saveSpend() {
  const text = JSON.stringify(spend);
  if (text === lastSaved) return;
  fs.writeFileSync(config.ledger + ".tmp", text);
  fs.renameSync(config.ledger + ".tmp", config.ledger);
  lastSaved = text;
}

function usd(seconds) {
  return (seconds * config.ratePerHour * config.margin) / 3600;
}

function spentUsd() {
  return usd(spend.billedS);
}

/** Accrue worker up-time since the last tick; roll the day over at UTC midnight. */
function tick() {
  const now = Date.now();
  if (activeUpstream() > 0 || waking) aliveUntil = Math.max(aliveUntil, now + config.endpointIdleS * 1000);
  const upTo = Math.min(now, aliveUntil);
  if (upTo > lastTick) spend.billedS += (upTo - lastTick) / 1000;
  lastTick = now;
  if (spend.day !== today()) {
    log(`day ${spend.day} closed: ~$${spentUsd().toFixed(2)} (${(spend.billedS / 60).toFixed(1)} worker-min), ${spend.sessions} sessions`);
    Object.assign(spend, { day: today(), billedS: 0, sessions: 0, refused: {} });
    perIp.clear();
  }
  saveSpend();
}

/** What admitting one more visitor could cost before the cap stops them. */
function admissionCost() {
  const warm = Date.now() < aliveUntil;
  return usd((warm ? 0 : config.coldStartS) + config.endpointIdleS + 60);
}

function budgetState() {
  const spent = spentUsd();
  const remaining = Math.max(0, config.capUsd - spent);
  return {
    spentUsd: +spent.toFixed(2),
    capUsd: config.capUsd,
    remainingMinutes: Math.floor((remaining / (config.ratePerHour * config.margin)) * 60),
    resetsAt: new Date(new Date().setUTCHours(24, 0, 0, 0)).toISOString(),
  };
}

// ---- worker wake-up ------------------------------------------------------------------------------
let waking = null; // shared promise while some visitor is waking the worker

async function pingUpstream() {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 15000);
  try {
    const res = await fetch(`${config.upstream}/ping`, {
      headers: { Authorization: `Bearer ${config.token}` },
      signal: controller.signal,
    });
    return res.status;
  } catch {
    return 0;
  } finally {
    clearTimeout(timer);
  }
}

/** Resolve once the worker's /ping answers 200; one poller however many visitors are waiting. */
function wake() {
  if (!waking) {
    waking = (async () => {
      const started = Date.now();
      while (Date.now() - started < config.wakeTimeoutS * 1000) {
        const status = await pingUpstream();
        if (status === 200) {
          log(`worker ready after ${((Date.now() - started) / 1000).toFixed(0)} s`);
          return true;
        }
        await new Promise((r) => setTimeout(r, 3000));
      }
      log("worker did not become ready");
      return false;
    })().finally(() => {
      tick();
      waking = null;
    });
    tick();
  }
  return waking;
}

// ---- sessions ------------------------------------------------------------------------------------
const sessions = new Set();
const perIp = new Map(); // ip -> sessions started today

function activeUpstream() {
  let n = 0;
  for (const s of sessions) if (s.upstream && s.upstream.readyState === WebSocket.OPEN) n += 1;
  return n;
}

function concurrentFor(ip) {
  let n = 0;
  for (const s of sessions) if (s.ip === ip) n += 1;
  return n;
}

const send = (socket, message) => {
  if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
};

function closeSession(session, reason, message) {
  if (session.closed) return;
  session.closed = true;
  sessions.delete(session);
  if (reason) send(session.browser, { type: "gateway", state: "closed", reason, message });
  session.browser.close(1000, reason || "closed");
  if (session.upstream) session.upstream.close();
  log(`session ${session.id} closed (${reason || "browser left"}) after ${((Date.now() - session.started) / 1000).toFixed(0)} s`);
  tick();
}

function refuse(browser, reason, message) {
  spend.refused[reason] = (spend.refused[reason] || 0) + 1;
  send(browser, { type: "gateway", state: "refused", reason, message, budget: budgetState() });
  browser.close(1000, reason);
}

async function admit(browser, ip) {
  tick();
  if (!config.upstream || !config.token) return refuse(browser, "offline", "The demo backend isn't configured yet.");
  if (spentUsd() + admissionCost() > config.capUsd) {
    return refuse(browser, "budget", "Today's GPU budget is spent. The demo resets at 00:00 UTC.");
  }
  if (sessions.size >= config.maxConnections) return refuse(browser, "full", "Too many visitors right now. Try again in a few minutes.");
  if (concurrentFor(ip) >= config.perIpConcurrent) return refuse(browser, "concurrent", "This demo is already open in another tab.");
  if ((perIp.get(ip) || 0) >= config.perIpDaily) return refuse(browser, "daily", "You've explored a lot today. Come back tomorrow.");
  perIp.set(ip, (perIp.get(ip) || 0) + 1);
  spend.sessions += 1;

  const session = { id: Math.random().toString(36).slice(2, 8), ip, browser, upstream: null, started: Date.now(), lastInput: Date.now(), closed: false };
  sessions.add(session);
  log(`session ${session.id} from ${ip}: ${sessions.size} open, ~$${spentUsd().toFixed(2)} spent today`);
  browser.on("close", () => closeSession(session));
  browser.on("error", () => closeSession(session));
  browser.on("message", (data, isBinary) => fromBrowser(session, data, isBinary));

  const warm = Date.now() < aliveUntil;
  send(browser, { type: "gateway", state: "waking", warm, budget: budgetState(), idleKickS: config.idleKickS, maxSessionS: config.maxSessionS });
  const waitStarted = Date.now();
  const progress = setInterval(() => send(browser, { type: "gateway", state: "waking", warm, elapsedS: Math.round((Date.now() - waitStarted) / 1000) }), 2000);
  const ready = await wake();
  clearInterval(progress);
  if (session.closed) return;
  if (!ready) return closeSession(session, "unavailable", "No GPU came up in time. Please try again shortly.");

  const upstream = new WebSocket(`${config.upstream.replace(/^http/, "ws")}/ws`, {
    headers: { Authorization: `Bearer ${config.token}` },
    perMessageDeflate: false,
    maxPayload: 16 * 1024 * 1024,
  });
  session.upstream = upstream;
  session.lastInput = Date.now(); // the wake-up wait doesn't count against the visitor
  upstream.on("open", () => {
    tick();
    send(browser, { type: "gateway", state: "connected", budget: budgetState() });
  });
  upstream.on("message", (data, isBinary) => {
    if (browser.readyState === WebSocket.OPEN) browser.send(data, { binary: isBinary });
  });
  upstream.on("close", () => closeSession(session, session.closed ? null : "worker", "The GPU worker closed the connection."));
  upstream.on("error", (error) => {
    log(`session ${session.id} upstream error: ${error.message}`);
    closeSession(session, "worker", "Lost the connection to the GPU worker.");
  });
}

function fromBrowser(session, data, isBinary) {
  if (isBinary || data.length > 4096) return; // controls are small JSON; nothing else goes upstream
  let message;
  try {
    message = JSON.parse(data.toString());
  } catch {
    return;
  }
  if (!message || typeof message !== "object" || !ALLOWED_TYPES.has(message.type)) return;
  if (INPUT_TYPES.has(message.type)) session.lastInput = Date.now();
  if (session.upstream && session.upstream.readyState === WebSocket.OPEN) session.upstream.send(JSON.stringify(message));
}

// Idle and length limits: an idle visitor holding the socket would keep a paid worker awake.
setInterval(() => {
  const now = Date.now();
  for (const session of [...sessions]) {
    if (!session.upstream) continue; // still waking
    if (now - session.lastInput > config.idleKickS * 1000) {
      closeSession(session, "idle", "Session ended after inactivity. Start again any time.");
    } else if (now - session.started > config.maxSessionS * 1000) {
      closeSession(session, "time", "That's the session limit. Start again to keep exploring.");
    }
  }
  if (spentUsd() >= config.capUsd) {
    for (const session of [...sessions]) closeSession(session, "budget", "Today's GPU budget is spent. The demo resets at 00:00 UTC.");
  }
  tick();
}, 5000);

// ---- HTTP + WebSocket server ---------------------------------------------------------------------
function cors(req, res) {
  const origin = req.headers.origin;
  if (origin && config.origins.includes(origin)) {
    res.setHeader("Access-Control-Allow-Origin", origin);
    res.setHeader("Vary", "Origin");
  }
}

const server = http.createServer((req, res) => {
  cors(req, res);
  const path = new URL(req.url, "http://x").pathname;
  if (path === "/status" || path === "/healthz") {
    tick();
    const body = {
      worker: waking ? "waking" : Date.now() < aliveUntil ? "warm" : "asleep",
      sessions: sessions.size,
      budget: budgetState(),
      ...(path === "/healthz" ? { configured: !!(config.upstream && config.token), day: spend.day, workerMinutes: +(spend.billedS / 60).toFixed(1), sessionsToday: spend.sessions, refused: spend.refused } : {}),
    };
    res.writeHead(200, { "Content-Type": "application/json", "Cache-Control": "no-store" });
    return res.end(JSON.stringify(body));
  }
  res.writeHead(404, { "Content-Type": "text/plain" });
  res.end("Not found");
});

const wss = new WebSocketServer({ noServer: true, perMessageDeflate: false, maxPayload: 64 * 1024 });
server.on("upgrade", (req, socket, head) => {
  const path = new URL(req.url, "http://x").pathname;
  const origin = req.headers.origin;
  if (path !== "/ws" || !origin || !config.origins.includes(origin)) {
    socket.write("HTTP/1.1 403 Forbidden\r\n\r\n");
    return socket.destroy();
  }
  const ip = req.headers["x-real-ip"] || req.socket.remoteAddress || "unknown";
  wss.handleUpgrade(req, socket, head, (browser) => {
    admit(browser, String(ip)).catch((error) => {
      log(`admit failed: ${error.stack || error}`);
      browser.close(1011, "error");
    });
  });
});

// Browsers answer protocol pings on their own, so this keeps nginx and the socket from idling out.
setInterval(() => {
  for (const session of sessions) {
    if (session.browser.readyState === WebSocket.OPEN) session.browser.ping();
    if (session.upstream && session.upstream.readyState === WebSocket.OPEN) session.upstream.ping();
  }
}, 20000);

server.listen(config.port, config.host, () => {
  log(`gateway on http://${config.host}:${config.port} -> ${config.upstream || "(no upstream)"}; cap $${config.capUsd}/day at $${config.ratePerHour}/hr x${config.margin}; origins ${config.origins.join(", ")}`);
});
for (const signal of ["SIGINT", "SIGTERM"]) {
  process.on(signal, () => {
    tick();
    process.exit(0);
  });
}
