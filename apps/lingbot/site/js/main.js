// World Explorer page: scene picker, gateway connection, 16 fps playback, keyboard/touch controls.
// The WebSocket protocol is apps/lingbot/demo.py's, relayed by apps/lingbot/cloud/gateway, which adds
// {type: "gateway"} messages for waking the GPU, budget refusals and session limits.
import { SteeringMap } from "./world.js";

const params = new URLSearchParams(location.search);
const GATEWAY = (params.get("gateway") || "https://fastframes.pinecone.website").replace(/\/+$/, "");
const FPS = 16;
const FRAME_MS = 1000 / FPS;
const HORIZON_CHUNKS = 60; // demo_worker.LATENTS (240) / 4 latents per chunk
const LOOKAHEAD_FRAMES = 16; // ask for the next chunk while at most one chunk is still queued to play

const $ = (id) => document.getElementById(id);
const ui = {
  intro: $("intro"), explore: $("explore"), scenes: $("scenes"), frame: $("frame"), overlay: $("overlay"),
  overlayTitle: $("overlayTitle"), overlaySub: $("overlaySub"), sceneName: $("sceneName"), hudAction: $("hudAction"),
  hudLatency: $("hudLatency"), horizonFill: $("horizonFill"), toast: $("toast"), gpuPill: $("gpuPill"), gpuLabel: $("gpuLabel"),
  statModel: $("statModel"), statTotal: $("statTotal"), statSeconds: $("statSeconds"), statBudget: $("statBudget"),
  restart: $("restartBtn"), back: $("backBtn"), mapCanvas: $("mapCanvas"),
};
const ctx = ui.frame.getContext("2d");
const map = new SteeringMap(ui.mapCanvas);
const LABELS = { idle: "Hold", forward: "Forward", backward: "Back", left: "Step left", right: "Step right", yaw_left: "Turn left", yaw_right: "Turn right" };
const KEYS = {
  KeyW: "forward", ArrowUp: "forward", KeyS: "backward", ArrowDown: "backward", KeyA: "left", KeyD: "right",
  KeyQ: "yaw_left", ArrowLeft: "yaw_left", KeyE: "yaw_right", ArrowRight: "yaw_right",
};

const state = {
  scenes: [], scene: null, socket: null, linked: false, access: "available", startSent: false,
  ready: false, inFlight: null, terminal: false, held: [], metadata: [], frames: [], nextFrameAt: 0,
  chunks: 0, sequence: 0, sent: new Map(), closedReason: null, decoding: Promise.resolve(),
};

// ---- small UI helpers ------------------------------------------------------------------------------
function overlay(title, sub = "", { spinner = true } = {}) {
  ui.overlay.classList.remove("gone");
  ui.overlay.classList.toggle("static", !spinner);
  ui.overlayTitle.textContent = title;
  ui.overlaySub.textContent = sub;
}
const hideOverlay = () => ui.overlay.classList.add("gone");
let toastTimer = 0;
function toast(message, kind = "error") {
  ui.toast.textContent = message;
  ui.toast.className = `toast ${kind === "info" ? "info" : ""}`;
  ui.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (ui.toast.hidden = true), 7000);
}
function pill(kind, text) {
  ui.gpuPill.className = `gpu-pill ${kind}`;
  ui.gpuLabel.textContent = text;
}
function budget(b) {
  if (!b) return;
  ui.statBudget.textContent = b.remainingMinutes > 0 ? `~${b.remainingMinutes} min left` : "spent";
}
const mmss = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

function drawImage(source) {
  ctx.drawImage(source, 0, 0, ui.frame.width, ui.frame.height);
}

// ---- scenes ----------------------------------------------------------------------------------------
async function loadScenes() {
  const res = await fetch("scenes/scenes.json");
  state.scenes = await res.json();
  for (const scene of state.scenes) {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "scene";
    card.setAttribute("role", "listitem");
    card.innerHTML = `<img alt="" loading="lazy" src="${scene.thumb}"><span></span>`;
    card.querySelector("span").textContent = scene.label;
    card.addEventListener("click", () => openScene(scene));
    ui.scenes.append(card);
  }
  const wanted = state.scenes.find((s) => s.id === location.hash.slice(1));
  if (wanted) openScene(wanted);
}

async function openScene(scene) {
  state.scene = scene;
  history.replaceState(null, "", `#${scene.id}`);
  ui.intro.hidden = true;
  ui.explore.hidden = false;
  ui.sceneName.textContent = scene.label;
  window.scrollTo({ top: 0, behavior: "smooth" });
  resetWorld();
  const still = new Image();
  still.src = scene.image;
  still.decode().then(() => state.scene === scene && drawImage(still)).catch(() => {});
  map.load({ image: scene.image, depth: scene.depth }).catch((e) => console.warn(e));
  if (state.socket && state.linked) sendStart();
  else connect();
}

function resetWorld() {
  state.ready = false;
  state.inFlight = null;
  state.terminal = false;
  state.metadata = [];
  for (const f of state.frames) f.bitmap.close?.();
  state.frames = [];
  state.chunks = 0;
  state.startSent = false;
  ui.statSeconds.textContent = "0";
  ui.horizonFill.style.width = "0%";
  ui.hudAction.textContent = "—";
  map.reset();
}

function backToScenes() {
  closeSocket();
  ui.explore.hidden = true;
  ui.intro.hidden = false;
  history.replaceState(null, "", location.pathname + location.search);
  pollStatus();
}

// ---- connection ------------------------------------------------------------------------------------
function connect() {
  closeSocket();
  state.closedReason = null;
  overlay("Connecting…");
  const socket = new WebSocket(`${GATEWAY.replace(/^http/, "ws")}/ws`);
  socket.binaryType = "arraybuffer";
  state.socket = socket;
  socket.onmessage = (event) => {
    if (socket !== state.socket) return;
    if (typeof event.data !== "string") {
      const meta = state.metadata.shift(); // pair with its JSON header now, decode in arrival order
      state.decoding = state.decoding.then(() => onFrames(meta, event.data)).catch((e) => toast(e.message));
      return;
    }
    let message;
    try { message = JSON.parse(event.data); } catch { return; }
    if (message.type === "gateway") onGateway(message);
    else onServer(message);
  };
  socket.onclose = () => {
    if (socket !== state.socket) return;
    state.socket = null;
    state.linked = false;
    state.ready = false;
    if (!state.closedReason) {
      overlay("Disconnected", "Press a move key or Restart to reconnect.", { spinner: false });
      state.closedReason = "network";
    }
    pill("", "GPU idle");
  };
}

function closeSocket() {
  const socket = state.socket;
  state.socket = null;
  state.linked = false;
  if (socket && socket.readyState <= WebSocket.OPEN) {
    try { socket.send(JSON.stringify({ type: "stop" })); } catch {}
    socket.close();
  }
}

function send(message) {
  if (state.socket && state.socket.readyState === WebSocket.OPEN) {
    state.socket.send(JSON.stringify(message));
    return true;
  }
  return false;
}

function sendStart() {
  if (!state.scene) return;
  resetWorld();
  state.startSent = true;
  const seed = Math.floor(Math.random() * 2 ** 31);
  send({ type: "start", example: state.scene.id, prompt: "", seed });
  overlay("Preparing your world…", "Conditioning the model on this place.");
}

function onGateway(message) {
  budget(message.budget);
  switch (message.state) {
    case "waking": {
      pill("waking", "GPU waking");
      const elapsed = message.elapsedS || 0;
      if (message.warm) overlay("Connecting to the GPU…", elapsed > 4 ? `${mmss(elapsed)}` : "");
      else overlay("Waking a GPU…", `Cold start, usually 2–3 minutes: the worker installs, downloads ~19 GB of weights and loads the model. ${elapsed ? mmss(elapsed) : ""}`);
      break;
    }
    case "connected":
      state.linked = true;
      pill("warm", "GPU awake");
      overlay("Connected", "Joining…");
      break;
    case "refused":
    case "closed":
      state.closedReason = message.reason || "closed";
      state.ready = false;
      pill(message.reason === "budget" ? "closed" : "", message.reason === "budget" ? "Budget spent today" : "GPU idle");
      overlay(message.reason === "idle" ? "Paused" : message.state === "refused" ? "Can't start right now" : "Session ended",
        `${message.message || ""} ${["idle", "time", "worker", "network"].includes(message.reason) ? "Press a move key or Restart to continue." : ""}`.trim(),
        { spinner: false });
      break;
  }
}

function onServer(message) {
  switch (message.type) {
    case "queue_state":
      state.access = message.status;
      if (message.status === "busy") {
        send({ type: "join_queue" });
        overlay("Someone else is exploring", "You're in line; your world starts when it's your turn.");
      } else if (message.status === "queued") {
        overlay("You're in line", `Position ${message.position}. One explorer at a time; idle explorers are moved along after a minute.`);
      } else if ((message.status === "available" || message.status === "owner") && !state.startSent) {
        sendStart();
      }
      break;
    case "status":
      if (message.state === "preparing") overlay("Preparing your world…", "Conditioning the model on this place.");
      if (message.state === "ready" && !state.ready) {
        state.ready = true;
        maybeRequest();
      }
      if (message.state === "complete") state.terminal = true;
      break;
    case "session":
      if (message.status === "stopped" && message.reason === "idle_timeout") {
        state.closedReason = "idle";
        overlay("Paused", "Your turn ended so the next person could explore. Press a move key to rejoin the line.", { spinner: false });
      }
      break;
    case "chunk":
      state.metadata.push(message);
      break;
    case "error":
      toast(message.message || "The GPU worker reported an error.");
      break;
  }
}

async function onFrames(meta, buffer) {
  if (!meta) return;
  const sent = meta.request_id ? state.sent.get(meta.request_id) : null;
  if (meta.request_id) state.sent.delete(meta.request_id);
  const action = sent ? sent.action : "idle";
  if (state.inFlight === meta.request_id) state.inFlight = null;
  if (meta.request_id === null) state.inFlight = null; // the world's first chunk
  send({ type: "displayed", chunk_index: meta.chunk_index }); // let the worker take the next action now
  state.chunks += 1;
  state.terminal = !!meta.terminal;
  ui.statModel.textContent = `${Math.round(meta.model_ms)} ms`;
  ui.horizonFill.style.width = `${Math.min(100, (state.chunks / HORIZON_CHUNKS) * 100)}%`;

  let offset = 0;
  const bitmaps = [];
  for (const size of meta.frame_sizes) {
    bitmaps.push(createImageBitmap(new Blob([buffer.slice(offset, offset + size)], { type: "image/jpeg" })));
    offset += size;
  }
  const decoded = await Promise.all(bitmaps);
  decoded.forEach((bitmap, i) => state.frames.push({ bitmap, first: i === 0, action, sentAt: sent?.at, count: decoded.length }));
  hideOverlay();
  maybeRequest();
  if (state.terminal) {
    setTimeout(() => overlay("World complete", "Every world lasts a minute of video. Restart or pick another place.", { spinner: false }),
      (state.frames.length * FRAME_MS) + 200);
  }
}

// ---- playback (16 fps, one chunk of look-ahead) -----------------------------------------------------
function playback(now) {
  requestAnimationFrame(playback);
  if (!state.frames.length) return;
  if (now - state.nextFrameAt > 250) state.nextFrameAt = now; // we fell behind or were waiting: restart the clock
  if (now < state.nextFrameAt) return;
  const frame = state.frames.shift();
  drawImage(frame.bitmap);
  frame.bitmap.close?.();
  state.nextFrameAt += FRAME_MS;
  if (frame.first) {
    map.play(frame.action, frame.count * FRAME_MS);
    ui.hudAction.textContent = LABELS[frame.action] || frame.action;
    const seconds = state.chunks; // ~1 s of video per chunk
    ui.statSeconds.textContent = String(seconds);
    if (frame.sentAt) {
      const total = Math.round(performance.now() - frame.sentAt);
      ui.statTotal.textContent = `${total} ms`;
      ui.hudLatency.textContent = `${total} ms`;
    }
  }
  maybeRequest();
}
requestAnimationFrame(playback);

function maybeRequest() {
  const action = state.held[state.held.length - 1];
  if (!action || !state.ready || state.inFlight || state.terminal || state.access !== "owner") return;
  if (state.frames.length > LOOKAHEAD_FRAMES) return;
  const id = `m${++state.sequence}`;
  if (!send({ type: "action", action, request_id: id })) return;
  state.inFlight = id;
  state.sent.set(id, { action, at: performance.now() });
}

// ---- input -----------------------------------------------------------------------------------------
function press(action) {
  if (!state.scene || ui.explore.hidden) return;
  if (!state.held.includes(action)) state.held.push(action);
  for (const key of document.querySelectorAll(`.key[data-action="${action}"]`)) key.classList.add("down");
  if (!state.socket) {
    connect(); // resumes after an idle kick, a session limit or a dropped connection
    return;
  }
  maybeRequest();
}
function release(action) {
  state.held = state.held.filter((a) => a !== action);
  for (const key of document.querySelectorAll(`.key[data-action="${action}"]`)) key.classList.remove("down");
}

addEventListener("keydown", (event) => {
  const action = KEYS[event.code];
  if (!action || event.metaKey || event.ctrlKey || event.altKey || ui.explore.hidden) return;
  event.preventDefault();
  if (!event.repeat) press(action);
});
addEventListener("keyup", (event) => {
  const action = KEYS[event.code];
  if (action) release(action);
});
addEventListener("blur", () => [...state.held].forEach(release));
for (const key of document.querySelectorAll(".key")) {
  const action = key.dataset.action;
  key.addEventListener("pointerdown", (event) => { event.preventDefault(); key.setPointerCapture(event.pointerId); press(action); });
  for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) key.addEventListener(type, () => release(action));
  key.addEventListener("contextmenu", (event) => event.preventDefault());
}
for (const button of document.querySelectorAll(".seg button")) {
  button.addEventListener("click", () => {
    document.querySelectorAll(".seg button").forEach((b) => b.classList.toggle("on", b === button));
    map.setView(button.dataset.view);
  });
}
ui.restart.addEventListener("click", () => (state.socket && state.linked ? sendStart() : connect()));
ui.back.addEventListener("click", backToScenes);

// ---- GPU status pill (no GPU is woken by this: it only reads the gateway's own bookkeeping) -------
async function pollStatus() {
  try {
    const res = await fetch(`${GATEWAY}/status`, { cache: "no-store" });
    const s = await res.json();
    budget(s.budget);
    if (!ui.explore.hidden && state.linked) return; // in a session the gateway's own messages drive the pill
    if (s.budget && s.budget.remainingMinutes <= 0) pill("closed", "GPU budget spent today");
    else if (s.worker === "warm") pill("warm", s.sessions ? `GPU awake · ${s.sessions} exploring` : "GPU awake");
    else if (s.worker === "waking") pill("waking", "GPU waking");
    else pill("", "GPU asleep · ~2–3 min to wake");
  } catch {
    pill("closed", "Demo backend unreachable");
  }
}
pollStatus();
setInterval(pollStatus, 30000);
loadScenes().catch((e) => toast(`Could not load scenes: ${e.message}`));
