// End-to-end check of the World Explorer page in headless Chrome over the DevTools protocol (no deps,
// Node >= 22). Opens a scene, waits for the first generated chunk (a cold GPU can take minutes), holds
// W, then E, and fails on any page exception or console error. This drives the real GPU: it costs
// money against the live gateway.
//   node apps/lingbot/site/e2e.mjs [page url] [screenshot dir]
//   node apps/lingbot/site/e2e.mjs "http://127.0.0.1:8080/?gateway=http://127.0.0.1:3011" .e2e-site
import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [url = "https://eaglstun.github.io/ml-fastframes/", out = ".e2e-site"] = process.argv.slice(2);
const SCENE = process.env.SCENE || "00-neon-street";
const HOLD_S = Number(process.env.HOLD_S || 8);
mkdirSync(out, { recursive: true });
const PORT = 9334;
const chrome = spawn(process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", [
  "--headless=new", `--remote-debugging-port=${PORT}`, `--user-data-dir=${mkdtempSync(join(tmpdir(), "ff-site-"))}`,
  "--no-first-run", "--no-default-browser-check", "--window-size=1440,1000", "--use-angle=metal", "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const t0 = Date.now();
const log = (...a) => console.log(`[${((Date.now() - t0) / 1000).toFixed(1).padStart(6)}s]`, ...a);

let ws, nextId = 0;
const pending = new Map(), problems = [];
function cdp(method, params = {}) {
  const id = ++nextId;
  ws.send(JSON.stringify({ id, method, params }));
  return new Promise((resolve, reject) => pending.set(id, { resolve, reject }));
}
async function evaluate(expression) {
  const r = await cdp("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(`eval failed: ${expression}: ${r.exceptionDetails.text}`);
  return r.result.value;
}
const read = `({overlay: document.getElementById("overlay").classList.contains("gone") ? null :
  document.getElementById("overlayTitle").textContent + " | " + document.getElementById("overlaySub").textContent,
  seconds: document.getElementById("statSeconds").textContent, model: document.getElementById("statModel").textContent,
  total: document.getElementById("statTotal").textContent, budget: document.getElementById("statBudget").textContent,
  pill: document.getElementById("gpuLabel").textContent, action: document.getElementById("hudAction").textContent})`;
async function until(what, test, timeoutMs) {
  const deadline = Date.now() + timeoutMs;
  let last = "";
  while (Date.now() < deadline) {
    const s = await evaluate(read);
    const line = JSON.stringify(s);
    if (line !== last && s.overlay) log(`  ${s.overlay}`);
    last = line;
    if (test(s)) { log(`ok: ${what}`, line); return s; }
    if (problems.length) throw new Error(problems.join("\n"));
    await sleep(500);
  }
  throw new Error(`timed out waiting for: ${what}`);
}
async function shot(name) {
  const { data } = await cdp("Page.captureScreenshot", { format: "png" });
  writeFileSync(join(out, name), Buffer.from(data, "base64"));
  log(`screenshot ${join(out, name)}`);
}
async function key(code, type) {
  const keys = { KeyW: "w", KeyE: "e" };
  await cdp("Input.dispatchKeyEvent", { type, code, key: keys[code], windowsVirtualKeyCode: code.charCodeAt(3) });
}

try {
  let target;
  for (let i = 0; i < 50 && !target; i++) {
    try { target = (await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json()).find((t) => t.type === "page"); }
    catch { await sleep(200); }
  }
  ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((r) => (ws.onopen = r));
  ws.onmessage = ({ data }) => {
    const m = JSON.parse(data);
    if (m.id && pending.has(m.id)) {
      const { resolve, reject } = pending.get(m.id);
      pending.delete(m.id);
      m.error ? reject(new Error(m.error.message)) : resolve(m.result);
    } else if (m.method === "Runtime.exceptionThrown") problems.push(`exception: ${m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text}`);
    else if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") problems.push(`console.error: ${m.params.args.map((a) => a.value ?? a.description).join(" ")}`);
  };
  await cdp("Runtime.enable");
  await cdp("Page.enable");
  await cdp("Page.navigate", { url });
  await sleep(2500);
  await shot("1-scenes.png");
  log("gpu pill:", (await evaluate(read)).pill);
  await evaluate(`[...document.querySelectorAll(".scene")].find((c) => c.textContent && document.querySelector(".scene img").src)`);
  const clicked = await evaluate(`(() => { const s = [...document.querySelectorAll(".scene")]; const i = ${JSON.stringify(SCENE)};
    const ids = s.map((c) => c.querySelector("img").src.match(/scenes\\/(.+)-thumb/)[1]); const k = ids.indexOf(i);
    if (k < 0) return null; s[k].click(); return ids[k]; })()`);
  if (!clicked) throw new Error(`scene ${SCENE} not on the page`);
  log(`opened ${clicked}`);
  await until("first chunk played", (s) => s.overlay === null && Number(s.seconds) >= 1, 12 * 60 * 1000);
  await shot("2-first-chunk.png");

  log(`holding W for ${HOLD_S} s`);
  await key("KeyW", "keyDown");
  await sleep(HOLD_S * 1000);
  await key("KeyW", "keyUp");
  const moved = await until("forward chunks", (s) => Number(s.seconds) >= 3, 120000);
  await sleep(1500);
  await shot("3-forward.png");

  log("holding E (turn right) for 4 s");
  await key("KeyE", "keyDown");
  await sleep(4000);
  await key("KeyE", "keyUp");
  await until("turn chunks", (s) => Number(s.seconds) > Number(moved.seconds), 120000);
  await sleep(2000);
  await evaluate(`document.querySelector('.seg button[data-view="eye"]').click()`);
  await sleep(500);
  await shot("4-turn-eye-view.png");
  const final = await evaluate(read);
  log("final", JSON.stringify(final));
  if (problems.length) throw new Error(problems.join("\n"));
  log("PASS");
  await evaluate(`document.getElementById("backBtn").click()`); // closes the session so the GPU can sleep
  await sleep(1000);
} catch (error) {
  console.error("FAIL:", error.message);
  try { await shot("fail.png"); } catch {}
  process.exitCode = 1;
} finally {
  chrome.kill();
}
