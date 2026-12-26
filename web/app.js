// The page: sensors or a recording in, activity on screen. Sends nothing, unless it is opened from the pipeline's own
// gateway with ?send (it reports activity changes, never sensor data) or ?ask (it sends the few seconds of sensor data it
// is unsure about, and gets a second opinion). Both: http://.../phone/?send&ask
import { Changes, SecondOpinion, Windows, current, fromEvent, loadModel, pack } from "./har.js";

const $ = id => document.getElementById(id);
const NAMES = { walk: "Walking", stairsup: "Stairs up", stairsdown: "Stairs down", sit: "Sitting", stand: "Standing", bike: "Cycling" };
const iPhone = /iPhone|iPad|iPod/.test(navigator.userAgent) || (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1);
const SEND = new URLSearchParams(location.search).has("send"), ASK = new URLSearchParams(location.search).has("ask");
const SPEED = 3;                                     // the recording plays this much faster than real time
let model, run = null;

// ---------- sending (only with ?send) ----------

const outbox = {
  key: "har.outbox", bytes: 0, busy: false,
  read() { try { return JSON.parse(localStorage.getItem(this.key)) || []; } catch { return []; } },
  device() {
    let id = localStorage.getItem("har.device");
    if (!id) localStorage.setItem("har.device", id = String(crypto.getRandomValues(new Uint32Array(1))[0]));
    return Number(id);
  },
  add(change) {
    if (!SEND || !change) return;
    // Kept on the phone until the server confirms it, so a lost connection or a closed page loses nothing.
    localStorage.setItem(this.key, JSON.stringify([...this.read(), { at: Date.now() / 1000, ...change }].slice(-1000)));
    this.flush();
  },
  async flush() {
    const changes = this.read().slice(0, 100);
    if (!SEND || this.busy || !changes.length) return;
    this.busy = true;
    let ok = false;
    try {
      const body = JSON.stringify({ user_id: this.device(), model_version: model.meta.version, changes });
      this.bytes += body.length;
      ok = (await fetch("../activity_changes", { method: "POST", headers: { "Content-Type": "application/json" }, body, keepalive: true })).ok;
      if (ok) {
        const sent = new Set(changes.map(c => c.at));
        localStorage.setItem(this.key, JSON.stringify(this.read().filter(c => !sent.has(c.at))));
      }
    } catch { /* offline: tried again below */ }
    this.busy = false;
    const waiting = this.read().length;
    showSent(waiting);
    if (ok && waiting) this.flush();
  },
};

// ---------- asking (only with ?ask) ----------

let askedBytes = 0;
async function ask(windows) {
  const body = pack(windows);
  askedBytes += body.byteLength;
  showSent(outbox.read().length);
  const r = await fetch("../second_opinion", { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body, signal: AbortSignal.timeout(3000) });
  if (!r.ok) throw new Error(r.status);
  return (await r.json()).probs;
}

function showSent(waiting) {
  $("sent").textContent = `${outbox.bytes + askedBytes} bytes${waiting ? `, ${waiting} waiting` : ""}`;
}

// ---------- one run ----------

class Run {
  constructor(truth) {
    this.windows = new Windows(); this.changes = new Changes(); this.rows = []; this.shown = []; this.times = [];
    this.opinion = ASK ? new SecondOpinion(model.meta, ask) : null;
    this.truth = truth; this.count = 0; this.first = null; this.last = null;
  }
  sample(t, x) {
    this.count++; this.first ??= t; this.last = t; this.times.push(t);
    if (this.times.length > 200) this.times.shift();
    for (const w of this.windows.add(t, x)) {
      const t0 = performance.now(), probs = model.predict(w.data), ms = performance.now() - t0;
      this.rows.push({ end: w.end, probs, data: w.data });
      if (this.rows.length > 5) this.rows.shift();
      const now = current(this.rows, model.meta), entry = { end: w.end, ...now };
      this.shown.push(entry);
      this.shown = this.shown.filter(s => s.end > w.end - 60);
      show(this, now, ms);
      const final = (answer, improved) => {
        if (!this.truth) outbox.add(this.changes.add(answer));       // a recording is not the visitor's activity
        if (!improved) return;
        Object.assign(entry, answer);
        if (run === this) show(this, entry, ms);
      };
      if (this.opinion) this.opinion.add(this.rows, now, final); else final(now, false);
    }
  }
}

function show(r, now, ms) {
  $("activity").textContent = NAMES[now.activity];
  $("sure").textContent = `${now.uncertain ? "Not sure" : "Sure"} (${Math.round(now.confidence * 100)}%)`;
  const really = r.truth?.(now.end ?? r.shown.at(-1).end);
  $("truth").hidden = !really;
  if (really) $("truth").textContent = `Really: ${NAMES[really].toLowerCase()}`;
  const span = r.times.at(-1) - r.times[0];
  $("rate").textContent = Math.round((r.times.length - 1) / span);
  $("ms").textContent = `${ms < 1 ? ms.toFixed(1) : Math.round(ms)} ms`;
  draw(r);
}

function draw(r) {
  const labels = model.meta.labels, W = 480, left = 92, row = 24, H = labels.length * row + 22, end = r ? r.shown.at(-1).end : 60;
  const x = t => left + ((t - end + 60) / 60) * (W - left - 4), out = [];
  labels.forEach((l, i) => {
    out.push(`<text x="0" y="${i * row + 16}">${NAMES[l]}</text><line class="grid" x1="${left}" x2="${W - 4}" y1="${i * row + 12}" y2="${i * row + 12}"/>`);
  });
  for (const s of r ? r.shown : []) {
    const i = labels.indexOf(s.activity), at = Math.max(x(s.end - 1), left);
    out.push(`<rect class="${s.uncertain ? "no" : "yes"}" x="${at + 1}" y="${i * row + 6}" width="${Math.max(x(s.end) - at - 2, 1)}" height="12" rx="2"/>`);
    const really = r.truth?.(s.end);
    if (really) out.push(`<line class="true" x1="${at}" x2="${x(s.end)}" y1="${labels.indexOf(really) * row + 22}" y2="${labels.indexOf(really) * row + 22}"/>`);
  }
  out.push(`<text class="axis" x="${left}" y="${H - 4}">60 s ago</text><text class="axis" x="${W - 4}" y="${H - 4}" text-anchor="end">now</text>`);
  $("timeline").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Activity over the last 60 seconds">${out.join("")}</svg>`;
}

// ---------- where samples come from ----------

function begin(truth, message, stop) {
  $("start").hidden = $("play").hidden = true; $("stop").hidden = false;
  $("message").textContent = message;
  $("lineKey").hidden = !truth;
  $("activity").textContent = "…"; $("sure").textContent = "Collecting the first 3 seconds"; $("truth").hidden = true;
  run = new Run(truth); run.stop = stop;
  draw(null);
  return run;
}

function finish(message = "") {
  if (!run) return;
  run.stop();
  run.opinion?.close();
  outbox.add(run.changes.stop());
  run = null;
  $("start").hidden = $("play").hidden = false; $("stop").hidden = true;
  $("message").textContent = message;
}

async function useSensors() {
  if (!window.isSecureContext) return void ($("message").textContent = "Browsers only allow motion sensors on a secure (https) page.");
  if (iPhone && DeviceMotionEvent.requestPermission) {
    const answer = await DeviceMotionEvent.requestPermission().catch(() => "denied");
    if (answer !== "granted") return void ($("message").textContent = "Permission for the motion sensors was not given.");
  }
  let lock = null;
  const onMotion = e => {
    const x = fromEvent(e, iPhone);
    if (x && run === mine) mine.sample(e.timeStamp / 1000, x);
  };
  const mine = begin(null, "Listening. Keep the screen on.", () => { removeEventListener("devicemotion", onMotion); lock?.release(); });
  addEventListener("devicemotion", onMotion);
  setTimeout(() => {
    if (run === mine && !mine.count) {
      finish("No motion sensors here. Open this page on a phone, or play the recording.");
      $("activity").textContent = "–"; $("sure").textContent = "\u00a0";
    }
  }, 2000);
  lock = await navigator.wakeLock?.request("screen").catch(() => null);
  if (run !== mine) lock?.release();
}

async function playRecording() {
  $("play").disabled = true;
  const [info, data] = await Promise.all([fetch("sample.json").then(r => r.json()), fetch("sample.bin").then(r => r.arrayBuffer())])
    .catch(() => []).finally(() => { $("play").disabled = false; });
  if (!data) return void ($("message").textContent = "The recording could not be loaded.");
  const v = new Int16Array(data), n = v.length / 6, { rate, scale, seconds_each: each, labels } = info;
  const truth = end => labels[Math.min(labels.length - 1, Math.floor((end - 0.5) / each))];     // for the second before `end`
  let i = 0, timer;
  const t0 = performance.now(), mine = begin(truth, `A recording, ${SPEED} times faster than real time.`, () => clearInterval(timer));
  timer = setInterval(() => {
    const until = Math.min(n, ((performance.now() - t0) / 1000) * SPEED * rate);
    for (; i < until && run === mine; i++) mine.sample(i / rate, Array.from(v.subarray(6 * i, 6 * i + 6), a => a / scale));
    if (i >= n) finish("End of the recording.");
  }, 40);
}

// ---------- start ----------

$("start").onclick = useSensors;
$("play").onclick = playRecording;
$("stop").onclick = () => finish("Stopped.");
document.addEventListener("visibilitychange", () => {
  if (document.hidden && run && !run.truth) finish("Stopped, because the page was hidden.");
});
if (ASK) {
  $("privacy").textContent = "When it is unsure, the last few seconds of motion data are sent to this server for a second opinion. They are not stored."
    + (SEND ? " Changes of activity are sent and stored." : "");
} else if (SEND) $("privacy").textContent = "Only changes of activity are sent to this server, never sensor data.";
if (SEND) {
  addEventListener("online", () => outbox.flush());
  setInterval(() => outbox.flush(), 5000);
}
loadModel(".").then(m => {
  model = m;
  $("start").disabled = $("play").disabled = false;
  $("message").textContent = "";
  draw(null);
  outbox.flush();
}, () => { $("message").textContent = "The model could not be loaded. Try reloading the page."; });
