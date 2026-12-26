// The service's preprocessing, for the browser: sensor samples in, activity out. Must match utils/event_window.py,
// utils/rich_features.py and utils/predictor.py; tests/test_web.py checks that it does.

export const N = 128, WINDOW = 2.56, RATE = 50, STRIDE = 1, MAX_GAP = 0.2, EDGE = 0.04;
const G = 9.80665, RAD = Math.PI / 180;

// A DeviceMotionEvent -> [ax, ay, az, gx, gy, gz] in g and rad/s, or null if the phone lacks a sensor.
// alpha, beta, gamma are the x, y, z axes. iPhones report acceleration with the opposite sign to Android.
export function fromEvent(e, iPhone) {
  const a = e.accelerationIncludingGravity, r = e.rotationRate;
  if (!a || !r || a.x === null || r.alpha === null) return null;
  const s = (iPhone ? -1 : 1) / G;
  return [a.x * s, a.y * s, a.z * s, r.alpha * RAD, r.beta * RAD, r.gamma * RAD];
}

// Cuts 2.56 s windows ending on whole seconds. Unlike the server's version it expects samples in order: they come
// straight from the sensor, so nothing can be late. After a pause of the page, windows with a hole are skipped.
export class Windows {
  constructor() { this.t = []; this.x = []; this.next = null; }

  // Returns the windows this sample completes: [{end, data}], data = Float32Array(N * 6).
  add(t, x) {
    const last = this.t[this.t.length - 1];
    if (t <= last) return [];                                       // a repeated event
    this.t.push(t); this.x.push(x);
    if (this.next === null) this.next = Math.ceil(this.t[0] + WINDOW);
    const out = [];
    while (t >= this.next - EDGE) {
      const data = this.cut(this.next);
      if (data) out.push({ end: this.next, data });
      else if (t < this.next) break;                                // may still be completed by the next sample
      this.next += STRIDE;
      if (t - this.next > WINDOW + 1) this.next = Math.ceil(t);     // back after a long pause
    }
    const keep = this.t.findIndex(v => v > this.next - WINDOW - 1);
    if (keep > 200) { this.t.splice(0, keep); this.x.splice(0, keep); }
    return out;
  }

  cut(end) {
    const { t, x } = this, start = end - WINDOW;
    let i = -1, j = t.length;
    for (let k = 0; k < t.length; k++) { if (t[k] <= start) i = k; if (t[k] >= end) { j = k; break; } }
    if (i < 0) return null;
    if (end - t[j - 1] <= EDGE) j--;
    else if (j >= t.length) return null;
    for (let k = i; k < j; k++) if (t[k + 1] - t[k] > MAX_GAP) return null;
    const out = new Float32Array(N * 6);
    for (let n = 0, k = i; n < N; n++) {
      const at = start + (WINDOW * n) / (N - 1);
      while (k < j && t[k + 1] <= at) k++;
      const f = k >= j ? 0 : (at - t[k]) / (t[k + 1] - t[k]);
      for (let c = 0; c < 6; c++) out[n * 6 + c] = k >= j ? x[j][c] : x[k][c] + f * (x[k + 1][c] - x[k][c]);
    }
    return out;
  }
}

const BANDS = [[0.3, 1], [1, 2], [2, 3], [3, 5], [5, 10], [10, 25.1]];
const HANN = Float64Array.from({ length: N }, (_, n) => 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / (N - 1)));
const FREQ = Float64Array.from({ length: N / 2 }, (_, k) => ((k + 1) * RATE) / N);
const COS = Float64Array.from({ length: N }, (_, n) => Math.cos((2 * Math.PI * n) / N));
const SIN = Float64Array.from({ length: N }, (_, n) => Math.sin((2 * Math.PI * n) / N));

const mean = v => { let s = 0; for (const e of v) s += e; return s / v.length; };
const spread = (v, m) => { let s = 0; for (const e of v) s += (e - m) ** 2; return Math.sqrt(s / v.length); };
const negative = v => v < 0 || Object.is(v, -0);

function percentile(sorted, p) {
  const at = ((sorted.length - 1) * p) / 100, i = Math.floor(at);
  return i + 1 < sorted.length ? sorted[i] + (at - i) * (sorted[i + 1] - sorted[i]) : sorted[i];
}

// Six signals that do not depend on the phone's angle: size of each sensor's vector, and its movement along and
// across gravity (the window's mean acceleration).
export function signals(w) {
  const s = Array.from({ length: 6 }, () => new Float32Array(N)), down = [0, 0, 0];
  for (let n = 0; n < N; n++) for (let c = 0; c < 3; c++) down[c] += w[n * 6 + c] / N;
  const len = Math.max(Math.hypot(...down), 1e-6);
  for (let c = 0; c < 3; c++) down[c] /= len;
  for (let n = 0; n < N; n++) for (let k = 0; k < 2; k++) {
    const a = w[n * 6 + 3 * k], b = w[n * 6 + 3 * k + 1], d = w[n * 6 + 3 * k + 2];
    const along = a * down[0] + b * down[1] + d * down[2];
    s[k][n] = Math.hypot(a, b, d);
    s[2 + 2 * k][n] = along;
    s[3 + 2 * k][n] = Math.hypot(a - along * down[0], b - along * down[1], d - along * down[2]);
  }
  return s;
}

function describe(s) {
  const m = mean(s), sd = spread(s, m), c = Float64Array.from(s, v => v - m), z = c.map(v => v / (sd + 1e-6));
  const q = [5, 25, 50, 75, 95].map(p => percentile(Float64Array.from(s).sort(), p));
  const d = new Float64Array(N - 1);
  let crossings = 0;
  for (let n = 0; n < N - 1; n++) { d[n] = (s[n + 1] - s[n]) * RATE; crossings += negative(c[n]) !== negative(c[n + 1]); }
  const power = new Float64Array(N / 2);
  for (let k = 1; k <= N / 2; k++) {
    let re = 0, im = 0;
    for (let n = 0; n < N; n++) { const v = c[n] * HANN[n], a = (k * n) % N; re += v * COS[a]; im += v * SIN[a]; }
    power[k - 1] = re * re + im * im;
  }
  let total = 1e-9, top = 0, entropy = 0, centre = 0;
  for (const p of power) total += p;
  const share = power.map(p => p / total), bands = BANDS.map(() => 0);
  share.forEach((p, k) => {
    if (p > share[top]) top = k;
    entropy -= p * Math.log(p + 1e-12);
    centre += p * FREQ[k];
    bands[BANDS.findIndex(([a, b]) => FREQ[k] >= a && FREQ[k] < b)] += p;
  });
  return { z, f: [m, sd, ...q, q[3] - q[1], mean(z.map(v => v ** 3)), mean(z.map(v => v ** 4)), spread(d, mean(d)),
    mean(d.map(Math.abs)), crossings / (N - 1), Math.log(total), FREQ[top], share[top], entropy, centre, ...bands] };
}

// Float32Array(128 * 6) -> Float32Array(159)
export const features = w => describeAll(signals(w));

export function describeAll(list) {
  const parts = list.map(describe), out = [];
  for (let i = 0; i < parts[0].f.length; i++) for (const p of parts) out.push(p.f[i]);
  for (let i = 0; i < parts.length; i++) for (let j = i + 1; j < parts.length; j++) {
    let r = 0;
    for (let n = 0; n < N; n++) r += parts[i].z[n] * parts[j].z[n];
    out.push(r / N);
  }
  return Float32Array.from(out);
}

export function calibrate(p, temperature) {
  const z = Array.from(p, v => Math.log(v + 1e-9) / temperature), top = Math.max(...z);
  const e = z.map(v => Math.exp(v - top)), sum = e.reduce((a, b) => a + b);
  return e.map(v => v / sum);
}

const lastThree = rows => rows.filter(r => r.end > rows[rows.length - 1].end - 3 + 1e-6);

// The average of the last three seconds, as the service answers. rows: [{end, probs}], oldest first.
export function current(rows, meta) {
  const last = lastThree(rows);
  const p = meta.labels.map((_, i) => mean(last.map(r => r.probs[i]))), top = p.indexOf(Math.max(...p));
  return { activity: meta.labels[top], confidence: p[top], uncertain: p[top] < meta.uncertain_below, probs: p };
}

// Turns the stream of answers into the few that are worth sending: a new activity, once the model is sure of it.
export class Changes {
  constructor() { this.last = null; }
  add(now) {
    if (now.uncertain || now.activity === this.last) return null;
    this.last = now.activity;
    return { activity: now.activity, confidence: Math.round(now.confidence * 1e4) / 1e4 };
  }
  stop() {
    if (this.last === null) return null;
    this.last = null;
    return { activity: "stopped", confidence: 1 };
  }
}

// Windows as 16-bit numbers, for the gateway's /second_opinion. Must match unpack() in pipeline/messages.py.
export const SCALE = [2048, 900];                                   // up to 16 g and 36 rad/s
export function pack(windows) {
  const out = new DataView(new ArrayBuffer(windows.length * N * 12));
  windows.forEach((w, k) => w.forEach((v, i) => {
    const whole = Math.round(v * SCALE[i % 6 < 3 ? 0 : 1]);
    out.setInt16(2 * (k * N * 6 + i), Math.max(-32768, Math.min(32767, whole)), true);
  }));
  return out.buffer;
}

// Design D: when the phone's answer is unsure, ask five other models about the same windows and average all six.
// send(windows) -> Promise of one list of probabilities per window. Every answer is settled exactly once and in order:
// with the second opinion, or with the phone's own answer if that fails, takes too long, or the next answer comes first.
export class SecondOpinion {
  constructor(meta, send, wait = 1000) { Object.assign(this, { meta, send, wait, asked: new Map(), settle: null }); }

  // rows: [{end, probs, data}], oldest first; now = current(rows). Calls done(answer, improved).
  add(rows, now, done) {
    this.close();
    for (const end of this.asked.keys()) if (end < rows[0].end) this.asked.delete(end);
    if (!now.uncertain) return done(now, false);
    const last = lastThree(rows), fresh = last.filter(r => !this.asked.has(r.end));      // no window is sent twice
    if (fresh.length) {
      const reply = (async () => this.send(fresh.map(r => r.data)))().catch(() => null);
      fresh.forEach((r, i) => this.asked.set(r.end, reply.then(p => this.valid(p, fresh.length) ? p[i] : null)));
    }
    let timer;
    const settle = (answer, improved) => {
      if (this.settle !== settle) return;                           // already settled: too late to change it
      clearTimeout(timer);
      this.settle = null;
      done(answer, improved);
    };
    this.settle = settle;
    this.own = now;
    timer = setTimeout(() => settle(now, false), this.wait);
    Promise.all(last.map(r => this.asked.get(r.end))).then(others => {
      if (others.includes(null)) return settle(now, false);
      settle(current(last.map((r, i) => ({ end: r.end, probs: r.probs.map((p, c) => (p + 5 * others[i][c]) / 6) })), this.meta), true);
    });
  }
  close() { this.settle?.(this.own, false); }
  valid(p, n) {
    return Array.isArray(p) && p.length === n && p.every(q => q?.length === this.meta.labels.length && q.every(Number.isFinite));
  }
}

// The trees of model.onnx, written by scripts/export_web.py. A tree's "yes" branch is always the next node.
export function makeModel(meta, buffer) {
  const { nodes, trees, base, labels } = meta;
  const roots = new Uint32Array(buffer, 0, trees), value = new Float32Array(buffer, 4 * trees, nodes);
  const no = new Uint16Array(buffer, 4 * (trees + nodes), nodes), feature = new Uint8Array(buffer, 4 * trees + 6 * nodes, nodes);
  const LEAF = 255;
  return { meta, predict(w) {
    const f = features(w), sum = Float64Array.from(base);
    for (let t = 0; t < trees; t++) {
      let i = roots[t];
      while (feature[i] !== LEAF) i = f[feature[i]] < value[i] ? i + 1 : roots[t] + no[i];
      sum[t % labels.length] += value[i];
    }
    const top = Math.max(...sum), e = Array.from(sum, v => Math.exp(v - top)), all = e.reduce((a, b) => a + b);
    return calibrate(e.map(v => v / all), meta.temperature);
  } };
}

export async function loadModel(folder) {
  const [meta, data] = await Promise.all([`${folder}/model.json`, `${folder}/model.bin`].map(async (url, i) => {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url}: ${r.status}`);
    return i ? r.arrayBuffer() : r.json();
  }));
  return makeModel(meta, data);
}
