// node pipeline/ask_replay.mjs plan.json samples.bin out.json URL DELAY_MS: many phones at once, in real time, each running the
// page's own code (web/har.js). plan.json: for each phone, a list of [stretch, first sample, samples]. samples.bin: n x 6 floats.
import { readFileSync, writeFileSync } from "node:fs";
import { SecondOpinion, Windows, current, makeModel, pack } from "../web/har.js";
const [planFile, samplesFile, outFile, url, delay] = process.argv.slice(2);
const load = f => { const b = readFileSync(f); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
const model = makeModel(JSON.parse(readFileSync("web/model.json")), load("web/model.bin"));
const plan = JSON.parse(readFileSync(planFile)), x = new Float32Array(load(samplesFile));
const sleep = ms => new Promise(r => setTimeout(r, ms));
const answers = [], stats = { windows_sent: 0, requests: 0, failed: 0, bytes: 0, tick_late_ms: [] };

async function send(windows) {
  const body = pack(windows);
  stats.windows_sent += windows.length; stats.requests++; stats.bytes += body.byteLength;
  if (+delay) await sleep(+delay);                                 // the whole round trip's extra delay, put before the request
  try {
    const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body, signal: AbortSignal.timeout(3000) });
    if (!r.ok) throw new Error(r.status);
    return (await r.json()).probs;
  } catch (e) { stats.failed++; throw e; }
}

async function phone(stretches, offset) {
  let tick = 0;
  const next = async () => {
    const due = start + offset + 1000 * ++tick;
    await sleep(Math.max(0, due - performance.now()));
    stats.tick_late_ms.push(performance.now() - due);
  };
  for (const [stretch, first, n] of stretches) {
    const cut = new Windows(), opinion = new SecondOpinion(model.meta, send);
    let rows = [];
    for (let i = 0; i < n; i += 50) {
      await next();
      for (let k = i; k < Math.min(n, i + 50); k++) for (const w of cut.add(k / 50, Array.from(x.subarray(6 * (first + k), 6 * (first + k) + 6)))) {
        rows = [...rows, { end: w.end, probs: model.predict(w.data), data: w.data }].slice(-5);
        const now = current(rows, model.meta), asked = performance.now();
        const a = { stretch, end: w.end, at_s: (asked - start) / 1000, phone: now.activity, phone_unsure: now.uncertain };
        answers.push(a);
        opinion.add(rows, now, (final, improved) =>
          Object.assign(a, { final: final.activity, final_unsure: final.uncertain, improved, ms: performance.now() - asked }));
      }
    }
    await next();                                                   // time for the last reply
    opinion.close();
  }
}

const start = performance.now() + 500;
await Promise.all(plan.map((s, i) => phone(s, (1000 * i) / plan.length)));
const late = stats.tick_late_ms.sort((a, b) => a - b);
stats.tick_late_ms = { p50: late[late.length >> 1], p99: late[Math.floor(late.length * .99)] };
writeFileSync(outFile, JSON.stringify({ stats, answers }));
