// Design D without a server: the five extra models in ONNX Runtime Web (WebAssembly, one thread), as a browser would run them.
// node scripts/models_in_browser.mjs ORT_DIST windows.bin out.json, called by scripts/models_in_browser.py
import { readFileSync, writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";
import { N, calibrate, describeAll, makeModel, signals } from "../web/har.js";
const [dist, input, output] = process.argv.slice(2);
const ort = await import(pathToFileURL(`${dist}/ort.wasm.min.mjs`));
ort.env.wasm.numThreads = 1;                                        // more needs special page headers
ort.env.wasm.wasmPaths = pathToFileURL(`${dist}/`).href;
ort.env.wasm.wasmBinary = readFileSync(`${dist}/ort-wasm-simd-threaded.wasm`);
const load = f => { const b = readFileSync(f); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
const phone = makeModel(JSON.parse(readFileSync("web/model.json")), load("web/model.bin"));

const axes = w => Array.from({ length: 6 }, (_, c) => Float32Array.from({ length: N }, (_, n) => w[n * 6 + c]));
const upright = w => { const s = signals(w); return Float32Array.from({ length: N * 4 }, (_, i) => s[2 + (i % 4)][i >> 2]); };
const rich = w => describeAll([...axes(w), ...signals(w)]);
const INPUT = { cnn: w => w, cnn_rot: w => w, cnn_gru: w => w, cnn_upright: upright, xgb_rich: rich };
const t0 = performance.now(), sessions = {};
for (const n in INPUT) sessions[n] = [await ort.InferenceSession.create(readFileSync(`model/server/${n}.onnx`), { executionProviders: ["wasm"] }),
  JSON.parse(readFileSync(`model/server/${n}.json`)).temperature];
const start_ms = performance.now() - t0;

async function five(w) {
  const all = [], took = {};
  for (const n in INPUT) {
    const t = performance.now(), v = INPUT[n](w), [s, T] = sessions[n];
    const shape = n === "xgb_rich" ? [1, v.length] : [1, N, v.length / N];
    const out = await s.run({ x: new ort.Tensor("float32", v, shape) }, [n === "xgb_rich" ? "probabilities" : "p"]);
    const p = Array.from(Object.values(out)[0].data);
    all.push(n === "xgb_rich" ? calibrate(p, T) : p);
    took[n] = performance.now() - t;
  }
  return [all[0].map((_, c) => all.reduce((s, p) => s + p[c], 0) / 5), took];
}

const x = new Float32Array(load(input)), size = N * 6, own = [], other = [], times = { phone_model: [], all_five: [] };
for (let i = 0; i < x.length; i += size) {
  const w = x.slice(i, i + size), a = performance.now();
  own.push(phone.predict(w));
  const b = performance.now(), [p, took] = await five(w), c = performance.now();
  other.push(p);
  times.phone_model.push(b - a); times.all_five.push(c - b);
  for (const n in took) (times[n] ??= []).push(took[n]);
}
const summary = {};
for (const n in times) {
  const first = times[n][0], v = times[n].sort((a, b) => a - b);
  summary[n] = { first, p50: v[v.length >> 1], p99: v[Math.floor(v.length * .99)] };
}
writeFileSync(output, JSON.stringify({ start_ms, ms: summary, own, other }));
