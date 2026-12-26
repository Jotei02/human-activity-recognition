// node tests/web_run.mjs web input.bin: the page's own code over one recording. Input: n x 7 doubles (time, 6 values).
import { readFileSync } from "node:fs";
const [web, input] = process.argv.slice(2);
const har = await import(new URL(`../${web}/har.js`, import.meta.url));
const load = f => { const b = readFileSync(f); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
const model = har.makeModel(JSON.parse(readFileSync(`${web}/model.json`)), load(`${web}/model.bin`));
const d = new Float64Array(load(input)), cut = new har.Windows(), rows = [], took = [], changes = new har.Changes(), events = [];
for (let i = 0; i < d.length; i += 7) for (const w of cut.add(d[i], Array.from(d.subarray(i + 1, i + 7)))) {
  const t0 = performance.now();
  rows.push({ end: w.end, probs: model.predict(w.data) });
  took.push(performance.now() - t0);
  Object.assign(rows[rows.length - 1], { now: har.current(rows.slice(-3), model.meta) });
  const e = changes.add(rows[rows.length - 1].now);
  if (e) events.push({ at: w.end, ...e });
}
took.sort((a, b) => a - b);
console.log(JSON.stringify({ ms: took[took.length >> 1], rows, events }));
