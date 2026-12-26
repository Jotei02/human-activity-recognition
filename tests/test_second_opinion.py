"""Design D: the gateway's second opinion, and what the page does with it."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from fastapi.testclient import TestClient           # noqa: E402

from pipeline import gateway                        # noqa: E402
from pipeline.messages import SCALE, unpack         # noqa: E402

NODE = os.getenv("NODE") or shutil.which("node")
needs_node = pytest.mark.skipif(not NODE, reason="needs Node.js")
client = TestClient(gateway.app)                    # not entered, so no broker or database is needed


def windows(n):
    return np.random.default_rng(0).normal([0, 0, 1, 0, 0, 0], .3, (n, 128, 6)).astype(np.float32)


def packed(x):
    return np.round(x * SCALE).astype("<i2").tobytes()


def node(js):
    r = subprocess.run([NODE, "--input-type=module", "-e", js], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_gateway_gives_the_models_answer():
    x = windows(3)
    r = client.post("/second_opinion", content=packed(x))
    assert r.status_code == 200
    want = np.mean(list(gateway.others.each(unpack(packed(x))).values()), axis=0)
    assert np.allclose(r.json()["probs"], want, atol=1e-4) and np.allclose(want.sum(1), 1, atol=1e-4)


@pytest.mark.parametrize("body", [b"", b"123", packed(windows(1))[:-2], packed(windows(4)), b"0" * 1_000_000])
def test_bad_input_is_refused(body):
    assert client.post("/second_opinion", content=body).status_code == 422


def test_a_full_queue_is_refused(monkeypatch):
    monkeypatch.setattr(gateway, "asking", gateway.MAX_ASKING)
    assert client.post("/second_opinion", content=packed(windows(1))).status_code == 503


@needs_node
def test_page_and_gateway_agree_on_the_format():
    x = windows(2)
    x[0, 0] = [99, -99, 0, 99, -99, 0]              # beyond the range: clipped, not wrapped around
    got = node(f"""import {{ pack }} from "./web/har.js";
      const x = {json.dumps(x.reshape(2, -1).tolist())}.map(w => Float32Array.from(w));
      console.log(JSON.stringify([...new Uint8Array(pack(x))]));""")
    y = unpack(bytes(got))
    assert np.allclose(y[0, 0], [16, -16, 0, 36.4, -36.4, 0], atol=.02)
    assert np.allclose(y.reshape(-1, 6)[1:], x.reshape(-1, 6)[1:], atol=1e-3)


SETUP = """import { SecondOpinion } from "./web/har.js";
  const meta = { labels: ["walk", "sit"], uncertain_below: 0.7 }, sent = [], out = [];
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const row = end => ({ end, probs: [0.6, 0.4], data: end });
  const unsure = { activity: "walk", confidence: 0.6, uncertain: true }, sure = { activity: "walk", confidence: 0.9, uncertain: false };
  const done = name => (a, improved) => out.push([name, a.activity, improved]);
  const sits = w => w.map(() => [0.1, 0.9]);
"""


@needs_node
def test_each_window_is_sent_once_and_only_when_unsure():
    sent, out = node(SETUP + """
      const o = new SecondOpinion(meta, async w => { sent.push(w); return sits(w); });
      o.add([row(1), row(2)], sure, done("a")); await sleep(5);
      o.add([row(1), row(2), row(3)], unsure, done("b")); await sleep(5);
      o.add([row(1), row(2), row(3), row(4)], unsure, done("c")); await sleep(5);
      console.log(JSON.stringify([sent, out]));""")
    assert sent == [[1, 2, 3], [4]]
    assert out == [["a", "walk", False], ["b", "sit", True], ["c", "sit", True]]


@needs_node
def test_without_a_usable_reply_the_phones_answer_stands():
    out = node(SETUP + """
      for (const [name, send] of [["refused", async () => { throw 1; }], ["throws", () => { throw 1; }], ["nonsense", async () => [[NaN, 1]]],
                                  ["short", async () => []], ["silent", () => new Promise(() => {})]]) {
        new SecondOpinion(meta, send, 50).add([row(1)], unsure, done(name)); await sleep(80); }
      console.log(JSON.stringify(out));""")
    assert out == [[n, "walk", False] for n in ("refused", "throws", "nonsense", "short", "silent")]


@needs_node
def test_a_late_reply_never_replaces_a_newer_answer():
    """The next answer settles the one before it first, so activity changes stay in order. The late reply is still used later."""
    sent, out = node(SETUP + """
      const o = new SecondOpinion(meta, async w => { sent.push(w); await sleep(w[0] === 1 ? 60 : 1); return sits(w); });
      o.add([row(1)], unsure, done("a")); await sleep(5);
      o.add([row(1), row(2)], sure, done("b")); await sleep(80);
      o.add([row(1), row(2), row(3)], unsure, done("c")); await sleep(20);
      o.add([row(3), row(4)], unsure, done("d")); o.close(); await sleep(20);
      console.log(JSON.stringify([sent, out]));""")
    assert sent == [[1], [2, 3], [4]]
    assert out == [["a", "walk", False], ["b", "walk", False], ["c", "sit", True], ["d", "walk", False]]


def test_the_page_asks_only_when_opened_with_ask():
    js = (ROOT / "web/app.js").read_text()
    assert 'has("ask")' in js and "ASK ? new SecondOpinion(model.meta, ask) : null" in js and js.count("second_opinion") == 1
