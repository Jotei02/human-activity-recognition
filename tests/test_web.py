"""The phone page must give the service's answers: same windows, same probabilities, same activity shown."""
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
from utils.event_window import EventTimeWindow      # noqa: E402
from utils.predictor import ActivityModel           # noqa: E402
from utils.store import current                     # noqa: E402

NODE = os.getenv("NODE") or shutil.which("node")
pytestmark = pytest.mark.skipif(not NODE, reason="needs Node.js")


def both(t, x, tmp_path):
    """The recording through the page's code and through the service's, one sample at a time."""
    x = np.asarray(x, np.float32)
    f = tmp_path / "in.bin"
    f.write_bytes(np.column_stack([t, x]).astype("<f8").tobytes())
    r = subprocess.run([NODE, "tests/web_run.mjs", "web", str(f)], cwd=ROOT, capture_output=True, text=True, timeout=100)
    assert r.returncode == 0, r.stderr
    page = json.loads(r.stdout)
    w = EventTimeWindow()
    want = [o for a, b in zip(t, x) for o in w.add([a], b[None])]
    model = ActivityModel(ROOT / "model/hhar")
    return page, want, model.probabilities(np.stack([o.data for o in want])), model


def check(t, x, tmp_path):
    page, want, p, model = both(t, x, tmp_path)
    assert [r["end"] for r in page["rows"]] == [o.end for o in want]
    q = np.array([r["probs"] for r in page["rows"]])
    # A feature within rounding of a tree's threshold may take the other branch, so allow a rare small difference.
    gap = np.abs(p - q).max(1)
    assert np.mean(gap < 1e-4) >= 0.99, np.sort(gap)[-10:]
    assert np.mean(p.argmax(1) == q.argmax(1)) >= 0.999
    rows = [(0, o.end, v, 0) for o, v in zip(want, p)]
    same = [current(rows[max(0, i - 2):i + 1], model.labels, uncertain_below=model.uncertain_below)["activity"]
            == r["now"]["activity"] for i, r in enumerate(page["rows"])]
    assert np.mean(same) >= 0.999
    return {"windows": len(want), "same_label": int((p.argmax(1) == q.argmax(1)).sum()), "same_activity_shown": int(np.sum(same)),
            "differ_by_over_1e-4": int((gap >= 1e-4).sum()), "largest_difference": float(gap.max()), "ms_per_window": page["ms"]}


def sample():
    m = json.loads((ROOT / "web/sample.json").read_text())
    x = np.fromfile(ROOT / "web/sample.bin", "<i2").reshape(-1, 6) / m["scale"]
    return np.arange(len(x)) / m["rate"], x, m


def test_sample_recording(tmp_path):
    t, x, _ = sample()
    assert check(t, x, tmp_path)["windows"] == 58


def test_uneven_timing_holes_and_repeats(tmp_path):
    rng = np.random.default_rng(1)
    _, x, _ = sample()
    x = np.tile(x, (4, 1)) + rng.normal(0, .02, (4 * len(x), 6))
    t = 5000.3 + np.cumsum(rng.choice([.004, .0167, .02, .035], len(x)))
    for at, hole in ((2000, .19), (4000, .21), (6000, 3.0), (9000, 40.0)):      # the last: the page was in the background
        t[at:] += hole
    t[3000] = t[2999]                                                            # the same event twice
    assert check(t, x, tmp_path)["windows"] > 200


def test_model_file_is_the_served_model():
    import hashlib
    meta = json.loads((ROOT / "web/model.json").read_text())
    assert meta["version"] == hashlib.sha256((ROOT / "model/hhar/model.onnx").read_bytes()).hexdigest()[:12]


def test_android_and_iphone_events_become_the_same_sample():
    """At rest, face up: Android reports +9.8 m/s2 on z, an iPhone -9.8. Rotation is in degrees on both."""
    js = """import { fromEvent } from "./web/har.js";
      const e = z => ({ accelerationIncludingGravity: { x: 0, y: 0, z }, rotationRate: { alpha: 180, beta: 0, gamma: 0 } });
      console.log(JSON.stringify([fromEvent(e(9.80665), false), fromEvent(e(-9.80665), true),
        fromEvent({ accelerationIncludingGravity: { x: null }, rotationRate: null }, false)]));"""
    r = subprocess.run([NODE, "--input-type=module", "-e", js], cwd=ROOT, capture_output=True, text=True, timeout=30)
    android, iphone, none = json.loads(r.stdout)
    assert np.allclose(android, [0, 0, 1, np.pi, 0, 0]) and np.allclose(iphone, android) and none is None


def test_changes_are_sent_once_and_only_when_sure():
    js = """import { Changes } from "./web/har.js";
      const c = new Changes(), n = (activity, uncertain) => c.add({ activity, uncertain, confidence: 0.9 })?.activity ?? null;
      console.log(JSON.stringify([n("walk", true), n("walk", false), n("walk", false), n("sit", true), n("walk", false), n("sit", false),
        c.stop().activity, c.stop()]));"""
    r = subprocess.run([NODE, "--input-type=module", "-e", js], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert json.loads(r.stdout) == [None, "walk", None, None, None, "sit", "stopped", None]
