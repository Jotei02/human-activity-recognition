"""
Could the phone run design D's five extra models itself? Same answers as the gateway, download size and time per window.

    npm pack onnxruntime-web@1.31.1 && tar xzf onnxruntime-web-*.tgz
    python scripts/models_in_browser.py --ort package/dist --out docs/results/models_in_browser.json

Every UCI HAR stretch, cut into windows as the page does. The gateway's side sees them after rounding to 16-bit numbers, as it would.
"""
import argparse
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.ask_test import score, stretches          # noqa: E402
from pipeline.messages import SCALE, unpack             # noqa: E402
from utils.event_window import EventTimeWindow          # noqa: E402
from utils.predictor import ActivityModel               # noqa: E402
from utils.server_model import ServerModel              # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--uci", default="data/raw/UCI HAR Dataset")
    p.add_argument("--ort", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    runs, cut, where = stretches(a.uci), [], []
    for i, (_, _, x) in enumerate(runs):
        w, t = EventTimeWindow(), np.arange(len(x)) / 50
        for k in range(0, len(x) + 50, 50):             # live, a window is cut 40 ms before its end, so later samples must not be known yet
            for o in w.add(t[max(0, k - 1):k + 49], x[max(0, k - 1):k + 49]) if k - 1 < len(x) else []:
                cut.append(o.data)
                where.append((i, o.end))
    X = np.stack(cut).astype(np.float32)
    with tempfile.TemporaryDirectory() as d:
        Path(d, "x.bin").write_bytes(X.astype("<f4").tobytes())
        subprocess.run([os.getenv("NODE") or shutil.which("node"), "scripts/models_in_browser.mjs", a.ort, f"{d}/x.bin", f"{d}/out.json"], check=True)
        r = json.loads(Path(d, "out.json").read_text())
    model, server = ActivityModel(), ServerModel()
    own, browser = np.array(r["own"]), np.array(r["other"])
    y = np.round(X * SCALE).clip(-32768, 32767).astype("<i2")
    gate = np.concatenate([server.average(unpack(y[k:k + 512].tobytes())) for k in range(0, len(y), 512)])
    six = {"browser": (own + 5 * browser) / 6, "gateway": (own + 5 * gate) / 6}
    label = {k: v.argmax(1) for k, v in six.items()}

    def answers(second):
        """What the page would show with an instant second opinion."""
        out, stretch = [], np.array([i for i, _ in where])
        for k in range(len(where)):
            j = [m for m in range(max(0, k - 2), k + 1) if stretch[m] == stretch[k]]
            q, s = own[j].mean(0), second[j].mean(0)
            unsure = q.max() < model.uncertain_below
            f = s if unsure else q
            out.append({"stretch": where[k][0], "phone": model.labels[q.argmax()], "phone_unsure": bool(unsure), "improved": bool(unsure),
                        "final": model.labels[f.argmax()], "final_unsure": bool(f.max() < model.uncertain_below), "ms": 0.0})
        return out
    files = [Path(a.ort, "ort.wasm.min.mjs"), Path(a.ort, "ort-wasm-simd-threaded.mjs"), Path(a.ort, "ort-wasm-simd-threaded.wasm"),
             *[Path("model/server", f"{n}.onnx") for n in server.models]]
    gz = {f.name: len(gzip.compress(f.read_bytes(), 9)) for f in files}
    gap = np.abs(six["browser"] - six["gateway"]).max(1)
    out = {"windows": len(X), "same_label": int((label["browser"] == label["gateway"]).sum()),
           "same_label_share": round(float((label["browser"] == label["gateway"]).mean()), 5),
           "largest_difference": round(float(gap.max()), 5), "share_differing_by_over_0.01": round(float((gap > .01).mean()), 5),
           "download_bytes_gzip": {**gz, "total": sum(gz.values())},
           "laptop_ms_per_window": {k: {q: round(v, 2) for q, v in t.items()} for k, t in r["ms"].items()}, "start_ms": round(r["start_ms"]),
           "score_browser": {k: v for k, v in score(answers(six["browser"]), runs).items() if k != "ms_to_second_opinion"},
           "score_gateway_gain": score(answers(six["gateway"]), runs)["gain"]}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
