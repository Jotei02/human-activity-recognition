"""
Does the running service give the answers the training code expects?

    python -m replay.live_check --seconds 300

Real HHAR recordings are sent through the app's own HTTP endpoint, one second per request. Its answers are
compared with the model applied to the training windows (training/windows.py) that end at the same moments.
The model was trained on these recordings, so this checks the plumbing and says nothing about accuracy.
"""
import argparse
import json
import time

import numpy as np
from fastapi.testclient import TestClient

from replay.hhar import PHONES, load


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--seconds", type=int, default=300)
    a.add_argument("--windows", default="data/processed/hhar_windows.npz")
    a.add_argument("--out", default="docs/results/live_check.json")
    a = a.parse_args()
    from inference.api import main as service
    d = np.load(a.windows)
    X, dev, user, end = d["X"], d["device"], d["user"], d["end"]
    rows = []
    with TestClient(service.app) as client:
        for n, (device, who) in enumerate(zip(PHONES, "abcdef")):
            rec = load(device, who) or load(device, "a")
            t, _, x, _ = rec
            here = np.flatnonzero((dev == device) & (user == (who if load(device, who) else "a")))
            start = end[here[len(here) // 2]] - a.seconds / 2
            order = np.argsort(t, kind="stable")
            t, x = t[order], x[order]
            for s in range(a.seconds):
                m = np.flatnonzero((t >= start + s) & (t < start + s + 1))
                for part in np.array_split(m, max(1, -(-len(m) // 400))):
                    if len(part):
                        r = client.post("/ingest_batch", json={"user_id": n, "ts": t[part].tolist(), "samples": x[part].tolist()})
                        assert r.status_code == 200, r.text
            for _ in range(200):
                if service.sensor_queue.empty():
                    break
                time.sleep(0.05)
            time.sleep(0.2)
            got = {round(r["window_end"], 3): r for r in client.get(f"/devices/{n}/history?limit=600").json()["predictions"]}
            want = [i for i in here if start + 3 <= end[i] < start + a.seconds]
            p = service.model.probabilities(X[want].astype(np.float32))
            for i, q in zip(want, p):
                r = got.get(round(float(end[i]), 3))
                rows.append((device, r is not None, r and r["label"] == service.model.labels[q.argmax()],
                             r and abs(r["confidence"] - q.max())))
    found = [r for r in rows if r[1]]
    out = {"windows_expected": len(rows), "windows_answered": len(found), "same_label": sum(bool(r[2]) for r in found),
           "largest_confidence_difference": float(max(r[3] for r in found)),
           "p99_confidence_difference": float(np.percentile([r[3] for r in found], 99)), "model": service.MODEL_VERSION}
    open(a.out, "w").write(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
