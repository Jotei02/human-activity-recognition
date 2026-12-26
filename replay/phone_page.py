"""
Does the phone page give the service's answers, and how much less data does it send?

    python -m replay.phone_page            # needs Node.js, and HHAR from scripts/profile_hhar.py

Real HHAR recordings go sample by sample through web/har.js (in Node.js) and through the service's Python code. The model was
trained on these recordings, so this checks that both agree and says nothing about accuracy.
"""
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, "tests")
import test_web as web                       # noqa: E402
from replay.hhar import PHONES, load         # noqa: E402


def one(job, samples=60000):
    device, user = job
    r = load(device, user) or load(device, "a")
    t, x = r[0], r[2]
    order = np.argsort(t, kind="stable")
    a = max(0, len(t) // 2 - samples // 2)
    t, x = t[order][a:a + samples], x[order][a:a + samples]
    with tempfile.TemporaryDirectory() as d:
        row = web.check(t, x, Path(d))
        events = web.both(t, x, Path(d))[0]["events"]
    # Sensor data as the service takes it: 50 readings a second, one request per second, values rounded to 4 decimals.
    m = min(len(t), 5000)
    raw = sum(len(json.dumps({"user_id": 1234567890, "ts": np.round(t[k:k + 50] + 1.7e9, 3).tolist(),
                              "samples": [[round(float(v), 4) for v in s] for s in x[k:k + 50]]}, separators=(",", ":")))
              for k in range(0, m, 50)) / m * 50 * 3600
    sent = sum(len(json.dumps({"user_id": 1234567890, "model_version": "8b9545a7ec71", "changes": [{**e, "at": 1.7e9 + e["at"]}]},
                              separators=(",", ":"))) for e in events)
    return {"phone": device, **row, "activity_changes_sent": len(events), "sent_bytes": sent, "raw_bytes_per_hour": round(raw)}


def main():
    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(one, zip(PHONES, "abcdef")))
    n = sum(r["windows"] for r in rows)                      # one window per second of recording
    out = {"windows": n, "same_label": sum(r["same_label"] for r in rows),
           "same_activity_shown": sum(r["same_activity_shown"] for r in rows),
           "differ_by_over_1e-4": sum(r["differ_by_over_1e-4"] for r in rows),
           "largest_difference": max(r["largest_difference"] for r in rows),
           "activity_changes_per_hour": round(sum(r["activity_changes_sent"] for r in rows) / n * 3600, 1),
           "bytes_per_hour_changes": round(sum(r["sent_bytes"] for r in rows) / n * 3600),
           "bytes_per_hour_sensor_data": round(float(np.mean([r["raw_bytes_per_hour"] for r in rows]))),
           "note": "request bodies only, without HTTP headers", "phones": rows}
    Path("docs/results/phone_page.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "phones"}, indent=1))


if __name__ == "__main__":
    main()
