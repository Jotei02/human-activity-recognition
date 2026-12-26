"""
hhar_pauses.py
--------------
When a device's samples stop arriving for over a second, what happened? Reads the cache written by
profile_hhar.py.

    paused      the sensor clock barely moved (< 0.2 s): it does not record the pause, so arrival and
                sensor time drift apart
    lost        the sensor clock moved on by about the same time: a visible hole in the data
    other       anything else
    burst_s     sensor time delivered in the next 0.5 s after the pause; well above 0.5 means a backlog
"""
import json
import sys
from pathlib import Path

import polars as pl

out = {}
for name in ("Phones_accelerometer", "Watch_accelerometer"):
    d = pl.read_parquet(Path("data/processed/hhar") / f"{name}.parquet",
                        columns=["Index", "Arrival_Time", "Creation_Time", "User", "Device"])
    d = d.sort("Device", "User", "Index", maintain_order=True).with_columns(
        a=pl.col("Arrival_Time") / 1e3, c=pl.col("Creation_Time") / 1e9)
    rows = []
    for (dev, user), g in d.group_by(["Device", "User"], maintain_order=True):
        a, c = g["a"].to_numpy(), g["c"].to_numpy()
        if len(a) < 1000:
            continue
        for i in ((a[1:] - a[:-1]) > 1).nonzero()[0]:
            da, dc = a[i + 1] - a[i], c[i + 1] - c[i]
            j = i + 1
            while j + 1 < len(a) and 0 <= a[j + 1] - a[i + 1] <= 0.5:
                j += 1
            kind = "paused" if abs(dc) < 0.2 else "lost" if abs(dc - da) < 0.25 * da else "other"
            rows.append({"device": dev, "kind": kind, "arrival_s": da, "sensor_s": dc, "burst_s": c[j] - c[i + 1]})
    t = pl.DataFrame(rows).group_by("device").agg(
        pauses=pl.len(), paused=(pl.col("kind") == "paused").mean().round(2), lost=(pl.col("kind") == "lost").mean().round(2),
        other=(pl.col("kind") == "other").mean().round(2), median_arrival_s=pl.col("arrival_s").median().round(2),
        total_arrival_s=pl.col("arrival_s").sum().round(0), median_burst_s=pl.col("burst_s").median().round(2),
        p90_burst_s=pl.col("burst_s").quantile(0.9).round(2)).sort("device")
    out[name] = t.to_dicts()
    print(name, *t.to_dicts(), sep="\n")
Path(sys.argv[1] if len(sys.argv) > 1 else "docs/results/hhar_pauses.json").write_text(json.dumps(out, indent=1))
