"""Load one HHAR device and user as a 6-channel stream. Needs the cache from scripts/profile_hhar.py."""
from pathlib import Path

import numpy as np

CACHE = Path("data/processed/hhar")
G = 9.80665                      # HHAR is in m/s^2, UCI HAR (the training data) in g
PHONES = ["nexus4_1", "nexus4_2", "s3_1", "s3_2", "s3mini_1", "s3mini_2"]     # Galaxy S+ has no gyroscope
WATCHES = ["gear_1", "gear_2", "lgwatch_1", "lgwatch_2"]


def _sensor(kind, device, user):
    import polars as pl
    who = "Phones" if device in PHONES else "Watch"
    d = (pl.scan_parquet(CACHE / f"{who}_{kind}.parquet")
         .filter((pl.col("Device") == device) & (pl.col("User") == user)).collect().sort("Index", maintain_order=True))
    return ((d["Creation_Time"].to_numpy() - d["Creation_Time"][0]) / 1e9 if len(d) else np.empty(0),
            d["Creation_Time"][0] / 1e9 if len(d) else 0.0, d["Arrival_Time"].to_numpy() / 1e3,
            d.select("x", "y", "z").to_numpy(), d["gt"].to_numpy())


def load(device, user):
    """(sensor time s, arrival time s, samples (n, 6) in g and rad/s, label), in recorded order.
    Gyroscope values are interpolated onto the accelerometer's timestamps; accelerometer samples with
    no gyroscope sample within 0.2 s are left out."""
    ta, a0, arr, acc, gt = _sensor("accelerometer", device, user)
    tg, g0, _, gyr, _ = _sensor("gyroscope", device, user)
    if len(ta) < 1000 or len(tg) < 1000:
        return None
    ta = ta + (a0 - g0)          # both relative to the first gyroscope sample
    order = np.argsort(tg, kind="stable")
    tg, gyr = tg[order], gyr[order]
    j = np.clip(np.searchsorted(tg, ta), 1, len(tg) - 1)
    near = np.minimum(np.abs(tg[j] - ta), np.abs(ta - tg[j - 1])) <= 0.2
    x = np.column_stack([acc / G, *[np.interp(ta, tg, gyr[:, c]) for c in range(3)]]).astype(np.float32)
    return ta[near], arr[near], x[near], gt[near]
