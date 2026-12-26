"""
profile_hhar.py
---------------
What do timestamps from real phones and watches look like? Profiles the HHAR recordings before a
replay is built on them.

    python scripts/profile_hhar.py --raw "<dir with the four HHAR csv files>"      # needs polars

Creation_Time (ns) is the sensor's own clock; Arrival_Time (ms) is when the app received the sample.
Rows are sorted by Index, the recorded order: neighbouring rows are sometimes swapped in the files.
One stream per file, user and device. Streams under 1,000 samples are listed as near-empty, not profiled.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

FILES = ["Phones_accelerometer", "Phones_gyroscope", "Watch_accelerometer", "Watch_gyroscope"]


def profile(args):
    raw, cache, name = args
    import polars as pl
    pq = Path(cache) / f"{name}.parquet"
    if not pq.exists():
        pl.scan_csv(Path(raw) / f"{name}.csv", schema_overrides={"Creation_Time": pl.Int64, "Arrival_Time": pl.Int64}
                    ).select("Index", "Arrival_Time", "Creation_Time", *[pl.col(c).cast(pl.Float32) for c in "xyz"],
                             "User", "Model", "Device", "gt").sink_parquet(pq)
    d = pl.read_parquet(pq, columns=["Index", "Arrival_Time", "Creation_Time", "User", "Model", "Device", "gt"])
    swapped = d.select((pl.col("Index").diff().over("User", "Device") < 0).sum()).item()
    d = d.sort("Device", "User", "Index", maintain_order=True).with_columns(
        dc=pl.col("Creation_Time").diff().over("User", "Device") / 1e9,
        da=pl.col("Arrival_Time").diff().over("User", "Device") / 1e3,
        off=pl.col("Arrival_Time") / 1e3 - pl.col("Creation_Time") / 1e9)
    ok = (pl.col("da").abs() < 1) & (pl.col("dc").abs() < 10)
    g = d.group_by("Device", "Model", "User").agg(
        n=pl.len(),
        minutes=(pl.col("Arrival_Time").max() - pl.col("Arrival_Time").min()) / 6e4,
        rate_hz=1 / pl.col("dc").filter(pl.col("dc") > 0).median(),
        dt_p5_ms=pl.col("dc").filter(pl.col("dc") > 0).quantile(0.05) * 1e3,
        dt_p95_ms=pl.col("dc").filter(pl.col("dc") > 0).quantile(0.95) * 1e3,
        # Seconds the sensor clock advances per second of arrival time, over unbroken stretches.
        clock_speed=pl.col("dc").filter(ok).sum() / pl.col("da").filter(ok).sum(),
        arrival_rate_hz=ok.sum() / pl.col("da").filter(ok).sum(),
        backwards=(pl.col("dc") < 0).sum(), duplicates=(pl.col("dc") == 0).sum(),
        gaps_over_200ms=((pl.col("dc") > 0.2) & (pl.col("dc") <= 10)).sum(),
        jumps_over_10s=(pl.col("dc").abs() > 10).sum(), largest_jump_s=pl.col("dc").abs().max(),
        arrival_backwards=(pl.col("da") < 0).sum(), arrival_gaps_over_1s=(pl.col("da") > 1).sum(),
        same_arrival_share=(pl.col("da") == 0).mean(),
        clock_offset_s=pl.col("off").median(),
        offset_p1_s=pl.col("off").quantile(0.01), offset_p99_s=pl.col("off").quantile(0.99),
        no_label=(pl.col("gt") == "null").sum()).sort("Device", "User")
    rows = g.to_dicts()
    return name, {"swapped_rows_in_file": swapped, "streams": [r for r in rows if r["n"] >= 1000],
                  "near_empty": [{k: r[k] for k in ("Device", "User", "n")} for r in rows if r["n"] < 1000]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--cache", default="data/processed/hhar")
    p.add_argument("--out", default="docs/results/hhar_timestamps.json")
    a = p.parse_args()
    Path(a.cache).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(2) as ex:
        res = dict(ex.map(profile, [(a.raw, a.cache, f) for f in FILES]))
    Path(a.out).write_text(json.dumps(res, indent=1))
    for name, block in res.items():
        rows = block["streams"]
        print(f"\n== {name}: {sum(r['n'] for r in rows):,} samples, {len(rows)} streams, "
              f"{len(block['near_empty'])} near-empty, {block['swapped_rows_in_file']} swapped rows")
        for dev in sorted({r["Device"] for r in rows}):
            rs = [r for r in rows if r["Device"] == dev]
            s = lambda k: sum(r[k] for r in rs)  # noqa: E731
            print(f"{dev:10} users {len(rs)} rate {min(r['rate_hz'] for r in rs):6.1f}-{max(r['rate_hz'] for r in rs):6.1f} Hz"
                  f" back {s('backwards'):6} dup {s('duplicates'):7} gaps {s('gaps_over_200ms'):6} jumps {s('jumps_over_10s'):4}"
                  f" max_jump {max(r['largest_jump_s'] for r in rs):.3g}s arr_gap>1s {s('arrival_gaps_over_1s'):4}"
                  f" clock speed {min(r['clock_speed'] for r in rs):.3f}-{max(r['clock_speed'] for r in rs):.3f}"
                  f" arrival rate {min(r['arrival_rate_hz'] for r in rs):.1f}-{max(r['arrival_rate_hz'] for r in rs):.1f}"
                  f" offset {min(r['clock_offset_s'] for r in rs):.4g}..{max(r['clock_offset_s'] for r in rs):.4g}s")


if __name__ == "__main__":
    main()
