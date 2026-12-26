"""Steady traffic for either design: one second of samples per phone per second. No faults, no retries."""
import argparse
import asyncio
import json
import time

import aiohttp
import numpy as np

from pipeline.clock import SteadyClock


async def main(a):
    stream, late, ms, bad = np.load(a.stream).astype(np.float32), [], [], 0
    t0, clock, start_at = float(int(time.time()) + 2), SteadyClock(), time.monotonic() + 2
    first = int(time.time()) % 10_000_000 * 1000

    async def phone(s, u):
        nonlocal bad
        for k in range(a.seconds):
            due = start_at + k + 1 + u / a.users
            await asyncio.sleep(max(0.0, due - time.monotonic()))
            late.append(time.monotonic() - due)
            x = stream[(u * 9137 + k * 50 + np.arange(50)) % len(stream)]
            t = time.perf_counter()
            async with s.post(f"{a.url}/ingest_batch", json={"user_id": first + u, "ts": (t0 + k + (np.arange(50) + .5) / 50).tolist(),
                                                            "samples": x.tolist()}) as r:
                bad += r.status != 200
            ms.append((time.perf_counter() - t) * 1000)

    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as s:
        await asyncio.gather(*[phone(s, u) for u in range(a.users)])
        await asyncio.sleep(2)
        delay, count = [], 0
        for u in range(0, a.users, max(1, a.users // 50)):
            async with s.get(f"{a.url}/devices/{first + u}/history?limit=600") as r:
                rows = (await r.json())["predictions"] if r.status == 200 else []
            count += len(rows)
            delay += [clock.to_steady(r["predicted_at"]) - (r["window_end"] - t0 + start_at) - u / a.users for r in rows]
    json.dump({"refused": bad, "clock_jumps_s": clock.jumps, "sender_late_p99_ms": round(float(np.percentile(late, 99)) * 1000, 1),
               "accepted_p50_ms": round(float(np.percentile(ms, 50)), 1), "accepted_p99_ms": round(float(np.percentile(ms, 99)), 1),
               # From the moment the phone sends the second that completes a window.
               "sent_to_stored_p50_ms": round(float(np.percentile(delay, 50)) * 1000, 1),
               "sent_to_stored_p99_ms": round(float(np.percentile(delay, 99)) * 1000, 1), "sampled_predictions": count}, open(a.out, "w"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--users", type=int, default=200)
    p.add_argument("--seconds", type=int, default=20)
    p.add_argument("--stream", required=True)
    p.add_argument("--out", required=True)
    asyncio.run(main(p.parse_args()))
