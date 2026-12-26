"""
What does a crash cost? Kill the process that makes predictions, mid-run, with no warning (SIGKILL).

    python -m pipeline.kill_test --design a          # the single server
    python -m pipeline.kill_test --design b          # the pipeline; needs BROKERS and DATABASE_URL
    python -m pipeline.kill_test --design b --workers 2
    python -m pipeline.kill_test --design b --compose --victim worker     # against `docker compose up`

Simulated phones send one second of real motion data per second and behave as phones should: a batch that is
not accepted is kept and sent again, in order. The killed process is started again at once, as Docker would.
Afterwards every window is compared with a reference made from the same data without a crash.
"""
import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
import uuid

import aiohttp
import numpy as np

from pipeline.clock import SteadyClock
from utils.event_window import EventTimeWindow
from utils.predictor import ActivityModel


def start(design, port, topic, log, worker=None, session_ms=6000):
    env = dict(os.environ, TOPIC=topic, SESSION_TIMEOUT_MS=str(session_ms), OMP_NUM_THREADS="1")
    if worker is None:
        app = "inference.api.main:app" if design == "a" else "pipeline.gateway:app"
        cmd = [sys.executable, "-m", "uvicorn", app, "--port", str(port), "--log-level", "warning"]
    else:
        env["METRICS_PORT"] = str(9200 + worker)
        cmd = [sys.executable, "-m", "pipeline.worker"]
    return subprocess.Popen(cmd, env=env, stdout=log, stderr=log)


# The process inside the container is killed, so Docker sees a crash and restarts it. For the broker and the
# database, Docker itself kills the container and starts it again.
def kill_in_compose(victim):
    dc = ["docker", "compose"]
    if victim in ("worker", "gateway"):
        subprocess.run([*dc, "exec", "-T", victim, "sh", "-c", "kill -9 $(cat /proc/1/task/1/children)"], check=False)
    else:
        subprocess.run([*dc, "kill", "-s", "KILL", victim], check=True, stderr=subprocess.DEVNULL)
        subprocess.run([*dc, "start", victim], check=True, stderr=subprocess.DEVNULL)


async def ready(session, url):
    for _ in range(200):
        try:
            async with session.get(url) as r:
                if r.status == 200:
                    return
        except aiohttp.ClientError:
            pass
        await asyncio.sleep(0.1)
    raise RuntimeError("the service did not start")


async def phone(session, base, user, seconds, start_at, data, stats):
    for k in range(seconds):
        ts, x = data[k]
        due = start_at + k + 1 + user / stats["users"]
        await asyncio.sleep(max(0.0, due - time.monotonic()))
        body = {"user_id": stats["first"] + user, "ts": ts.tolist(), "samples": x.tolist()}
        while True:
            try:
                async with session.post(f"{base}/ingest_batch", json=body) as r:
                    if r.status == 200:
                        break
                    stats["refused"] += 1
            except aiohttp.ClientError:
                stats["refused"] += 1
            await asyncio.sleep(0.5)


async def run(a):
    stream = (np.random.default_rng(0).normal([0, 0, 1, 0, 0, 0], .2, (5000, 6)) if a.synthetic else np.load(a.stream)).astype(np.float32)
    first = int(time.time()) % 10_000_000 * 100                        # device ids no earlier run has used
    topic, base = "kill-" + uuid.uuid4().hex[:8], f"http://localhost:{a.port}"
    log = open(a.log, "w")
    procs = {} if a.compose else {"front": start(a.design, a.port, topic, log)}
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as s:
        try:
            await ready(s, base + "/healthz")
            if a.design == "b" and not a.compose:
                for i in range(a.workers):
                    procs[i] = start("b", a.port, topic, log, worker=i, session_ms=a.session_ms)
            await asyncio.sleep(8 if a.design == "b" and not a.compose else 1)          # workers share out the partitions
            t0 = float(int(time.time()) + 2)                # the sensors' own time
            clock = SteadyClock()
            start_at = time.monotonic() + 2                 # the same moment on a clock that never jumps
            stats = {"users": a.users, "first": first, "refused": 0}
            data = [[(t0 + k + (np.arange(50) + .5) / 50, stream[(u * 9137 + k * 50 + np.arange(50)) % len(stream)])
                     for k in range(a.seconds)] for u in range(a.users)]
            phones = asyncio.gather(*[phone(s, base, u, a.seconds, start_at, data[u], stats) for u in range(a.users)])
            killed_at = None
            if a.kill_at:
                await asyncio.sleep(max(0.0, start_at + a.kill_at - time.monotonic()))
                killed_at = time.monotonic()
                if a.compose:
                    await asyncio.to_thread(kill_in_compose, a.victim)
                else:
                    victim = "front" if a.design == "a" or a.victim == "gateway" else 0
                    procs[victim].send_signal(signal.SIGKILL)
                    procs[victim].wait()
                    procs[victim] = start(a.design, a.port, topic, log, worker=None if victim == "front" else 0,
                                          session_ms=a.session_ms)
            await phones
            await asyncio.sleep(a.settle)
            got = {}
            for u in range(a.users):
                async with s.get(f"{base}/devices/{first + u}/history?limit=600") as r:
                    got[u] = (await r.json())["predictions"] if r.status == 200 else []
        finally:
            for p in procs.values():
                p.terminate()
            for p in procs.values():
                try:
                    p.wait(10)
                except subprocess.TimeoutExpired:
                    p.kill()
            log.close()

    model, want = ActivityModel(), {}
    for u in range(a.users):
        w = EventTimeWindow()
        out = [o for ts, x in data[u] for o in w.add(ts, x)]
        for o, p in zip(out, model.probabilities(np.stack([o.data for o in out]))):
            want[u, round(o.end, 3)] = (model.labels[int(p.argmax())], float(p.max()))
    have = [(u, round(r["window_end"], 3), r) for u, rows in got.items() for r in rows]
    keys = {(u, e) for u, e, _ in have}
    lost = set(want) - keys
    delay = np.array([clock.to_steady(r["predicted_at"]) - (e - t0 + start_at) for _, e, r in have])
    mistakes = [(r["label"], r["confidence"], *want[u, e]) for u, e, r in have
                if (u, e) in want and (r["label"] != want[u, e][0] or abs(r["confidence"] - want[u, e][1]) > 1e-4)]
    if mistakes:
        print("wrong (label, confidence, expected label, expected confidence):", mistakes[:5], file=sys.stderr)
    out = {"design": a.design, "victim": a.victim if a.design == "b" else "server", "compose": a.compose, "workers": a.workers if a.design == "b" else None, "users": a.users, "seconds": a.seconds,
           "kill_at": a.kill_at, "windows_expected": len(want), "lost": len(lost), "repeated": len(have) - len(keys),
           "unexpected": len(keys - set(want)),
           "wrong": len(mistakes),
           "sent_again": stats["refused"], "clock_jumps_s": clock.jumps,
           "delay_s": {q: round(float(np.percentile(delay, p)), 2) for q, p in (("p50", 50), ("p99", 99), ("max", 100))} if have else None}
    if killed_at:
        # Longest silence any phone's owner would have seen on the screen around the crash.
        silent = []
        for u, rows in got.items():
            at = np.array(sorted(clock.to_steady(r["predicted_at"]) for r in rows))
            before, after = at[at < killed_at], at[at >= killed_at]
            if len(after):
                silent.append(after[0] - (before[-1] if len(before) else killed_at))
        out["lost_made_before_crash"] = sum(e - t0 + start_at <= killed_at - 1.1 for _, e in lost)
        out["lost_after_crash"] = len(lost) - out["lost_made_before_crash"]
        out["longest_silence_s"] = {"median": round(float(np.median(silent)), 1), "max": round(float(np.max(silent)), 1)}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--design", choices=["a", "b"], required=True)
    p.add_argument("--victim", choices=["worker", "gateway", "redpanda", "postgres"], default="worker")
    p.add_argument("--compose", action="store_true", help="test the services started by docker compose, on port 8000")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--users", type=int, default=60)
    p.add_argument("--seconds", type=int, default=40)
    p.add_argument("--kill-at", type=float, default=20, help="0: no crash")
    p.add_argument("--settle", type=float, default=4)
    p.add_argument("--session-ms", type=int, default=6000)
    p.add_argument("--port", type=int, default=8710)
    p.add_argument("--stream", default="data/processed/train_stream.npy")
    p.add_argument("--synthetic", action="store_true", help="random data instead of --stream; labels mean nothing")
    p.add_argument("--strict", action="store_true", help="exit 1 if anything is lost or wrong")
    p.add_argument("--log", default="/dev/null")
    p.add_argument("--out", help="append the result to this JSON-lines file")
    a = p.parse_args()
    if a.compose:
        a.port = 8000
    elif a.victim in ("redpanda", "postgres"):
        p.error("killing the broker or the database needs --compose")
    r = asyncio.run(run(a))
    print(json.dumps(r))
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(r) + "\n")
    if a.strict and (r["lost"] or r["wrong"] or r["unexpected"]):
        sys.exit(1)


if __name__ == "__main__":
    main()
