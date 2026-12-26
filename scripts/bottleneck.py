"""
bottleneck.py
-------------
What limits single-sample mode: handling HTTP requests, or making predictions?

Three modes send the same samples. They differ in how many requests and predictions that takes:

    single       1 request and 1 prediction per sample
    per_sample   1 request per 50 samples, 1 prediction per sample
    per_batch    1 request and 1 prediction per 50 samples

This isolates the original buffer (BUFFER=server_clock); the event-time buffer predicts once per
sensor second however the samples are sent. The server is pinned to one core and the load generator to another, and the CPU time of each
is recorded, so a slow load generator cannot be mistaken for a slow server. Linux only.

    python scripts/bottleneck.py --users 80 --duration 15 --repeats 3
"""
import argparse
import json
import os
import platform
import statistics as st
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sweep import wait_ready  # noqa: E402

MODES = {"single": (1, "per_batch"), "per_sample": (50, "per_sample"), "per_batch": (50, "per_batch")}


def cpu_seconds(pid):
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")


def run(mode, users, duration, port, stream, cores):
    batch, infer = MODES[mode]
    env = dict(os.environ, MODEL="uci_v1", BUFFER="server_clock", INFER_MODE=infer, METRICS_WINDOW=str(int(users * 50 * duration * 1.2) + 1000),
               PYTHONPATH=os.getcwd(), OMP_NUM_THREADS="1")
    srv = subprocess.Popen(["taskset", "-c", cores[0], sys.executable, "-m", "uvicorn", "inference.api.main:app",
                            "--port", str(port), "--log-level", "warning"], env=env)
    try:
        if not wait_ready(port) or srv.poll() is not None:
            raise RuntimeError("server did not start")
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "r.json")
            c0, u0 = cpu_seconds(srv.pid), os.times()
            # "sent" stamps: an overloaded run falls behind, and the buffer silently discards
            # samples more than 10 s old, which would skip the predictions being measured.
            subprocess.run(["taskset", "-c", cores[1], sys.executable, "load_test.py", "--url",
                            f"http://localhost:{port}", "--users", str(users), "--batch-size", str(batch),
                            "--duration", str(duration), "--stamps", "sent", "--stream", stream, "--out", out],
                           env=env, check=True, stdout=subprocess.DEVNULL)
            c1, u1 = cpu_seconds(srv.pid), os.times()
            r = json.load(open(out))[0]
    finally:
        srv.terminate()
        srv.wait(timeout=20)
    t = r["server"]["totals"]
    client = (u1.children_user + u1.children_system) - (u0.children_user + u0.children_system)
    return {"mode": mode, "users": users, "rate_hz_per_user": r["mean_achieved_rate_hz_per_user"],
            "samples": r["total_sent"], "queued": t["queued_samples"], "requests": r["total_requests"],
            "predictions": t["inferences"], "server_cpu_s": round(c1 - c0, 2),
            "server_core_use": round((c1 - c0) / duration, 2), "client_core_use": round(client / duration, 2),
            "server_cpu_us_per_sample": round(1e6 * (c1 - c0) / r["total_sent"], 1),
            "e2e_p99_ms": r["server"]["e2e_latency_ms"]["p99"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--users", type=int, default=80)
    p.add_argument("--duration", type=float, default=15)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--cores", nargs=2, default=["0", "1"], help="server core, load generator core")
    p.add_argument("--stream", default="data/processed/train_stream.npy")
    p.add_argument("--out", default="docs/results/bottleneck.json")
    a = p.parse_args()
    rows, port = [], 8300
    for _ in range(a.repeats):            # interleaved, so slow drift hits every mode equally
        for mode in MODES:
            port += 1
            rows.append(run(mode, a.users, a.duration, port, a.stream, a.cores))
            print(rows[-1], flush=True)
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "?")
    json.dump({"machine": {"cpu": cpu, "os": platform.platform(), "python": platform.python_version()},
               "duration_s": a.duration, "runs": rows}, open(a.out, "w"), indent=1)
    for mode in MODES:
        rs = [r for r in rows if r["mode"] == mode]
        print(mode, {k: (st.median(r[k] for r in rs), min(r[k] for r in rs), max(r[k] for r in rs))
                     for k in ("rate_hz_per_user", "server_cpu_us_per_sample", "server_core_use", "client_core_use")})


if __name__ == "__main__":
    main()
