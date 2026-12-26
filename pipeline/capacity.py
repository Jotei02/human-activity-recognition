"""
What the extra parts cost: CPU per part for the same traffic, single server against pipeline.

    docker compose up -d --wait && python -m pipeline.capacity --users 200

The pipeline is the running compose project, read from each container's own CPU counter. The single server runs as a
local process for the test. Prometheus and Grafana are left out of the total.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

from pipeline.kill_test import start

PARTS = ["gateway", "worker", "redpanda", "postgres"]


def docker(*args):
    return subprocess.run(["docker", *args], capture_output=True, text=True, check=True).stdout


def container_cpu():
    """CPU seconds used so far, per service (replicas added up)."""
    out = {}
    for s in PARTS:
        ids = docker("compose", "ps", "-q", s).split()
        stats = [docker("exec", i, "cat", "/sys/fs/cgroup/cpu.stat") for i in ids]
        out[s] = sum(int(t.split()[1]) for t in stats) / 1e6          # first line: usage_usec N
    return out


def process_cpu(pid):
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    return {"server": (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")}


def measure(design, url, read, a):
    out = os.path.join(tempfile.mkdtemp(), "r.json")
    before, t0 = read(), time.monotonic()
    subprocess.run([sys.executable, "-m", "pipeline.send", "--url", url, "--users", str(a.users), "--seconds", str(a.seconds),
                    "--stream", a.stream, "--out", out], check=True)
    after, took = read(), time.monotonic() - t0
    # Per second of traffic. Idle upkeep during the few seconds around it is included, slightly against the pipeline.
    use = {k: round((after[k] - before[k]) / a.seconds, 3) for k in after}
    row = {"design": design, "users": a.users, "seconds": a.seconds, "cores": use, "cores_total": round(sum(use.values()), 3),
           "measured_over_s": round(took, 1), **json.load(open(out))}
    print(json.dumps(row), flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--users", type=int, default=200)
    p.add_argument("--seconds", type=int, default=20)
    p.add_argument("--port", type=int, default=8730)
    p.add_argument("--stream", default="data/processed/train_stream.npy")
    p.add_argument("--out")
    a = p.parse_args()
    server = start("a", a.port, "", subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://localhost:{a.port}/healthz", timeout=1)
                break
            except OSError:
                time.sleep(0.1)
        measure("a", f"http://localhost:{a.port}", lambda: process_cpu(server.pid), a)
    finally:
        server.terminate()
        server.wait(10)
    measure("b", "http://localhost:8000", container_cpu, a)


if __name__ == "__main__":
    main()
