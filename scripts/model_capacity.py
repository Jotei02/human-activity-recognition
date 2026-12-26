"""Server cost of the v1 model and the current one, same traffic. One core for the server, one for the load
generator. Linux only; run from the repo root. About a minute."""
import json
import os
import subprocess
import sys
import tempfile

sys.path[:0] = ["scripts", "."]
from bottleneck import cpu_seconds, wait_ready  # noqa: E402

SECONDS, rows, port = 8, [], 8600
out = os.path.join(tempfile.mkdtemp(), "run.json")
for model, users in [("uci_v1", 400), ("hhar", 400), ("hhar", 800)] * 2:
    port += 1
    env = dict(os.environ, MODEL=model, METRICS_WINDOW="200000", PYTHONPATH=os.getcwd(), OMP_NUM_THREADS="1")
    srv = subprocess.Popen(["taskset", "-c", "0", sys.executable, "-m", "uvicorn", "inference.api.main:app", "--port", str(port),
                            "--log-level", "warning"], env=env)
    try:
        assert wait_ready(port) and srv.poll() is None
        c0 = cpu_seconds(srv.pid)
        subprocess.run(["taskset", "-c", "1", sys.executable, "load_test.py", "--url", f"http://localhost:{port}", "--users", str(users),
                        "--batch-size", "50", "--duration", str(SECONDS), "--stream", "data/processed/train_stream.npy", "--out", out],
                       env=env, check=True, stdout=subprocess.DEVNULL)
        cpu = cpu_seconds(srv.pid) - c0
    finally:
        srv.terminate()
        srv.wait(timeout=20)
    r = json.load(open(out))[0]
    s = r["server"]
    rows.append({"model": model, "users": users, "rate_hz": r["mean_achieved_rate_hz_per_user"], "predictions": s["totals"]["inferences"],
                 "server_core_use": round(cpu / SECONDS, 2), "predict_p50_ms": s["latency_ms"]["p50"],
                 "e2e_p50_ms": s["e2e_latency_ms"]["p50"], "e2e_p99_ms": s["e2e_latency_ms"]["p99"]})
    print(rows[-1], flush=True)
json.dump(rows, open("docs/results/model_capacity.json", "w"), indent=1)
