"""Server CPU per sample with the old and the new buffer. Linux only; run from the repo root."""
import json
import os
import subprocess
import sys
import tempfile
sys.path[:0] = ["scripts", "."]
OUT = os.path.join(tempfile.mkdtemp(), "run.json")
from bottleneck import cpu_seconds, wait_ready
port, res = 8500, {}
for rep in range(2):
  for buf in ("server_clock","event_time"):
    port+=1
    env=dict(os.environ,MODEL="uci_v1",BUFFER=buf,METRICS_WINDOW="200000",PYTHONPATH=os.getcwd(),OMP_NUM_THREADS="1")
    srv=subprocess.Popen(["taskset","-c","0",sys.executable,"-m","uvicorn","inference.api.main:app","--port",str(port),"--log-level","warning"],env=env)
    try:
        assert wait_ready(port) and srv.poll() is None
        c0=cpu_seconds(srv.pid)
        subprocess.run(["taskset","-c","1",sys.executable,"load_test.py","--url",f"http://localhost:{port}","--users","400","--batch-size","50","--duration","12","--stream","data/processed/train_stream.npy","--out",OUT],env=env,check=True,stdout=subprocess.DEVNULL)
        c=cpu_seconds(srv.pid)-c0
    finally: srv.terminate(); srv.wait(timeout=20)
    r=json.load(open(OUT))[0]
    row={"buffer":buf,"users":400,"rate_hz":r["mean_achieved_rate_hz_per_user"],"predictions":r["server"]["totals"]["inferences"],"dropped":r["server"]["totals"]["dropped_windows"],"server_core_use":round(c/12,2),"cpu_us_per_sample":round(1e6*c/r["total_sent"],1),"e2e_p50_ms":r["server"]["e2e_latency_ms"]["p50"],"e2e_p99_ms":r["server"]["e2e_latency_ms"]["p99"]}
    print(row,flush=True); res.setdefault(buf,[]).append(row)
json.dump(res,open("docs/results/buffer_capacity.json","w"),indent=1)
