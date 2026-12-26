"""Runs on Kaggle. launch.py fills in REPO_B64 and STEPS; not meant to be run by hand."""
import base64
import io
import os
import subprocess
import sys
import tarfile
from pathlib import Path

REPO_B64 = ""
STEPS = []

work, out = Path("/kaggle/tmp/repo"), Path("/kaggle/working")
work.mkdir(parents=True, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(REPO_B64)), mode="r:xz").extractall(work, filter="data")
found = sorted(Path("/kaggle/input").rglob("hhar_windows*.npz"))
env = dict(os.environ, PYTHONPATH=str(work), OUT=str(out), WINDOWS=str(found[0]) if found else "",
           WINDOWS_DIR=str(found[0].parent) if found else "")
print("cores", os.cpu_count(), "windows", env["WINDOWS"], flush=True)
for step in STEPS:
    print("$", step, flush=True)
    if subprocess.run(step, shell=True, cwd=work, env=env, executable="/bin/bash").returncode:
        sys.exit(f"FAILED: {step}")
