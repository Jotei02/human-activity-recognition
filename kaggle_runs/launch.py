"""
Run the model comparison on Kaggle CPUs (private kernels, no GPU).

    python -m kaggle_runs.launch prep            # HHAR download -> windows
    python -m kaggle_runs.launch train           # five kernels, after prep has finished
    python -m kaggle_runs.launch train NAME      # only the job that starts with this model
    python -m kaggle_runs.launch wait prep|train|NAME # until done; exits 1 if any kernel failed
    python -m kaggle_runs.launch final           # train the model that ships, after prep; wait final
    python -m kaggle_runs.launch server          # the extra models of design D; wait server; fetch-server DIR
    python -m kaggle_runs.launch none            # compare versions that can say "none of these"; wait none; fetch-none DIR
    python -m kaggle_runs.launch prep-sizes | train-sizes | wait sizes-prep|sizes | fetch-sizes DIR
                                                 # the same for windows of 1.28 to 10.24 s
    python -m kaggle_runs.launch fetch DIR       # results and logs into DIR

Only the repository's Python files are uploaded, inside the kernel script. Needs the `kaggle` command
and KAGGLE_API_TOKEN (or that key in ~/.kaggle/kaggle.json).
"""
import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# One kernel each: Kaggle runs five CPU sessions at a time.
JOBS = [["mlp", "xgb"], ["cnn"], ["cnn_rot"], ["cnn_gru"], ["cnn_upright"], ["xgb_rich", "xgb_rich_upright"]]
SEEDS = 3
PREP = "har-windows"
HHAR = "https://archive.ics.uci.edu/static/public/344/heterogeneity+activity+recognition.zip"
PREP_STEPS = [
    "mkdir -p raw data/processed/hhar",
    f"curl -fsSL --retry 5 -o raw/hhar.zip '{HHAR}'",
    # The download holds a second archive ("Still exp") that is not used here.
    "cd raw && unzip -q hhar.zip 'Activity recognition exp.zip' && unzip -q 'Activity recognition exp.zip' && rm *.zip",
    "python scripts/profile_hhar.py --raw 'raw/Activity recognition exp' --out raw/profile.json > /dev/null",
    "python -m training.windows --out $OUT/hhar_windows.npz --workers 4",
]


# Window sizes: seconds, models. The longest is the slowest, so it gets two kernels.
SIZE_JOBS = {"har-size-1": (1.28, ["xgb_rich_upright", "cnn", "cnn_upright"]),
             "har-size-2": (2.56, ["xgb_rich_upright", "cnn", "cnn_upright"]),
             "har-size-5": (5.12, ["xgb_rich_upright", "cnn", "cnn_upright"]),
             "har-size-10a": (10.24, ["cnn"]), "har-size-10b": (10.24, ["xgb_rich_upright", "cnn_upright"])}
SIZES_PREP = "har-windows-sizes"


def slug(job):
    return "har-cv-" + job[0].replace("_", "-")


def train_steps(job):
    """Four runs at a time, one core each; the step fails if any of them fails."""
    base = "python -m training.crossval --windows $WINDOWS --model"
    runs = [f"{base} {m} --random-split --out $OUT/{m}_random.npz" for m in job]
    runs += [f"{base} {m} --seed {s} --out $OUT/{m}_seed{s}.npz" for m in job for s in range(SEEDS)]
    return parallel(runs)


def size_steps(seconds, models):
    base = f"python -m training.crossval --windows $WINDOWS_DIR/hhar_windows_{seconds}.npz --long-windows $WINDOWS_DIR/hhar_windows_10.24.npz"
    return parallel([f"{base} --model {m} --seed {s} --out $OUT/{m}_w{seconds}_seed{s}.npz" for m in models for s in range(SEEDS)])


def parallel(runs):
    return [f"export OMP_NUM_THREADS=1; printf '%s\\0' {' '.join(chr(39) + r + chr(39) for r in runs)} | xargs -0 -P4 -I{{}} bash -c '{{}}'"]


def kaggle(*args, check=True):
    env = dict(os.environ)
    if "KAGGLE_API_TOKEN" not in env:
        env["KAGGLE_API_TOKEN"] = json.loads((Path.home() / ".kaggle/kaggle.json").read_text())["KAGGLE_API_TOKEN"]
    exe = shutil.which("kaggle") or str(Path(sys.executable).parent / "kaggle")
    p = subprocess.run([exe, *args], capture_output=True, text=True, env=env)
    if check and p.returncode:
        raise SystemExit(f"kaggle {' '.join(args)} failed:\n{p.stdout}\n{p.stderr}")
    return p.stdout + p.stderr


def username():
    m = re.search(r"username:\s*(\S+)", kaggle("config", "view"))
    return m.group(1) if m else sys.exit("could not read the Kaggle username")


def repo_blob():
    files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.py"],
                           cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz") as t:
        for f in files:
            if (ROOT / f).is_file():
                info = tarfile.TarInfo(f)       # no local user name or timestamps
                data = (ROOT / f).read_bytes()
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
    return base64.b64encode(buf.getvalue()).decode()


def push(name, steps, sources=()):
    user = username()
    src = (ROOT / "kaggle_runs/kernel_main.py").read_text()
    src = src.replace('REPO_B64 = ""', f'REPO_B64 = "{repo_blob()}"', 1).replace("STEPS = []", f"STEPS = {json.dumps(steps)}", 1)
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "kernel.py").write_text(src)
        (Path(d) / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{user}/{name}", "title": name, "code_file": "kernel.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True,
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [f"{user}/{s}" for s in sources]}))
        print(kaggle("kernels", "push", "-p", d).strip())


def wait(names, hours=6):
    user, left, failed = username(), set(names), []
    end = time.time() + hours * 3600
    while left and time.time() < end:
        for n in sorted(left):
            s = kaggle("kernels", "status", f"{user}/{n}", check=False)
            if "COMPLETE" in s:
                print("FINISHED", n, flush=True)
                left.discard(n)
            elif "ERROR" in s or "CANCEL" in s:
                print("FAILED", n, s.strip(), flush=True)
                left.discard(n), failed.append(n)
        if left:
            time.sleep(45)
    if left:
        print("TIMED OUT, still not finished:", *sorted(left))
    sys.exit(bool(left or failed))


def main():
    cmd, arg = (sys.argv[1:] + ["", ""])[:2]
    if cmd == "prep":
        push(PREP, PREP_STEPS)
    elif cmd == "train":
        for j in [j for j in JOBS if arg in ("", j[0])]:
            push(slug(j), train_steps(j), [PREP])
    elif cmd == "final":
        push("har-final", ["pip install -q onnxmltools onnxruntime", "python -m training.final --windows $WINDOWS --out $OUT/hhar"], [PREP])
    elif cmd == "prep-sizes":
        push(SIZES_PREP, PREP_STEPS[:-1] + [PREP_STEPS[-1].replace("hhar_windows.npz", f"hhar_windows_{s}.npz --seconds {s}")
                                            for s in (1.28, 2.56, 5.12, 10.24)])
    elif cmd == "train-sizes":
        for name, job in SIZE_JOBS.items():
            push(name, size_steps(*job), [SIZES_PREP])
    elif cmd == "server":
        push("har-server", ["pip install -q onnxmltools onnxruntime onnx"] + parallel(
            [f"python -m training.server_models --windows $WINDOWS --out $OUT/server --only {m}" for m in ("cnn", "cnn_rot", "cnn_gru", "cnn_upright", "xgb_rich")]), [PREP])
    elif cmd == "wait" and arg == "server":
        wait(["har-server"])
    elif cmd == "fetch-server" and arg:
        Path(arg).mkdir(parents=True, exist_ok=True)
        print(kaggle("kernels", "output", f"{username()}/har-server", "-p", arg, check=False)[-300:])
    elif cmd == "none":
        fits = [f"python -m training.none_of_these fit --windows $OUT/hhar_windows_none.npz --seed {s} --out $OUT/none_seed{s}.npz" for s in range(SEEDS)]
        push("har-none", PREP_STEPS[:-1] + ["python -m training.windows --none --out $OUT/hhar_windows_none.npz --workers 4"] + parallel(fits)
             + ["python -m training.none_of_these report $OUT/none_seed*.npz --out $OUT/none_of_these.json"])
    elif cmd == "wait" and arg == "none":
        wait(["har-none"])
    elif cmd == "fetch-none" and arg:
        Path(arg).mkdir(parents=True, exist_ok=True)
        print(kaggle("kernels", "output", f"{username()}/har-none", "-p", arg, check=False)[-300:])
    elif cmd == "wait" and arg == "final":
        wait(["har-final"])
    elif cmd == "wait" and arg in ("sizes-prep", "sizes"):
        wait([SIZES_PREP] if arg == "sizes-prep" else list(SIZE_JOBS))
    elif cmd == "fetch-sizes" and arg:
        Path(arg).mkdir(parents=True, exist_ok=True)
        for name in SIZE_JOBS:
            kaggle("kernels", "output", f"{username()}/{name}", "-p", arg, check=False)
        print(*sorted(f.name for f in Path(arg).iterdir()), sep="\n")
    elif cmd == "wait" and arg in ["prep", "train"] + [j[0] for j in JOBS]:
        wait([PREP] if arg == "prep" else [slug(j) for j in JOBS if arg in ("train", j[0])])
    elif cmd == "fetch" and arg:
        Path(arg).mkdir(parents=True, exist_ok=True)
        for j in JOBS:
            kaggle("kernels", "output", f"{username()}/{slug(j)}", "-p", arg, check=False)
        print(*sorted(f.name for f in Path(arg).iterdir()), sep="\n")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
