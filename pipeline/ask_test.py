"""
Design D end to end: phones that ask the gateway when they are unsure.

    docker compose up -d --build --wait
    python -m pipeline.ask_test                     # normal
    python -m pipeline.ask_test --delay 300         # 300 ms added to every request
    python -m pipeline.ask_test --down              # no server at all
    python -m pipeline.ask_test --kill-at 25        # the gateway is killed mid-run and Docker restarts it

All 30 people of UCI HAR, which no model here was trained on ("laying" left out). The page's own JavaScript runs for 240 phones at
once, in real time. Needs Node.js. Scores are macro-F1 per person, then averaged; intervals resample people.
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from pipeline.capacity import container_cpu
from pipeline.kill_test import kill_in_compose
from scripts.prepare_data import load_split
from training.summarise import interval, macro_f1

NAMES = ["walk", "stairsup", "stairsdown", "sit", "stand"]


def stretches(uci):
    """Continuous recordings of one activity, rebuilt from windows that overlap by half: [(person, activity, samples)]."""
    out = []
    for split in ("train", "test"):
        X, y = load_split(uci, split)
        who = np.loadtxt(Path(uci, split, f"subject_{split}.txt")).astype(int)
        joined = [who[j] == who[j + 1] and y[j] == y[j + 1] and np.allclose(X[j][64:], X[j + 1][:64], atol=1e-4) for j in range(len(X) - 1)]
        cuts = np.r_[0, np.flatnonzero(~np.array(joined)) + 1, len(X)]
        for i, j in zip(cuts[:-1], cuts[1:]):
            if y[i] <= 5:
                out.append((int(who[i]), NAMES[y[i] - 1], np.concatenate([X[i][:64], *[w[64:] for w in X[i:j]]])))
    return out


def share_out(lengths, phones):
    """Longest first, each to the phone with the least to do, so all finish at about the same time."""
    load, plan = np.zeros(phones), [[] for _ in range(phones)]
    for i in np.argsort(lengths)[::-1]:
        k = int(load.argmin())
        plan[k].append(int(i))
        load[k] += lengths[i] / 50 + 2
    return plan


def score(answers, runs):
    who, y = (np.array([runs[a["stretch"]][k] for a in answers]) for k in (0, 1))
    phone, final = (np.array([a[k] for a in answers]) for k in ("phone", "final"))
    unsure = np.array([a["phone_unsure"] for a in answers])
    better = np.array([a["improved"] for a in answers])
    sure = ~np.array([a["final_unsure"] for a in answers])
    per = lambda p: np.array([macro_f1(y[who == u], p[who == u]) for u in np.unique(who)])      # noqa: E731
    r3 = lambda v: [round(x, 3) for x in interval(v)]                                          # noqa: E731
    gain = per(final) - per(phone)
    ms = np.array([a["ms"] for a in answers])[better]
    return {"answers": len(y), "phone_alone": r3(per(phone)), "with_second_opinion": r3(per(final)), "gain": r3(gain),
            "people_better": int((gain > 0).sum()), "people_worse": int((gain < 0).sum()),
            "share_unsure": round(float(unsure.mean()), 3), "share_of_unsure_answered": round(float(better.sum() / unsure.sum()), 3),
            "right_on_unsure": {"phone": round(float((phone == y)[unsure].mean()), 3), "final": round(float((final == y)[unsure].mean()), 3)},
            "sure_after": {"share": round(float(sure.mean()), 3), "right": round(float((final == y)[sure].mean()), 3)},
            "sure_before": {"share": round(float((~unsure).mean()), 3), "right": round(float((phone == y)[~unsure].mean()), 3)},
            "ms_to_second_opinion": {q: round(float(np.percentile(ms, p)), 1) for q, p in (("p50", 50), ("p99", 99))} if len(ms) else None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--uci", default="data/raw/UCI HAR Dataset")
    p.add_argument("--phones", type=int, default=240)
    p.add_argument("--url", default="http://localhost:8000/second_opinion")
    p.add_argument("--delay", type=int, default=0)
    p.add_argument("--down", action="store_true")
    p.add_argument("--kill-at", type=float)
    p.add_argument("--out", help="append the result to this JSON-lines file")
    a = p.parse_args()
    runs = stretches(a.uci)
    plan = share_out([len(r[2]) for r in runs], a.phones)
    first = np.cumsum([0] + [len(r[2]) for r in runs])
    hours = first[-1] / 50 / 3600
    with tempfile.TemporaryDirectory() as d:
        Path(d, "plan.json").write_text(json.dumps([[[i, int(first[i]), len(runs[i][2])] for i in s] for s in plan]))
        Path(d, "x.bin").write_bytes(np.concatenate([r[2] for r in runs]).astype("<f4").tobytes())
        idle = 0
        if not a.down:                       # what the gateway uses for health checks and its own upkeep
            before = container_cpu()["gateway"]
            time.sleep(10)
            idle = (container_cpu()["gateway"] - before) / 10
            before = container_cpu()["gateway"]
        node = os.getenv("NODE") or shutil.which("node")
        t0 = time.monotonic()
        js = subprocess.Popen([node, "pipeline/ask_replay.mjs", f"{d}/plan.json", f"{d}/x.bin", f"{d}/out.json",
                               "http://localhost:9/none" if a.down else a.url, str(a.delay)])
        if a.kill_at:
            time.sleep(a.kill_at)
            kill_in_compose("gateway")
        assert js.wait(300) == 0
        took = time.monotonic() - t0
        used = None if a.down or a.kill_at else container_cpu()["gateway"] - before - idle * took    # a restart resets the counter
        r = json.loads(Path(d, "out.json").read_text())
    s = r["stats"]
    out = {"condition": "down" if a.down else f"killed at {a.kill_at} s" if a.kill_at else "normal", "delay_ms": a.delay, "phones": a.phones,
           **score(r["answers"], runs), "recorded_hours": round(hours, 2), "requests": s["requests"], "failed": s["failed"],
           "share_of_windows_sent": round(s["windows_sent"] / len(r["answers"]), 3),
           "bytes_per_hour": round(s["bytes"] / hours), "all_raw_data_binary_bytes_per_hour": 50 * 12 * 3600,
           "gateway_cores_per_1000_phones": None if used is None else round(used / (hours * 3600) * 1000, 3),
           "gateway_idle_cores": round(idle, 3), "replay_late_ms": {k: round(v, 1) for k, v in s["tick_late_ms"].items()}, "took_s": round(took, 1)}
    if a.kill_at:                            # answers around the crash: did any phone stop answering, and how long was help missing?
        lost = [q["at_s"] for q in r["answers"] if q["phone_unsure"] and not q["improved"] and q["at_s"] > a.kill_at - 3]
        out["help_missing_s"] = round(max(lost) - min(lost), 1) if lost else 0
    print(json.dumps(out))
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
