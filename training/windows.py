"""
HHAR recordings -> labelled windows, cut by the same code that serves live data (EventTimeWindow).

    python -m training.windows --out data/processed/hhar_windows.npz

A window is kept only if every labelled sample in it has the same activity; "null" (time between activities) is left out,
unless --none keeps it as a seventh class.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from replay.hhar import PHONES, WATCHES, load
from utils.event_window import EventTimeWindow

CLASSES = ["walk", "stairsup", "stairsdown", "sit", "stand", "bike"]
USERS = list("abcdefghi")


def one(job):
    device, user, seconds, none = job
    rec = load(device, user)
    if rec is None:
        return device, user, None
    t, _, x, gt = rec
    order = np.argsort(t, kind="stable")
    t, gt = t[order], np.asarray(gt[order]).astype(str)
    w = EventTimeWindow(window_seconds=seconds, n_samples=round(50 * seconds), lateness=1e12, max_forward_jump=1e12)
    known = CLASSES + ["null"] if none else CLASSES
    codes = np.array([known.index(g) if g in known else -1 for g in np.unique(gt)])[np.unique(gt, return_inverse=True)[1]]
    X, y, end = [], [], []
    for o in w.add(t, x[order]):
        i, j = np.searchsorted(t, [o.end - w.window, o.end])
        c = codes[i:j]
        if len(c) and c[0] >= 0 and (c == c[0]).all():
            X.append(o.data), y.append(c[0]), end.append(o.end)
    return device, user, (np.asarray(X, np.float32), np.asarray(y, np.int64), np.asarray(end))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/processed/hhar_windows.npz")
    p.add_argument("--seconds", type=float, default=2.56)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--none", action="store_true", help="keep the time between activities, as class 6")
    a = p.parse_args()
    jobs = [(d, u, a.seconds, a.none) for d in PHONES + WATCHES for u in USERS]
    X, y, dev, usr, end = [], [], [], [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for d, u, r in ex.map(one, jobs):
            if r is None or not len(r[1]):
                print("skipped", d, u)
                continue
            X.append(r[0]), y.append(r[1]), end.append(r[2])
            dev += [d] * len(r[1])
            usr += [u] * len(r[1])
    X, y, dev, usr = np.concatenate(X), np.concatenate(y), np.array(dev), np.array(usr)
    np.savez(a.out, X=X.astype(np.float16), y=y, device=dev, user=usr, end=np.concatenate(end))
    print("windows", len(y), "phones", np.isin(dev, PHONES).sum())
    for u in USERS:
        print(u, {c: int(((y == i) & (usr == u)).sum()) for i, c in enumerate(CLASSES + ["none"] * a.none)})


if __name__ == "__main__":
    main()
