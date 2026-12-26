"""
Can the model say "none of these"? HHAR marks the time between activities ("null"): standing up, turning round,
handling the phone. The shipped model never saw it, and must call it one of the six activities.

    python -m training.windows --none --out windows_none.npz
    python -m training.none_of_these fit --windows windows_none.npz --seed 0 --out seed0.npz
    python -m training.none_of_these report seed*.npz --out docs/results/none_of_these.json

Same folds as crossval.py: always people AND a phone model that were not in training. Three versions:

    six    the current recipe: six activities, trained without the time in between
    seven  the same, with "none" as a seventh class
    gate   `six`, plus a second model that only decides activity or none

Compared as the service answers: averaged over 3 s, and "sure" above a threshold. Each version gets its own threshold, set so
that it is sure about the same share (80%) of the real activities. Otherwise a version could look careful by never being sure.

The rule, fixed before the first run: replace the model only if wrong "sure" answers during "none" at least halve, and
macro-F1 on the six activities falls by at most 0.02. "None" given for a real activity counts as a mistake.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from training.summarise import interval, macro_f1
from training.windows import CLASSES

NONE, SURE = len(CLASSES), 0.8
VERSIONS = ["six", "seven", "gate"]


def fit(a):
    from xgboost import XGBClassifier
    from replay.hhar import PHONES
    from training import models as M
    from training.crossval import GROUPS, PHONE_MODELS, phone_model
    from utils.rich_features import rich
    d = np.load(a.windows)
    m = np.isin(d["device"], PHONES)
    X, y, dev, user, end = (d[k][m][::a.every] for k in ("X", "y", "device", "user", "end"))
    F, pm = rich(X, upright_only=True), phone_model(dev)

    def train(tr, va, target, seed):
        """Early stopping and calibration on one training person kept aside, as in crossval.py."""
        t, k = target[tr], int(target.max()) + 1
        w = (len(t) / (k * np.bincount(t, minlength=k).clip(1)))[t]
        clf = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.1, subsample=0.8, tree_method="hist",
                            early_stopping_rounds=20, eval_metric="mlogloss" if k > 2 else "logloss", random_state=seed)
        clf.fit(F[tr], t, sample_weight=w, eval_set=[(F[va], target[va])], verbose=False)
        raw = lambda f: np.log(clf.predict_proba(f) + 1e-9)             # noqa: E731
        T = M.temperature(raw(F[va]), target[va])
        return lambda te: M.softmax(raw(F[te]), T)

    out, fold = {k: [] for k in ("index", *VERSIONS)}, 0
    for g, group in enumerate(GROUPS):
        val, held = GROUPS[(g + 1) % 3][0], np.isin(user, group)
        for p in PHONE_MODELS:
            tr, va = np.flatnonzero((pm != p) & ~held & (user != val)), np.flatnonzero((pm != p) & (user == val))
            te = np.flatnonzero((pm == p) & held)
            assert not set(user[tr]) & set(user[te]) and p not in set(pm[tr]) and val not in set(user[tr])
            s, real = fold + 100 * a.seed, y < NONE
            six = train(tr[real[tr]], va[real[va]], np.where(real, y, 0), s)(te)
            seven, none = train(tr, va, y, s)(te), train(tr, va, (~real).astype(int), s)(te)[:, 1:]
            out["index"].append(te)
            out["six"].append(np.hstack([six[:, :NONE], np.zeros((len(te), 1))]))
            out["seven"].append(seven)
            out["gate"].append(np.hstack([six[:, :NONE] * (1 - none), none]))
            print("fold", fold, {k: round(float((out[k][-1].argmax(1) == y[te]).mean()), 3) for k in VERSIONS}, flush=True)
            fold += 1
    i = np.concatenate(out["index"])
    np.savez_compressed(a.out, y=y[i], user=user[i], device=dev[i], end=end[i],
                        **{k: np.concatenate(out[k]).astype(np.float32) for k in VERSIONS})


def score(version, prob, y, user, key, end):
    from training.final import average3
    p = average3(prob, key, end)
    real, best = y < NONE, p[:, :NONE].argmax(1)
    none = p[:, NONE] > (0.5 if version == "gate" else p[:, :NONE].max(1))
    shown, conf = np.where(none, NONE, best), p[:, :NONE].max(1)
    # Sure = an activity (not "none") above the threshold that leaves this version sure about 80% of real activities.
    level = np.where(shown < NONE, conf, 0)
    sure = level >= max(np.quantile(level[real], 1 - SURE), 1e-9)
    per = lambda f, where: [float(f(where & (user == u))) for u in np.unique(user) if (where & (user == u)).any()]  # noqa: E731
    return {"macro_f1_six_activities": per(lambda w: macro_f1(y[w], shown[w]), real),
            "real_activity_called_none": per(lambda w: (shown[w] == NONE).mean(), real),
            "none_recognised": per(lambda w: (shown[w] == NONE).mean(), ~real),
            "none_called_an_activity_and_sure": per(lambda w: sure[w].mean(), ~real),
            "none_called_bike_and_sure": per(lambda w: (sure[w] & (shown[w] == CLASSES.index("bike"))).mean(), ~real),
            "sure_and_right_on_activities": per(lambda w: (shown[w] == y[w])[sure[w]].mean(), real),
            "sure_share_of_activities": per(lambda w: sure[w].mean(), real)}


def report(a):
    runs = [dict(np.load(f)) for f in a.files]
    res = {}
    for v in VERSIONS:
        s = [score(v, r[v], r["y"], r["user"], list(zip(r["device"].tolist(), r["user"].tolist())), r["end"]) for r in runs]
        res[v] = {k: np.mean([x[k] for x in s], axis=0) for k in s[0]}                # per person, averaged over seeds
    out = {"windows": {"activity": int((runs[0]["y"] < NONE).sum()), "none": int((runs[0]["y"] == NONE).sum())}, "seeds": len(runs),
           "versions": {v: {k: [round(x, 3) for x in interval(q)] for k, q in r.items()} for v, r in res.items()}, "against_six": {}}
    for v in VERSIONS[1:]:
        f1, wrong = "macro_f1_six_activities", "none_called_an_activity_and_sure"
        out["against_six"][v] = {"macro_f1_change": [round(x, 3) for x in interval(res[v][f1] - res["six"][f1])],
                                 "wrong_sure_change": [round(x, 3) for x in interval(res[v][wrong] - res["six"][wrong])],
                                 "passes_the_rule": bool(res[v][wrong].mean() <= res["six"][wrong].mean() / 2
                                                         and res[v][f1].mean() >= res["six"][f1].mean() - 0.02)}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    q = p.add_subparsers(dest="what", required=True)
    f = q.add_parser("fit")
    f.add_argument("--windows", required=True)
    f.add_argument("--seed", type=int, default=0)
    f.add_argument("--every", type=int, default=1, help="use every n-th window (quick check)")
    f.add_argument("--out", required=True)
    r = q.add_parser("report")
    r.add_argument("files", nargs="+")
    r.add_argument("--out", required=True)
    a = p.parse_args()
    fit(a) if a.what == "fit" else report(a)
