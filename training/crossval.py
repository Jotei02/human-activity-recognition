"""
Cross-validation on people and phone models the classifier has never seen.

    python -m training.crossval --model cnn --windows data/processed/hhar_windows.npz --out results/cnn.npz

In HHAR each person carried all the phones at once, so a split by device alone leaks: the same steps,
recorded by another phone, would be in the training data. Every fold therefore holds out three people AND
one phone model (3 x 3 = 9 folds):

    new_person         held-out people, phone models that were in training
    new_person_phone   held-out people on the held-out phone model
    watch              held-out people wearing a watch; training used phones only

`--model X --random-split` shows what a random split of windows would have claimed.
"""
import argparse
import time

import numpy as np

from training import models as M

GROUPS = [list("abc"), list("def"), list("ghi")]
PHONE_MODELS = ["nexus4", "s3", "s3mini"]


def phone_model(device):
    return np.array([d.rsplit("_", 1)[0] for d in device])


def fit_predict(name, X, y, tr, va, tests, seed):
    """{test name: calibrated probabilities}. `va` is one training person kept aside for early stopping."""
    if name in ("mlp", "xgb"):
        F = M.features(X)
        if name == "xgb":
            from xgboost import XGBClassifier
            w = len(tr) / (M.N_CLASSES * np.bincount(y[tr], minlength=M.N_CLASSES).clip(1))
            clf = XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.1, subsample=0.8, tree_method="hist",
                                early_stopping_rounds=20, eval_metric="mlogloss", random_state=seed)
            clf.fit(F[tr], y[tr], sample_weight=w[y[tr]], eval_set=[(F[va], y[va])], verbose=False)
            raw = lambda i: np.log(clf.predict_proba(F[i]) + 1e-9)          # noqa: E731
            T = M.temperature(raw(va), y[va])
            return {k: M.softmax(raw(i), T) for k, i in tests.items() if len(i)}
        X, net = F, M.mlp()
    else:
        net = M.CNNGRU() if name == "cnn_gru" else M.CNN()
    model, T = M.fit(net, X[tr], y[tr], X[va], y[va], rotate=name == "cnn_rot", seed=seed)
    return {k: M.softmax(M.logits(model, X[i]), T) for k, i in tests.items() if len(i)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["mlp", "xgb", "cnn", "cnn_rot", "cnn_gru"])
    p.add_argument("--windows", default="data/processed/hhar_windows.npz")
    p.add_argument("--out", required=True)
    p.add_argument("--random-split", action="store_true")
    p.add_argument("--every", type=int, default=1, help="use every n-th window (quick check)")
    a = p.parse_args()
    d = np.load(a.windows)
    X, y, dev, user = (d[k][::a.every] for k in ("X", "y", "device", "user"))
    X, pm = X.astype(np.float32), phone_model(dev)
    phone = np.isin(pm, PHONE_MODELS)
    out = {k: [] for k in ("fold", "test", "index", "prob")}

    def keep(fold, probs, tests):
        for k, pr in probs.items():
            out["fold"] += [fold] * len(pr)
            out["test"] += [k] * len(pr)
            out["index"].append(tests[k])
            out["prob"].append(pr.astype(np.float32))

    if a.random_split:
        idx = np.random.default_rng(0).permutation(np.flatnonzero(phone))
        n = len(idx) // 10
        tests = {"random_split": idx[:2 * n]}
        keep(0, fit_predict(a.model, X, y, idx[3 * n:], idx[2 * n:3 * n], tests, 0), tests)
    else:
        fold = 0
        for g, group in enumerate(GROUPS):
            val = GROUPS[(g + 1) % 3][0]
            held = np.isin(user, group)
            for m in PHONE_MODELS:
                t0, seen = time.time(), phone & (pm != m)
                tr, va = np.flatnonzero(seen & ~held & (user != val)), np.flatnonzero(seen & (user == val))
                tests = {"new_person": np.flatnonzero(seen & held),
                         "new_person_phone": np.flatnonzero(phone & held & (pm == m)),
                         "watch": np.flatnonzero(~phone & held)}
                assert not set(user[tr]) & set(user[tests["new_person_phone"]]) and m not in set(pm[tr])
                probs = fit_predict(a.model, X, y, tr, va, tests, fold)
                keep(fold, probs, tests)
                acc = {k: round(float((pr.argmax(1) == y[tests[k]]).mean()), 3) for k, pr in probs.items()}
                print(f"{a.model} fold {fold} people {''.join(group)} phone {m}: train {len(tr)} {acc} {time.time() - t0:.0f}s", flush=True)
                fold += 1
    np.savez_compressed(a.out, fold=np.array(out["fold"]), test=np.array(out["test"]), index=np.concatenate(out["index"]),
                        prob=np.concatenate(out["prob"]), y=y[np.concatenate(out["index"])],
                        user=user[np.concatenate(out["index"])], device=dev[np.concatenate(out["index"])])


if __name__ == "__main__":
    main()
