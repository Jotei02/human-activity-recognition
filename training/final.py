"""
Train the model that ships: XGBoost on the 159 features that ignore the phone's angle.

    python -m training.final --windows data/processed/hhar_windows.npz --out model/hhar

1. The nine folds of crossval.py give the number of trees and the calibration temperature (medians over folds).
2. That fixed recipe is scored on the same folds, so the reported numbers belong to it. The number of
   trees comes from those folds too, which makes them very slightly optimistic.
3. The last three answers are averaged. The "uncertain" threshold is where 20% of those are held back.
4. The final model is trained on all nine people and all three phone models, so no HHAR data is left to test it.

Writes model.onnx and model.json (labels, temperature, threshold, scores).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from replay.hhar import PHONES
from training import models as M
from training.crossval import GROUPS, PHONE_MODELS, phone_model
from training.summarise import interval, macro_f1
from training.windows import CLASSES
from utils.rich_features import rich

HOLD_BACK = 0.2


def booster(trees, seed=0, **kw):
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=trees, max_depth=5, learning_rate=0.1, subsample=0.8, tree_method="hist",
                         eval_metric="mlogloss", random_state=seed, **kw)


def weights(y):
    return (len(y) / (M.N_CLASSES * np.bincount(y, minlength=M.N_CLASSES).clip(1)))[y]


def logp(clf, F):
    return np.log(clf.predict_proba(F) + 1e-9)


def average3(prob, key, end):
    """Mean of the answers at end, end - 1 s and end - 2 s from the same recording, where they exist."""
    at = {(k, round(e, 3)): i for i, (k, e) in enumerate(zip(key, end.tolist()))}
    return np.stack([np.mean([prob[at[q]] for q in ((k, round(e - b, 3)) for b in range(3)) if q in at], axis=0)
                     for k, e in zip(key, end.tolist())])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--windows", default="data/processed/hhar_windows.npz")
    a.add_argument("--out", default="model/hhar")
    a.add_argument("--every", type=int, default=1, help="use every n-th window (quick check)")
    a = a.parse_args()
    d = np.load(a.windows)
    m = np.isin(d["device"], PHONES)
    X, y, dev, user, end = (d[k][m][::a.every] for k in ("X", "y", "device", "user", "end"))
    F, pm = rich(X, upright_only=True), phone_model(dev)

    folds, trees, temps = [], [], []
    for g, group in enumerate(GROUPS):
        val = GROUPS[(g + 1) % 3][0]
        for p in PHONE_MODELS:
            held = np.isin(user, group)
            tr = np.flatnonzero((pm != p) & ~held & (user != val))
            va = np.flatnonzero((pm != p) & (user == val))
            clf = booster(400, len(folds), early_stopping_rounds=20)
            clf.fit(F[tr], y[tr], sample_weight=weights(y[tr]), eval_set=[(F[va], y[va])], verbose=False)
            trees.append(clf.best_iteration + 1)
            temps.append(M.temperature(logp(clf, F[va]), y[va]))
            folds.append((np.flatnonzero((pm != p) & ~held), np.flatnonzero((pm == p) & held)))
    n, T = int(np.median(trees)), float(np.median(temps))
    print("trees", trees, "->", n, "| temperature", np.round(temps, 2), "->", round(T, 3), flush=True)

    prob = np.zeros((len(y), M.N_CLASSES))
    for i, (tr, te) in enumerate(folds):
        assert not set(user[tr]) & set(user[te]) and not set(pm[tr]) & set(pm[te])
        prob[te] = M.softmax(logp(booster(n, i).fit(F[tr], y[tr], sample_weight=weights(y[tr])), F[te]), T)
    smooth = average3(prob, list(zip(dev.tolist(), user.tolist())), end)
    threshold = float(np.quantile(smooth.max(1), HOLD_BACK))
    sure = smooth.max(1) >= threshold
    people = lambda pr: interval([macro_f1(y[user == u], pr[user == u].argmax(1)) for u in np.unique(user)])  # noqa: E731
    right = smooth.argmax(1) == y
    scores = {"new_person_and_phone_macro_f1": people(prob), "averaged_macro_f1": people(smooth),
              "averaged_accuracy": float(right.mean()), "accuracy_when_certain": float(right[sure].mean()),
              "accuracy_when_uncertain": float(right[~sure].mean()), "share_uncertain": float((~sure).mean()),
              "averaged_f1_by_activity": {c: float(2 * (right & (y == i)).sum() / ((smooth.argmax(1) == i).sum() + (y == i).sum()))
                                          for i, c in enumerate(CLASSES)}}
    print(json.dumps(scores, indent=1), flush=True)

    clf = booster(n).fit(F, y, sample_weight=weights(y))
    from onnxmltools import convert_xgboost
    from onnxmltools.convert.common.data_types import FloatTensorType
    net = convert_xgboost(clf, initial_types=[("features", FloatTensorType([None, F.shape[1]]))], target_opset=15)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.onnx").write_bytes(net.SerializeToString())
    import onnxruntime as ort
    s = ort.InferenceSession(str(out / "model.onnx"), providers=["CPUExecutionProvider"])
    got = s.run(["probabilities"], {"features": F})[0]
    gap = float(np.abs(got - clf.predict_proba(F)).max())
    print("largest difference between XGBoost and ONNX probabilities:", gap)
    assert gap < 1e-4
    (out / "model.json").write_text(json.dumps({
        "labels": CLASSES, "temperature": T, "uncertain_below": threshold, "trees": n, "features": F.shape[1],
        "window_seconds": 2.56, "samples": 128, "trained_on": f"HHAR phones, {len(np.unique(user))} people, {len(y)} windows",
        "trained_at": time.strftime("%Y-%m-%d"), "scores": scores}, indent=1) + "\n")
    print("saved", out, (out / "model.onnx").stat().st_size, "bytes")


if __name__ == "__main__":
    main()
