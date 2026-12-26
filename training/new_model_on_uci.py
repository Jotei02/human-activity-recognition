"""
The model that ships, on a dataset it was never trained on: UCI HAR (other people, another phone, recorded in a lab).

    python -m training.new_model_on_uci --out docs/results/new_model_on_uci.json

All 30 UCI people, since none of them were used in training. "Laying" is left out because the model has no such
class; a "bike" answer counts as wrong.
"""
import argparse
import json

import numpy as np

from scripts.prepare_data import load_split
from training.summarise import interval, macro_f1
from utils.predictor import ActivityModel

UCI = ["walk", "stairsup", "stairsdown", "sit", "stand"]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--uci", default="data/raw/UCI HAR Dataset")
    a.add_argument("--model", default="model/hhar")
    a.add_argument("--out", required=True)
    a = a.parse_args()
    parts = [load_split(a.uci, s) for s in ("train", "test")]
    who = np.concatenate([np.loadtxt(f"{a.uci}/{s}/subject_{s}.txt").astype(int) for s in ("train", "test")])
    X, y = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]) - 1
    k = y < 5
    X, y, who = X[k], y[k], who[k]
    model = ActivityModel(a.model)
    assert model.labels[:5] == UCI
    prob = model.probabilities(X)
    p = prob.argmax(1)
    sure = prob.max(1) >= model.uncertain_below
    out = {"people": len(np.unique(who)), "windows": len(y),
           "macro_f1": interval([macro_f1(y[who == u], p[who == u]) for u in np.unique(who)]), "accuracy": float((p == y).mean()),
           "f1_by_activity": {c: float(2 * ((p == i) & (y == i)).sum() / ((p == i).sum() + (y == i).sum())) for i, c in enumerate(UCI)},
           "share_uncertain": float((~sure).mean()), "accuracy_when_certain": float((p == y)[sure].mean()),
           "answers_given": {c: {m: int(((y == i) & (p == j)).sum()) for j, m in enumerate(model.labels)} for i, c in enumerate(UCI)}}
    moving = np.isin(y, (0, 1, 2))
    out["moving_or_still_accuracy"] = float((np.isin(p, (0, 1, 2, 5)) == moving).mean())
    open(a.out, "w").write(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
