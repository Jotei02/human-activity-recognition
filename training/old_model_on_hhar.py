"""
How does the model this service ships today (trained on UCI HAR) do on HHAR's phones?

    python -m training.old_model_on_hhar --out docs/results/old_model_on_hhar.json

Shared activities only: no biking windows, and "laying" counts as wrong because nobody lay down.
The second run turns HHAR's axes by the best of the 24 right-angle rotations, chosen with the labels.
That is not a usable method; it bounds how much of the drop is only the angle of the phone.
"""
import argparse
import itertools
import json

import joblib
import numpy as np
import onnxruntime as ort

from replay.hhar import PHONES
from training.models import features
from training.summarise import interval, macro_f1

NAMES = ["walk", "stairsup", "stairsdown", "sit", "stand"]


def rotations():
    for p in itertools.permutations(range(3)):
        for s in itertools.product([1, -1], repeat=3):
            R = np.zeros((3, 3), np.float32)
            R[range(3), p] = s
            if np.linalg.det(R) > 0:
                yield R


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--windows", default="data/processed/hhar_windows.npz")
    a.add_argument("--out", required=True)
    a = a.parse_args()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    net = ort.InferenceSession("model/mlp_model.onnx", opts, providers=["CPUExecutionProvider"])
    scaler = joblib.load("model/scaler.pkl")

    def predict(F):
        return net.run(None, {net.get_inputs()[0].name: scaler.transform(F).astype(np.float32)})[0].argmax(1)

    Xu, yu = np.load("data/processed/X_test.npy"), np.load("data/processed/y_test.npy") - 1
    k = yu < 5
    d = np.load(a.windows)
    m = np.isin(d["device"], PHONES) & (d["y"] < 5)
    X, y, user = d["X"][m].astype(np.float32), d["y"][m], d["user"][m]
    people = lambda p: interval([macro_f1(y[user == u], p[user == u]) for u in np.unique(user)])   # noqa: E731
    p = predict(features(X))
    turned = [(R, predict(features(np.concatenate([X[..., :3] @ R, X[..., 3:] @ R], -1)))) for R in rotations()]
    R, best = max(turned, key=lambda t: macro_f1(y, t[1]))
    out = {"uci_test_macro_f1_5_classes": macro_f1(yu[k], predict(Xu)[k]),
           "hhar_macro_f1": people(p), "hhar_accuracy": float((p == y).mean()),
           "hhar_macro_f1_best_right_angle_turn": people(best), "best_turn": R.tolist(),
           "windows": len(y),
           "mean_acceleration_g": {"uci_test": Xu[k][:, :3].mean(0).tolist(), "hhar": X[..., :3].mean((0, 1)).tolist()},
           "answers_given": {n: {c: int(((y == i) & (p == j)).sum()) for j, c in enumerate(NAMES + ["laying"])}
                             for i, n in enumerate(NAMES)}}
    open(a.out, "w").write(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
