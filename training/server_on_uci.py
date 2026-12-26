"""
Design D on a dataset none of its models were trained on: UCI HAR (30 other people, another phone, another wearing position).

    python -m training.server_on_uci --server model/server --out docs/results/phone_and_server_uci.json

The rule, fixed before the models were trained: asking the server when the phone is unsure must not give a lower macro-F1 than
the phone alone. Single windows, not averages, for both. "Laying" is left out; a "bike" answer counts as wrong.
"""
import argparse
import json

import numpy as np

from scripts.prepare_data import load_split
from training.summarise import interval, macro_f1
from utils.predictor import ActivityModel
from utils.server_model import ServerModel


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--uci", default="data/raw/UCI HAR Dataset")
    a.add_argument("--server", default="model/server")
    a.add_argument("--out", required=True)
    a = a.parse_args()
    parts = [load_split(a.uci, s) for s in ("train", "test")]
    who = np.concatenate([np.loadtxt(f"{a.uci}/{s}/subject_{s}.txt").astype(int) for s in ("train", "test")])
    X, y = np.concatenate([p[0] for p in parts]).astype(np.float32), np.concatenate([p[1] for p in parts]) - 1
    k = y < 5
    X, y, who = X[k], y[k], who[k]
    phone, server = ActivityModel(), ServerModel(a.server)
    p = phone.probabilities(X)
    each = server.each(X)
    group = np.mean([p, *each.values()], axis=0)
    ask = p.max(1) < phone.uncertain_below
    per = lambda pred: np.array([macro_f1(y[who == u], pred[who == u]) for u in np.unique(who)])       # noqa: E731
    mixed = lambda q: np.where(ask, q.argmax(1), p.argmax(1))                                          # noqa: E731
    r3 = lambda v: [round(x, 3) for x in interval(v)]                                                  # noqa: E731
    base = per(p.argmax(1))
    out = {"people": len(np.unique(who)), "windows": len(y), "share_asked": round(float(ask.mean()), 3),
           "phone_alone": r3(base), "phone_and_server": r3(per(mixed(group))), "gain": r3(per(mixed(group)) - base),
           "people_better": int((per(mixed(group)) > base).sum()), "server_for_everything": r3(per(group.argmax(1))),
           "right_on_unsure": {"phone": round(float((p.argmax(1) == y)[ask].mean()), 3), "server": round(float((group.argmax(1) == y)[ask].mean()), 3)},
           "each_model_for_everything": {n: r3(per(q.argmax(1))) for n, q in each.items()}}
    out["not_worse"] = bool(out["gain"][0] >= 0)
    open(a.out, "w").write(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
