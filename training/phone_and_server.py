"""
Design D: the phone answers, and asks a server only when it is unsure. Is the server's answer better?

    python -m training.phone_and_server --dir cv_results/ --sizes size_results/ --out docs/results/phone_and_server.json

Reads the saved predictions of crossval.py (always people AND a phone model that were not in training, three seeds); trains
nothing. The phone runs the shipped recipe and averages three answers. Its least certain 20% of answers go to a server model,
which gets the same three windows (4.56 s of raw data) and the phone's own probabilities.

The rule, fixed before the first run. Design D is worth building only if, sending at most 20% of answers:
  1. macro-F1 rises by at least 0.02, and the 95% interval over people stays above zero;
  2. it is not worse than the phone alone when every window is turned to a random angle;
  3. it beats the rival that needs no server: the phone looking back over 10.24 s when it is unsure.
The server model is picked for each person by the scores of the other eight, so the pick does not flatter the result.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from training.summarise import interval, macro_f1

PHONE, SHARE, SEEDS = "xgb_rich_upright", 0.2, 3
SERVERS = {"cnn": ["cnn"],
           "all features": ["xgb_rich"],
           "phone model + cnn": [PHONE, "cnn"],
           "three that ignore the angle": [PHONE, "cnn_upright", "cnn_rot"],
           "all six": [PHONE, "xgb_rich", "cnn", "cnn_rot", "cnn_gru", "cnn_upright"]}


def triples(rec, end):
    """For each answer, the rows of the answers at end, end - 1 s and end - 2 s (its own row where one is missing)."""
    at = {(r, round(e, 3)): i for i, (r, e) in enumerate(zip(rec, end))}
    return np.array([[at.get((r, round(e - b, 3)), -1) for b in range(3)] for r, e in zip(rec, end)])


def average(prob, idx):
    have = (idx >= 0)[..., None]
    return (prob[idx] * have).sum(1) / have.sum(1)


def seconds(rec, end, length):
    """Seconds of recording covered by the last `length` seconds before each answer, counting overlaps once."""
    total = 0.0
    for r in np.unique(rec):
        e = np.sort(end[rec == r])
        total += length + np.minimum(np.diff(e), length).sum() if len(e) else 0
    return float(total)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    p.add_argument("--sizes", required=True)
    p.add_argument("--windows", default="data/processed/hhar_windows.npz")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    models = sorted({m for v in SERVERS.values() for m in v})
    base = np.load(Path(a.dir, f"{PHONE}_seed0.npz"))
    worn, turned = (np.flatnonzero(base["test"] == t) for t in ("new_person_phone", "turned"))
    y, user, end = base["y"][worn], base["user"][worn], np.load(a.windows)["end"][base["index"][worn]].astype(float)
    rec = np.array([f"{d}/{u}" for d, u in zip(base["device"][worn], user)])
    assert (base["index"][worn] == base["index"][turned]).all() and len(np.unique(base["index"][worn])) == len(worn)
    idx, people = triples(rec.tolist(), end.tolist()), np.unique(user)
    per = lambda pred, on=slice(None): np.array([macro_f1(y[on][user[on] == u], pred[user[on] == u]) for u in people])   # noqa: E731

    score, info, long = {}, [], []
    for s in range(SEEDS):
        P = {}
        for m in models:
            r = np.load(Path(a.dir, f"{m}_seed{s}.npz"))
            assert (r["index"] == base["index"]).all() and (r["test"] == base["test"]).all()
            P[m] = {"worn": average(r["prob"][worn], idx), "turned": average(r["prob"][turned], idx)}
        for view in ("worn", "turned"):
            phone = P[PHONE][view]
            order = np.argsort(phone.max(1), kind="stable")
            score.setdefault(("phone", view), []).append(per(phone.argmax(1)))
            for name, members in SERVERS.items():
                server = np.mean([P[m][view] for m in members], axis=0).argmax(1)
                for share in (0.1, SHARE, 0.4, 1.0):
                    pred, ask = phone.argmax(1), order[:round(share * len(y))]
                    pred[ask] = server[ask]
                    score.setdefault((name, view, share), []).append(per(pred))
                    if view == "worn" and share == SHARE:
                        info.append((name, (server[ask] == y[ask]).mean(), (phone.argmax(1)[ask] == y[ask]).mean()))
        # What the phone must send, and the rival: a 10.24 s model on the phone, on the answers where 10.24 s of data exist.
        phone = P[PHONE]["worn"]
        ask = np.argsort(phone.max(1), kind="stable")[:round(SHARE * len(y))]
        info.append(("seconds sent", seconds(rec[ask], end[ask], 4.56) / seconds(rec, end, 2.56), None))
        r = np.load(Path(a.sizes, f"{PHONE}_w10.24_seed{s}.npz"))
        k = np.flatnonzero(r["test"] == "new_person_phone")
        at = {(f"{d}/{u}", round(e, 3)): i for d, u, e, i in zip(r["device"][k], r["user"][k], r["end"][k].astype(float), k)}
        row = np.array([at.get((q, round(e, 3)), -1) for q, e in zip(rec, end)])
        on = np.flatnonzero(row >= 0)
        assert (r["y"][row[on]] == y[on]).all()
        unsure = np.isin(on, ask)
        rival = np.where(unsure, r["prob"][row[on]].argmax(1), phone[on].argmax(1))
        got = {"phone": per(phone[on].argmax(1), on), "phone looks back 10.24 s": per(rival, on)}
        for name, members in SERVERS.items():
            server = np.mean([P[m]["worn"] for m in members], axis=0).argmax(1)[on]
            got[name] = per(np.where(unsure, server, phone[on].argmax(1)), on)
        long.append(got | {"n": len(on), "unsure": float(unsure.mean())})

    score = {k: np.mean(v, axis=0) for k, v in score.items()}
    same = {k: np.mean([g[k] for g in long], axis=0) for k in long[0] if k not in ("n", "unsure")}
    # Pick the server model for each person from the other eight.
    gain = {n: score[n, "worn", SHARE] - score["phone", "worn"] for n in SERVERS}
    picks = [max(SERVERS, key=lambda n: np.delete(gain[n], i).mean()) for i in range(len(people))]
    pick = lambda table: np.array([table(n)[i] for i, n in enumerate(picks)])                                            # noqa: E731
    r3 = lambda v: [round(x, 3) for x in interval(v)]                                                                    # noqa: E731
    d_worn = pick(lambda n: gain[n])
    d_turned = pick(lambda n: score[n, "turned", SHARE]) - score["phone", "turned"]
    d_rival = pick(lambda n: same[n]) - same["phone looks back 10.24 s"]
    out = {"answers": len(y), "seeds": SEEDS, "phone_alone": {v: r3(score["phone", v]) for v in ("worn", "turned")},
           "servers": {n: {"gain_by_share_sent": {str(q): r3(score[n, "worn", q] - score["phone", "worn"]) for q in (0.1, SHARE, 0.4, 1.0)},
                           "gain_when_turned": r3(score[n, "turned", SHARE] - score["phone", "turned"]),
                           "right_on_unsure": round(float(np.mean([i[1] for i in info if i[0] == n])), 3)} for n in SERVERS},
           "phone_right_on_unsure": round(float(np.mean([i[2] for i in info if i[2] is not None])), 3),
           "share_of_raw_data_sent": round(float(np.mean([i[1] for i in info if i[0] == "seconds sent"])), 3),
           "where_10_s_exist": {"answers": long[0]["n"], "unsure": round(float(np.mean([g["unsure"] for g in long])), 3),
                                **{k: r3(v) for k, v in same.items()},
                                "gain_of_looking_back": r3(same["phone looks back 10.24 s"] - same["phone"])},
           "picked_without_own_scores": {"models": dict(zip(people.tolist(), picks)), "gain": r3(d_worn),
                                         "gain_when_turned": r3(d_turned), "against_looking_back": r3(d_rival)}}
    c = interval(d_worn)
    out["rule"] = {"1_gain": bool(c[0] >= 0.02 and c[1] > 0), "2_turned": bool(d_turned.mean() >= 0), "3_beats_looking_back": bool(d_rival.mean() > 0)}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
