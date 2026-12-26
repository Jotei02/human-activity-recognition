"""
Which window size? Accuracy at the same moments, and the lag after a change of activity.

    python -m training.window_sizes --dir results/ --out docs/results/window_sizes

A moment counts only if every size has a window ending there, so long windows gain nothing by skipping the
seconds around a change. "x3" averages the last three answers, one second apart.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from training.summarise import interval, macro_f1
from training.switching import STEPS, delay

SIZES = ["1.28", "2.56", "5.12", "10.24"]
MODELS = ["xgb_rich_upright", "cnn", "cnn_upright"]


def moments(r, test):
    """{(fold, device, user, end): probabilities}, and the labels."""
    m = r["test"] == test
    keys = list(zip(r["fold"][m].tolist(), r["device"][m].tolist(), r["user"][m].tolist(), np.round(r["end"][m], 3).tolist()))
    return dict(zip(keys, r["prob"][m])), dict(zip(keys, r["y"][m].tolist()))


def average3(p):
    return {(f, d, u, e): np.mean([p[k] for k in ((f, d, u, e - i) for i in range(3)) if k in p], axis=0) for f, d, u, e in p}


def switch_average3(p):
    out = np.full_like(p, 1 / p.shape[2])                 # steps are 0.5 s, answers 1 s apart
    out[:, 4:] = (p[:, 4:] + p[:, 2:-2] + p[:, :-4]) / 3
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dir", required=True)
    a.add_argument("--out", required=True)
    a = a.parse_args()
    js, md = {}, []
    for model in MODELS:
        f1, lag, share = {}, {}, {}
        for seed in range(3):
            runs = {z: dict(np.load(Path(a.dir, f"{model}_w{z}_seed{seed}.npz"))) for z in SIZES}
            for test in ("new_person_phone", "turned"):
                P, Y = {}, {}
                for z in SIZES:
                    P[z], Y = moments(runs[z], test)
                    P[z + " x3"] = average3(P[z])
                common = sorted(set.intersection(*(set(p) for p in P.values())))
                js[f"{model}:{test}:moments"] = len(common)
                user, y = np.array([k[2] for k in common]), np.array([Y[k] for k in common])
                for v, p in P.items():
                    pred = np.array([p[k] for k in common]).argmax(1)
                    for u in np.unique(user):
                        f1.setdefault((test, v), {}).setdefault(str(u), []).append(macro_f1(y[user == u], pred[user == u]))
            for z in SIZES:
                r = runs[z]
                for v, p in ((z, r["switch_prob"]), (z + " x3", switch_average3(r["switch_prob"]))):
                    ok = p.argmax(2) == r["switch_to"][:, None]
                    lag.setdefault(v, []).append(delay(ok))
                    share.setdefault(v, []).append(ok.mean(0))
        md += [f"\n### {model}\n", "| window (s) | macro-F1 [95% CI] | minus 2.56 s | turned | median lag (s) | lag, 9 in 10 (s) | never settles in 10 s |", "|---|---|---|---|---|---|---|"]
        for v in [z + s for z in SIZES for s in ("", " x3")]:
            per = {t: {u: np.mean(x) for u, x in f1[(t, v)].items()} for t in ("new_person_phone", "turned")}
            base = {u: np.mean(x) for u, x in f1[("new_person_phone", "2.56")].items()}
            c, t = interval(list(per["new_person_phone"].values())), interval(list(per["turned"].values()))
            d = interval([per["new_person_phone"][u] - base[u] for u in base])
            w = int(sum(per["new_person_phone"][u] > base[u] for u in base))
            g = np.concatenate(lag[v])
            settled = g[np.isfinite(g)]
            js[f"{model}:{v}"] = {"macro_f1": c, "minus_2.56": d, "people_better": w, "turned": t,
                                  "lag_median_settled": float(np.median(settled)), "lag_p90_settled": float(np.percentile(settled, 90)),
                                  "never": float(np.mean(~np.isfinite(g))), "right_by_step": np.mean(share[v], 0).round(3).tolist()}
            diff = "–" if v == "2.56" else f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}], {w}/{len(base)}"
            md.append(f"| {v} | {c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}] | {diff} | {t[0]:.3f} | {np.median(settled):.1f} | {np.percentile(settled, 90):.1f} | {np.mean(~np.isfinite(g)):.0%} |")
    js["steps"] = STEPS.tolist()
    Path(a.out + ".json").write_text(json.dumps(js, indent=1))
    Path(a.out + ".md").write_text("\n".join(md).strip() + "\n")
    print("\n".join(md), "\n", {k: v for k, v in js.items() if "moments" in k})


if __name__ == "__main__":
    main()
