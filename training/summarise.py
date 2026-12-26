"""
Tables from the cross-validation results.

    python -m training.summarise --dir results/ --out docs/results/models

Scores are computed per person and averaged, so nobody counts more for having more windows. Intervals
resample the nine people (10,000 times): windows from one person are not independent. Differences are
paired by person.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from training.windows import CLASSES

MODELS = ["mlp", "xgb", "xgb_rich", "xgb_rich_upright", "cnn", "cnn_rot", "cnn_gru", "cnn_upright"]
TESTS = ["new_person", "new_person_phone", "turned", "watch"]
KEEP = 0.8          # share of windows answered when the least certain ones are held back


def macro_f1(y, p):
    """Mean F1 over the classes present in y."""
    f = []
    for c in np.unique(y):
        tp = ((p == c) & (y == c)).sum()
        f.append(2 * tp / ((p == c).sum() + (y == c).sum()))
    return float(np.mean(f))


def ece(prob, y, bins=15):
    """Average gap between stated confidence and actual accuracy."""
    conf, ok = prob.max(1), prob.argmax(1) == y
    b = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(conf[b == i].mean() - ok[b == i].mean()) * (b == i).mean() for i in np.unique(b)))


def load(folder, model):
    """All seeds of one model, as extra folds."""
    runs = [dict(np.load(f)) for f in sorted(Path(folder).glob(f"{model}_seed*.npz"))]
    for i, r in enumerate(runs):
        r["fold"] = r["fold"] + 100 * i
    return {k: np.concatenate([r[k] for r in runs]) for k in runs[0]} if runs else None


def per_person(d, test):
    """{person: scores}. A person is tested in several folds and seeds; these are averaged."""
    out = {}
    for u in np.unique(d["user"]):
        rows = []
        for f in np.unique(d["fold"]):
            m = (d["test"] == test) & (d["user"] == u) & (d["fold"] == f)
            if not m.any():
                continue
            y, pr = d["y"][m], d["prob"][m]
            p, conf = pr.argmax(1), pr.max(1)
            sure = np.argsort(-conf)[:max(1, int(KEEP * len(y)))]
            rows.append([macro_f1(y, p), (p == y).mean(), ece(pr, y), (p == y)[sure].mean()])
        if rows:
            out[str(u)] = np.mean(rows, axis=0)
    return out


def interval(v, n=10000):
    v = np.asarray(v)
    m = v[np.random.default_rng(0).integers(0, len(v), (n, len(v)))].mean(1)
    return [float(v.mean()), *map(float, np.percentile(m, [2.5, 97.5]))]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dir", required=True)
    a.add_argument("--out", required=True)
    a = a.parse_args()
    d = {m: r for m in MODELS if (r := load(a.dir, m))}
    res = {t: {m: per_person(d[m], t) for m in d} for t in TESTS}
    js, md = {"tests": {}, "differences": {}, "per_class_f1": {}, "random_split": {}}, []
    names = ["macro_f1", "accuracy", "ece", f"accuracy_top_{int(KEEP * 100)}"]
    for t in TESTS:
        js["tests"][t] = {m: {k: interval([v[i] for v in r.values()]) for i, k in enumerate(names)} | {"people": len(r)}
                          for m, r in res[t].items()}
        md += [f"\n### {t}\n", f"| model | macro-F1 [95% CI] | accuracy | calibration error | accuracy on the surest {KEEP:.0%} |", "|---|---|---|---|---|"]
        for m, s in js["tests"][t].items():
            f = s["macro_f1"]
            md.append(f"| {m} | {f[0]:.3f} [{f[1]:.3f}, {f[2]:.3f}] | {s['accuracy'][0]:.3f} | {s['ece'][0]:.3f} | {s[names[3]][0]:.3f} |")
        md += [f"\nMacro-F1 differences on {t}, paired by person:\n", "| pair | difference [95% CI] | people better |", "|---|---|---|"]
        for i, m in enumerate(d):
            for n in list(d)[:i]:
                diff = [res[t][m][u][0] - res[t][n][u][0] for u in res[t][m]]
                c = interval(diff)
                js["differences"][f"{t}:{m}-{n}"] = c
                md.append(f"| {m} − {n} | {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}] | {sum(x > 0 for x in diff)}/{len(diff)} |")
    md += ["\n### F1 by activity (new_person_phone, all windows pooled)\n", "| model | " + " | ".join(CLASSES) + " |", "|---" * 7 + "|"]
    for m in d:
        k = d[m]["test"] == "new_person_phone"
        y, p = d[m]["y"][k], d[m]["prob"][k].argmax(1)
        f = [2 * ((p == c) & (y == c)).sum() / max(1, (p == c).sum() + (y == c).sum()) for c in range(6)]
        js["per_class_f1"][m] = dict(zip(CLASSES, map(float, f)))
        md.append(f"| {m} | " + " | ".join(f"{x:.3f}" for x in f) + " |")
    md += ["\n### What a random split would have claimed\n", "| model | random split of windows, macro-F1 | new person and new phone |", "|---|---|---|"]
    for m in d:
        r = np.load(Path(a.dir, f"{m}_random.npz"))
        js["random_split"][m] = macro_f1(r["y"], r["prob"].argmax(1))
        md.append(f"| {m} | {js['random_split'][m]:.3f} | {js['tests']['new_person_phone'][m]['macro_f1'][0]:.3f} |")
    Path(a.out + ".json").write_text(json.dumps(js, indent=1))
    Path(a.out + ".md").write_text("\n".join(md).strip() + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
