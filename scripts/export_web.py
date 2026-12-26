"""
Prepare the two data files the phone page needs (web/).

    python scripts/export_web.py                                       # the model
    python scripts/export_web.py --uci "data/raw/UCI HAR Dataset"      # and the sample recording

model.bin holds the same trees as model.onnx, in a form a few lines of JavaScript can read.
The recording is the first person in UCI HAR's test set, first 12 s of each activity the model knows, joined together.
The person and pieces were fixed before looking at the model's answers, and the model never trained on UCI HAR.
Needs onnx (in requirements.txt).
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LEAF = 255
UCI = {1: "walk", 2: "stairsup", 3: "stairsdown", 4: "sit", 5: "stand"}


def export_model(source, out):
    import onnx
    from onnx import helper
    raw = Path(source, "model.onnx").read_bytes()
    node, = onnx.load_from_string(raw).graph.node
    a = {x.name: helper.get_attribute_value(x) for x in node.attribute}
    tree, idx = np.array(a["nodes_treeids"]), np.array(a["nodes_nodeids"])
    leaf = np.array(a["nodes_modes"]) == b"LEAF"
    yes, no = np.array(a["nodes_truenodeids"]), np.array(a["nodes_falsenodeids"])
    value, feature = np.array(a["nodes_values"], np.float32), np.array(a["nodes_featureids"])
    roots = np.flatnonzero(idx == 0)
    k = len(a["classlabels_int64s"])
    # What the JavaScript relies on. Another training setup could break it, so stop instead of writing nonsense.
    assert set(np.array(a["nodes_modes"])[~leaf]) == {b"BRANCH_LT"} and a["post_transform"] == b"SOFTMAX"
    assert np.array_equal(idx, np.arange(len(idx)) - roots[tree]) and np.all(yes[~leaf] == idx[~leaf] + 1)
    assert feature.max() < LEAF and no.max() < 65536
    row = {(t, n): i for i, (t, n) in enumerate(zip(tree.tolist(), idx.tolist()))}
    at = np.array([row[q] for q in zip(a["class_treeids"], a["class_nodeids"])])
    assert np.array_equal(np.sort(at), np.flatnonzero(leaf)) and np.array_equal(np.array(a["class_ids"]), tree[at] % k)
    value[at] = np.array(a["class_weights"], np.float32)
    with open(Path(out, "model.bin"), "wb") as f:
        for v in (roots.astype("<u4"), value.astype("<f4"), np.where(leaf, 0, no).astype("<u2"),
                  np.where(leaf, LEAF, feature).astype("u1")):
            f.write(v.tobytes())
    meta = json.loads(Path(source, "model.json").read_text())
    Path(out, "model.json").write_text(json.dumps({
        "version": hashlib.sha256(raw).hexdigest()[:12], "labels": meta["labels"], "temperature": meta["temperature"],
        "uncertain_below": meta["uncertain_below"], "trees": len(roots), "nodes": len(idx), "base": list(a["base_values"])}) + "\n")


def export_sample(uci, out, seconds=12, scale=2048):
    from scripts.prepare_data import load_split
    X, y = load_split(uci, "test")
    who = np.loadtxt(Path(uci, "test", "subject_test.txt")).astype(int)
    person, parts, labels = who[0], [], []
    for c, name in UCI.items():
        i = np.flatnonzero((who == person) & (y == c))[0]
        n = -(-seconds * 50 // 64) - 1                          # windows overlap by half
        assert np.all(y[i:i + n] == c) and np.all(who[i:i + n] == person)
        for j in range(i, i + n - 1):
            assert np.allclose(X[j][64:], X[j + 1][:64], atol=1e-4), "not one continuous stretch"
        parts.append(np.concatenate([w[:64] for w in X[i:i + n]] + [X[i + n - 1][64:]])[:seconds * 50])
        assert len(parts[-1]) == seconds * 50
        labels.append(name)
    x = np.concatenate(parts)
    assert np.abs(x).max() * scale < 32767
    Path(out, "sample.bin").write_bytes(np.round(x * scale).astype("<i2").tobytes())
    Path(out, "sample.json").write_text(json.dumps({
        "source": "UCI HAR Dataset (Reyes-Ortiz et al., CC BY 4.0), test set, person %d" % person,
        "rate": 50, "scale": scale, "seconds_each": seconds, "labels": labels}) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="model/hhar")
    p.add_argument("--uci")
    p.add_argument("--out", default="web")
    p = p.parse_args()
    export_model(p.model, p.out)
    if p.uci:
        export_sample(p.uci, p.out)
