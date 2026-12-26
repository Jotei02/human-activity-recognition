"""
The server's models for design D: the five in "all six" that the phone does not already run.

    python -m training.server_models --windows data/processed/hhar_windows.npz --out model/server

Same recipes as crossval.py, trained on all HHAR phones and eight people. The ninth (person a, chosen in advance) decides when
to stop training and sets the temperature. No HHAR data is left to test them; training/server_on_uci.py does that on UCI HAR.
Each file takes its input (raw windows, upright windows or features) and gives calibrated probabilities.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from replay.hhar import PHONES
from training import models as M
from training.final import booster, logp, weights
from utils.rich_features import rich, upright

VALIDATION = "a"
NETS = {"cnn": M.CNN, "cnn_rot": M.CNN, "cnn_gru": M.CNNGRU, "cnn_upright": lambda: M.CNN(channels=4)}


class Calibrated(torch.nn.Module):
    def __init__(self, net, T):
        super().__init__()
        self.net, self.T = net, T

    def forward(self, x):
        return torch.softmax(self.net(x) / self.T, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--windows", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--only", choices=[*NETS, "xgb_rich"], help="train one model")
    p.add_argument("--every", type=int, default=1, help="use every n-th window (quick check)")
    a = p.parse_args()
    import onnxruntime as ort
    d = np.load(a.windows)
    m = np.isin(d["device"], PHONES)
    X, y, user = (d[k][m][::a.every] for k in ("X", "y", "user"))
    X = X.astype(np.float32)
    va, tr = np.flatnonzero(user == VALIDATION), np.flatnonzero(user != VALIDATION)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in [a.only] if a.only else [*NETS, "xgb_rich"]:
        path = out / f"{name}.onnx"
        if name == "xgb_rich":
            from onnxmltools import convert_xgboost
            from onnxmltools.convert.common.data_types import FloatTensorType
            V = rich(X)
            clf = booster(400, 0, early_stopping_rounds=20)
            clf.fit(V[tr], y[tr], sample_weight=weights(y[tr]), eval_set=[(V[va], y[va])], verbose=False)
            T, trees = M.temperature(logp(clf, V[va]), y[va]), clf.best_iteration + 1
            clf = booster(trees).fit(V[tr], y[tr], sample_weight=weights(y[tr]))          # exactly the trees that are kept
            path.write_bytes(convert_xgboost(clf, initial_types=[("x", FloatTensorType([None, V.shape[1]]))], target_opset=15).SerializeToString())
            want, output = clf.predict_proba(V[va]), "probabilities"
        else:
            V = upright(X) if name == "cnn_upright" else X
            net, T = M.fit(NETS[name](), V[tr], y[tr], V[va], y[va], rotate=name == "cnn_rot", seed=0)
            net = Calibrated(net, T).eval()
            torch.onnx.export(net, torch.as_tensor(V[:2]), str(path), input_names=["x"], output_names=["p"], opset_version=15,
                              dynamic_axes={"x": {0: "n"}, "p": {0: "n"}}, dynamo=False)
            want, output = M.softmax(M.logits(net.net, V[va]), T), "p"
        s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        got = np.concatenate([s.run([output], {"x": V[va][i:i + 500]})[0] for i in range(0, len(va), 500)])
        assert np.abs(got - want).max() < 1e-3 and np.allclose(s.run([output], {"x": V[va][:1]})[0], got[:1], atol=1e-4)
        (out / f"{name}.json").write_text(json.dumps({"temperature": float(T), "validation_person_accuracy": float((want.argmax(1) == y[va]).mean()),
                                                      "windows": len(tr), "bytes": path.stat().st_size}, indent=1) + "\n")
        print(name, (out / f"{name}.json").read_text(), flush=True)


if __name__ == "__main__":
    main()
