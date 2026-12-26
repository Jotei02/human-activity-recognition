"""Design D's second opinion: five models that are too different from the phone's, and from each other, to make the same mistakes."""
from pathlib import Path

import json

import numpy as np

from utils.predictor import _session
from utils.rich_features import rich, upright

INPUT = {"cnn": lambda x: x, "cnn_rot": lambda x: x, "cnn_gru": lambda x: x, "cnn_upright": upright, "xgb_rich": rich}


class ServerModel:
    def __init__(self, folder="model/server"):
        self.models = {n: (_session(Path(folder, f"{n}.onnx")), json.loads(Path(folder, f"{n}.json").read_text())["temperature"]) for n in INPUT}

    def each(self, windows):
        """(n, 128, 6) in g and rad/s -> {model: (n, 6) probabilities}"""
        x, out = np.asarray(windows, np.float32), {}
        for n, (s, T) in self.models.items():
            if n == "xgb_rich":
                z = np.log(s.run(["probabilities"], {"x": rich(x)})[0] + 1e-9) / T
                e = np.exp(z - z.max(1, keepdims=True))
                out[n] = e / e.sum(1, keepdims=True)
            else:
                out[n] = s.run(["p"], {"x": INPUT[n](x).astype(np.float32)})[0]
        return out

    def average(self, windows):
        """The five averaged. The phone adds its own answer as the sixth."""
        return np.mean(list(self.each(windows).values()), axis=0)

    def probabilities(self, windows, phone):
        """The average of these five and the phone's own answer."""
        return np.mean([phone, *self.each(windows).values()], axis=0)
