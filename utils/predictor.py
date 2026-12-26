import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")      # before the import: this handles people's motion data
import onnxruntime as ort                                # noqa: E402

from utils.features import extract_features
from utils.rich_features import rich


def _session(path):
    # One thread: the models are tiny, and ONNX Runtime's own thread pool ignores CPU pinning.
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


class ActivityModel:
    """The model that ships (training/final.py): one window in, calibrated probabilities out."""
    def __init__(self, folder="model/hhar"):
        meta = json.loads(Path(folder, "model.json").read_text())
        self.path = Path(folder, "model.onnx")
        self.session = _session(self.path)
        self.labels, self.temperature = meta["labels"], meta["temperature"]
        self.uncertain_below = meta["uncertain_below"]

    def probabilities(self, windows):
        """(n, 128, 6) in g and rad/s -> (n, classes)"""
        p = self.session.run(["probabilities"], {"features": rich(windows, upright_only=True)})[0]
        z = np.log(p + 1e-9) / self.temperature
        e = np.exp(z - z.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)


class ONNXPredictor:
    """The first version's model: 13 features, trained on UCI HAR. Kept to repeat the v1 measurements."""
    labels = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING"]
    uncertain_below = 0.0

    def __init__(self, model_path="model/mlp_model.onnx", scaler_path="model/scaler.pkl"):
        import joblib                            # and scikit-learn, which the service does not need otherwise
        self.path = Path(model_path)
        self.session = _session(model_path)
        self.scaler = joblib.load(scaler_path)
        self.input_name = self.session.get_inputs()[0].name

    def probabilities(self, windows):
        features = np.concatenate([extract_features(w) for w in windows])
        return self.session.run(None, {self.input_name: self.scaler.transform(features).astype(np.float32)})[0]

    def predict(self, features):
        scaled = self.scaler.transform(features)
        probs = self.session.run(None, {self.input_name: scaled.astype(np.float32)})[0]
        label = np.argmax(probs, axis=1)[0]
        return self.labels[label], probs[0, label]
