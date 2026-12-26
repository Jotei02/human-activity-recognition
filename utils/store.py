"""Recent predictions per device, in memory. Lost on restart: design B replaces this with storage."""
from collections import deque
from typing import Optional

import numpy as np


def row(r, labels):
    """r = (epoch, window end, probabilities, predicted at)"""
    epoch, end, p, predicted_at = r
    return {"window_end": end, "epoch": epoch, "label": labels[int(p.argmax())],
            "confidence": round(float(p.max()), 4), "predicted_at": predicted_at}


def current(rows, labels, smooth_s=3.0, uncertain_below=0.0) -> dict:
    """The newest window, plus `activity`: the average of the last few seconds. Answers from before a pause
    or a clock change are not mixed in. `rows` are in sensor-time order."""
    epoch, end = rows[-1][:2]
    p = np.mean([r[2] for r in rows if r[0] == epoch and r[1] > end - smooth_s + 1e-6], axis=0)
    return {**row(rows[-1], labels), "activity": labels[int(p.argmax())],
            "activity_confidence": round(float(p.max()), 4), "uncertain": bool(p.max() < uncertain_below)}


class PredictionStore:
    """smooth_s: `activity` averages the answers whose windows end within this many seconds of the newest
    one, so that one odd window does not flip what the user sees (docs/decisions.md, entry 9)."""
    def __init__(self, labels, keep: int = 600, smooth_s: float = 3.0, uncertain_below: float = 0.0):
        self.labels, self.keep, self.smooth_s, self.uncertain_below = list(labels), keep, smooth_s, uncertain_below
        self._by_device: dict = {}

    def add(self, device, end: float, epoch: int, probs, received_at: float):
        self._by_device.setdefault(device, deque(maxlen=self.keep)).append((epoch, end, np.asarray(probs), received_at))

    def _sorted(self, device):
        """In sensor time: a late window goes where it belongs, not at the end."""
        rows = self._by_device.get(device)
        return None if rows is None else sorted(rows, key=lambda r: r[:2])

    def history(self, device, limit: int = 60) -> Optional[list]:
        rows = self._sorted(device)
        return None if rows is None else [row(r, self.labels) for r in rows[-limit:]]

    def latest(self, device) -> Optional[dict]:
        rows = self._sorted(device)
        return current(rows, self.labels, self.smooth_s, self.uncertain_below) if rows else None
