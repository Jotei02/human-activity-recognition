"""Recent predictions per device, in memory. Lost on restart: design B replaces this with storage."""
from collections import Counter, deque
from typing import Optional


class PredictionStore:
    def __init__(self, keep: int = 600, smooth: int = 3):
        self.keep, self.smooth = keep, smooth
        self._by_device: dict = {}

    def add(self, device, end: float, epoch: int, label: str, confidence: float, received_at: float):
        self._by_device.setdefault(device, deque(maxlen=self.keep)).append(
            {"window_end": end, "epoch": epoch, "label": label, "confidence": round(float(confidence), 4),
             "predicted_at": received_at})

    def history(self, device, limit: int = 60) -> Optional[list]:
        """Newest last, in sensor time: a late window goes where it belongs, not at the end."""
        rows = self._by_device.get(device)
        return None if rows is None else sorted(rows, key=lambda r: (r["epoch"], r["window_end"]))[-limit:]

    def latest(self, device) -> Optional[dict]:
        """The newest window, plus `activity`: the majority of the last few, so that one odd window
        does not flip what the user sees. A tie goes to the newest label."""
        rows = self.history(device, self.smooth)
        if not rows:
            return None
        votes = Counter(r["label"] for r in rows)
        top = max(votes.values())
        activity = next(r["label"] for r in reversed(rows) if votes[r["label"]] == top)
        return {**rows[-1], "activity": activity}
