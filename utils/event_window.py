"""
Event-time windows: ordered by the sensor's clock, never by the server's.

Real devices deliver late, repeat themselves, and have wrong clocks (docs/results/hhar.md).
SlidingWindow asks "is this sample recent by my clock?" and discards the rest. This asks "which
windows can I complete now?":

  * Window ends sit on a fixed grid in sensor time (every `stride` seconds). Each is predicted at
    most once, as soon as its data is complete, whatever order the data arrived in.
  * A hole never delays newer windows. If the missing data arrives within `lateness` seconds of
    sensor time, the skipped windows are produced then.
  * Data whose time is impossible (far ahead, or older than `lateness`) is set aside. If the device
    keeps sending from there, its clock really changed: start again from the set-aside data. If it
    goes back to normal, it was a glitch and is dropped.
"""
import math
from typing import List, NamedTuple

import numpy as np


class Window(NamedTuple):
    end: float           # sensor time of the window's end
    epoch: int           # goes up by one each time the device's clock is accepted as changed
    data: np.ndarray     # (n_samples, n_channels), evenly spaced


class EventTimeWindow:
    def __init__(self, n_channels=6, window_seconds=2.56, n_samples=128, stride=1.0, lateness=60.0,
                 max_allowed_gap=0.2, edge=0.04, max_forward_jump=3600.0, confirm_batches=3):
        self.n_channels, self.window, self.n_samples = n_channels, window_seconds, n_samples
        self.stride, self.lateness, self.max_gap = stride, lateness, max_allowed_gap
        self.edge = edge                 # how close to the end the last sample must be (2 samples at 50 Hz)
        self.max_forward, self.confirm = max_forward_jump, confirm_batches
        self.epoch = 0
        self.discarded = 0               # samples dropped as a clock glitch or as too late
        self._aside: list = []
        self._clear()

    def _clear(self):
        self._t = np.empty(0, dtype=np.float64)
        self._x = np.empty((0, self.n_channels), dtype=np.float32)
        self._done: set = set()          # grid indices already produced

    def state(self) -> dict:
        """Everything needed to carry on elsewhere with identical results (settings not included)."""
        return {"epoch": self.epoch, "discarded": self.discarded, "t": self._t, "x": self._x,
                "done": np.array(sorted(self._done), dtype=np.int64), "aside": list(self._aside)}

    def restore(self, state: dict):
        self.epoch, self.discarded = int(state["epoch"]), int(state["discarded"])
        self._t, self._x = np.array(state["t"], np.float64), np.array(state["x"], np.float32).reshape(-1, self.n_channels)
        self._done = set(state["done"].tolist())
        self._aside = [(np.array(t, np.float64), np.array(x, np.float32)) for t, x in state["aside"]]
        return self

    def add(self, timestamps, samples) -> List[Window]:
        """Add one delivery (any order, any size) and return the windows it completes."""
        t = np.asarray(timestamps, dtype=np.float64).reshape(-1)
        x = np.asarray(samples, dtype=np.float32).reshape(-1, self.n_channels)
        if len(t) != len(x):
            raise ValueError("timestamps and samples must have equal length")
        if not len(t):
            return []
        if self._t.size:
            newest, latest = t.max(), self._t[-1]
            if newest > latest + self.max_forward or newest < latest - self.lateness:
                return self._set_aside(t, x)
        if self._aside:
            self.discarded += sum(len(a) for a, _ in self._aside)
            self._aside = []
        return self._insert(t, x)

    def _set_aside(self, t, x):
        # Set-aside deliveries must agree with each other, or they are not a new clock.
        if self._aside and abs(t.max() - self._aside[-1][0].max()) > self.lateness:
            self.discarded += sum(len(a) for a, _ in self._aside)
            self._aside = []
        self._aside.append((t, x))
        if len(self._aside) < self.confirm:
            return []
        held, self._aside = self._aside, []
        self._clear()
        self.epoch += 1
        return [w for a, b in held for w in self._insert(a, b)]

    def _insert(self, t, x):
        lo, hi = t.min(), t.max()
        in_order = (not self._t.size or t[0] > self._t[-1]) and (len(t) == 1 or np.all(np.diff(t) > 0))
        self._t, self._x = np.concatenate([self._t, t]), np.concatenate([self._x, x])
        if not in_order:                 # late, shuffled or repeated: sort, keep the first copy
            self._t, first = np.unique(self._t, return_index=True)
            self._x = self._x[first]
        keep = np.searchsorted(self._t, self._t[-1] - self.lateness - self.window)
        if keep:
            self._t, self._x = self._t[keep:], self._x[keep:]

        # Only windows that overlap the new data can have become complete.
        # An end just before `lo` counts: it was waiting for a sample at or after it.
        first_k = math.ceil(max(lo - self.max_gap, self._t[0]) / self.stride)
        last_k = math.floor(min(hi + self.window + self.max_gap, self._t[-1] + self.edge) / self.stride)
        out = []
        for k in range(first_k, last_k + 1):
            if k not in self._done:
                w = self._cut(k * self.stride)
                if w is not None:
                    self._done.add(k)
                    out.append(Window(k * self.stride, self.epoch, w))
        if len(self._done) > 4 * self.lateness / self.stride:
            floor = (self._t[0] - self.window) / self.stride
            self._done = {k for k in self._done if k >= floor}
        return out

    def _cut(self, end):
        start = end - self.window
        i = int(np.searchsorted(self._t, start, side="right")) - 1
        j = int(np.searchsorted(self._t, end, side="left"))
        if i < 0:
            return None
        # A sample just before the end is enough: waiting for the next one would delay every live
        # answer by a whole delivery. Used whenever possible, so arrival order cannot change the result.
        if end - self._t[j - 1] <= self.edge:
            j -= 1
        elif j >= len(self._t):
            return None                  # does not reach the end yet
        t = self._t[i:j + 1]
        if np.max(np.diff(t)) > self.max_gap:
            return None                  # a hole; it may still be filled
        grid = np.linspace(start, end, self.n_samples)
        return np.stack([np.interp(grid, t, self._x[i:j + 1, c]) for c in range(self.n_channels)],
                        axis=1).astype(np.float32)

    def __len__(self):
        return len(self._t)
