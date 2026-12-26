"""
The windows in progress for every device in one partition, and how to save and reload them.

A snapshot is one JSON header followed by the raw arrays. No pickle: a snapshot is data, never code.
"""
import json
import struct

import numpy as np

from utils.event_window import EventTimeWindow


class PartitionState:
    def __init__(self, stride=1.0, lateness=60.0):
        self.stride, self.lateness = stride, lateness
        self.next_offset = 0                  # first message not yet reflected in this state
        self.devices: dict = {}               # device -> EventTimeWindow
        self.seen: dict = {}                  # device -> when its last delivery reached the gateway
        self.epochs: dict = {}                # silent devices: only the number of their next epoch is kept

    def _window(self, device):
        w = self.devices.get(device)
        if w is None:
            w = self.devices[device] = EventTimeWindow(stride=self.stride, lateness=self.lateness)
            w.epoch = self.epochs.pop(device, 0)
        return w

    def add(self, device, received_at, ts, samples):
        self.seen[device] = max(received_at, self.seen.get(device, 0.0))
        return self._window(device).add(ts, samples)

    def forget_idle(self, idle_s: float):
        """Free the samples of devices silent for `idle_s`, measured by the log's own time: while catching up
        after an outage, the wall clock would make every device look silent. They come back under a new epoch: a phone that
        restarted meanwhile may have a clock that repeats times it has already used."""
        before = max(self.seen.values(), default=0.0) - idle_s
        for device in [d for d, at in self.seen.items() if at < before]:
            self.epochs[device] = self.devices.pop(device).epoch + 1
            del self.seen[device]

    def dump(self) -> bytes:
        head, blobs = {"next_offset": self.next_offset, "epochs": self.epochs, "devices": []}, []
        for device, w in self.devices.items():
            s = w.state()
            head["devices"].append([device, self.seen[device], s["epoch"], s["discarded"], len(s["t"]), len(s["done"]),
                                    [len(t) for t, _ in s["aside"]]])
            blobs += [s["t"].astype("<f8").tobytes(), s["x"].astype("<f4").tobytes(), s["done"].astype("<i8").tobytes()]
            for t, x in s["aside"]:
                blobs += [t.astype("<f8").tobytes(), x.astype("<f4").tobytes()]
        h = json.dumps(head).encode()
        return b"".join([struct.pack("<I", len(h)), h, *blobs])

    @classmethod
    def load(cls, b: bytes, stride=1.0, lateness=60.0):
        n, = struct.unpack_from("<I", b)
        head, at, out = json.loads(b[4:4 + n]), 4 + n, cls(stride, lateness)
        out.next_offset, out.epochs = head["next_offset"], head["epochs"]

        def take(dtype, count):
            nonlocal at
            a = np.frombuffer(b, dtype, count, at)
            at += a.nbytes
            return a
        for device, seen, epoch, discarded, nt, nd, aside in head["devices"]:
            s = {"epoch": epoch, "discarded": discarded, "t": take("<f8", nt), "x": take("<f4", nt * 6), "done": take("<i8", nd),
                 "aside": [(take("<f8", k), take("<f4", k * 6).reshape(k, 6)) for k in aside]}
            out.devices[device] = EventTimeWindow(stride=stride, lateness=lateness).restore(s)
            out.seen[device] = seen
        if at != len(b):
            raise ValueError("snapshot has the wrong length")
        return out
