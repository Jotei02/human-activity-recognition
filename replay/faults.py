"""
Delivery faults for sensor streams. Independent of this project's model and server.

A stream is a list of Delivery(sent, t, x): the true time a batch reached the server, the sensor
timestamps in it, and the samples. A fault is a function (deliveries, rng) -> deliveries. Faults only
change when and whether data arrives, or what the device's clock says; never the samples.
"""
from typing import Callable, Dict, List, NamedTuple

import numpy as np


class Delivery(NamedTuple):
    sent: float
    t: np.ndarray
    x: np.ndarray


Stream = List[Delivery]


def on_schedule(t, x, seconds=1.0) -> Stream:
    """Cut a recording into one delivery per `seconds`, sent the moment its last second is over."""
    k = np.floor(t / seconds).astype(np.int64)
    cuts = np.flatnonzero(np.diff(k)) + 1
    return [Delivery((kk[0] + 1) * seconds, a, b)
            for kk, a, b in zip(np.split(k, cuts), np.split(t, cuts), np.split(x, cuts))]


def _by_arrival(s) -> Stream:
    return sorted(s, key=lambda d: d.sent)          # stable: ties keep their order


def none(s, rng):
    return list(s)


def jitter(mean=0.5):
    """Each delivery is late by a random amount, so some overtake others."""
    return lambda s, rng: _by_arrival([d._replace(sent=d.sent + rng.exponential(mean)) for d in s])


def stragglers(share=0.1, delay=5.0):
    return lambda s, rng: _by_arrival([d._replace(sent=d.sent + delay * (rng.random() < share)) for d in s])


def loss(share=0.05):
    return lambda s, rng: [d for d in s if rng.random() >= share]


def repeats(share=0.2, delay=1.5):
    """The phone never saw the reply and sends the same batch again."""
    return lambda s, rng: _by_arrival(list(s) + [d._replace(sent=d.sent + delay) for d in s if rng.random() < share])


def offline(seconds=30.0, every=100.0, newest_first=False):
    """No connection for a while; on reconnect the backlog is sent at once, after or before live data."""
    def f(s, rng):
        start, out = s[0].sent, []
        for d in s:
            into = (d.sent - start) % every - (every - seconds) / 2
            back = d.sent - into + seconds
            if not 0 <= into < seconds:
                out.append(d)
            elif newest_first:
                out.append(d._replace(sent=back + 3 + (seconds - into) * 1e-3))
            else:
                out.append(d._replace(sent=back - 0.5 + into * 1e-3))
        return _by_arrival(out)
    return f


def clock_offset(seconds):
    """The device's clock is wrong by a constant."""
    return lambda s, rng: [d._replace(t=d.t + seconds) for d in s]


def clock_glitch(jump=131072.0, every=100):
    """One delivery has impossible timestamps, then the clock is right again (seen in HHAR)."""
    return lambda s, rng: [d._replace(t=d.t + jump) if i % every == every // 2 else d for i, d in enumerate(s)]


FAULTS: Dict[str, Callable[[Stream, np.random.Generator], Stream]] = {
    "none": none,
    "random delay, 0.5 s on average": jitter(),
    "10% of batches 5 s late": stragglers(),
    "5% of batches lost": loss(),
    "20% of batches sent twice": repeats(),
    "30 s offline, backlog oldest first": offline(),
    "30 s offline, backlog newest first": offline(newest_first=True),
    "90 s offline, backlog oldest first": offline(90, every=200),
    "90 s offline, backlog newest first": offline(90, every=200, newest_first=True),
    "clock 60 s slow": clock_offset(-60.0),
    "clock 31 min fast": clock_offset(1860.0),
    "one batch with an impossible time": clock_glitch(),
}
