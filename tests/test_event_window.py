"""Event-time window: the same data must give the same windows, however it is delivered."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.buffer import SlidingWindow  # noqa: E402
from utils.event_window import EventTimeWindow  # noqa: E402

T0 = 1_000_000.0          # any clock: nothing here depends on the current time


def batches(seconds=40, rate=50, t0=T0, seed=0):
    rng, n = np.random.default_rng(seed), rate
    x = np.cumsum(rng.normal(0, .05, (seconds * n, 6)), axis=0).astype(np.float32)
    t = t0 + (np.arange(seconds * n) + 0.5) / rate
    return [(t[k * n:(k + 1) * n], x[k * n:(k + 1) * n]) for k in range(seconds)]


def run(deliveries, **kw):
    w = EventTimeWindow(**kw)
    return w, [o for b in deliveries for o in w.add(*b)]


def same(a, b):
    a, b = ({(o.epoch, o.end): o.data for o in s} for s in (a, b))
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_allclose(a[k], b[k], atol=1e-6)


def test_one_window_per_second_none_twice():
    _, out = run(batches(40))
    ends = [o.end for o in out]
    assert ends == [T0 + k for k in range(3, 41)]          # the first full window ends at 3 s


@pytest.mark.parametrize("order", ["shuffled", "newest first", "offline 30 s, live data first"])
def test_delivery_order_does_not_change_the_result(order):
    b = batches(40)
    if order == "shuffled":
        late = [b[i] for i in np.random.default_rng(1).permutation(40)]
    elif order == "newest first":
        late = b[::-1]
    else:
        late = b[:5] + b[35:] + b[5:35]
    same(run(b)[1], run(late)[1])


def test_samples_out_of_order_inside_a_delivery():
    rng = np.random.default_rng(2)
    mixed = [(t[p], x[p]) for t, x in batches(20) for p in [rng.permutation(len(t))]]
    same(run(batches(20))[1], run(mixed)[1])


def test_repeated_deliveries_are_ignored():
    b = batches(20)
    same(run(b)[1], run([d for d in b for _ in range(2)])[1])


def test_live_windows_do_not_wait_for_a_hole():
    b = batches(20)
    w, out = run(b[:8] + b[9:])                            # second 8 is missing
    ends = {o.end - T0 for o in out}
    assert ends == set(range(3, 21)) - {9, 10, 11}
    assert {o.end - T0 for o in w.add(*b[8])} == {9, 10, 11}   # and are produced when it arrives


def test_live_answers_do_not_wait_for_the_next_delivery():
    b, w = batches(5), EventTimeWindow()
    assert [[o.end - T0 for o in w.add(*d)] for d in b] == [[], [], [3], [4], [5]]


def test_a_clock_glitch_is_dropped_and_the_stream_continues():
    b = batches(20)
    bad = (b[9][0] + 131072.0, b[9][1])
    w, out = run(b[:9] + [bad] + b[10:])
    assert w.epoch == 0 and w.discarded == 50
    assert {o.end - T0 for o in out} == set(range(3, 21)) - {10, 11, 12}


@pytest.mark.parametrize("shift", [-5000.0, 90000.0])
def test_a_real_clock_change_starts_a_new_epoch_without_losing_data(shift):
    w, out = run(batches(10) + batches(10, t0=T0 + shift, seed=3))
    assert w.epoch == 1 and w.discarded == 0
    assert len([o for o in out if o.epoch == 1]) == 8


@pytest.mark.parametrize("rate", [50, 100, 200])
def test_sampling_rate_does_not_change_the_shape(rate):
    _, out = run(batches(10, rate=rate))
    assert len(out) == 8 and out[0].data.shape == (128, 6)


def test_same_window_as_the_original_buffer(monkeypatch):
    b = batches(4)
    t = np.concatenate([d[0] for d in b])[:151] - 0.01     # last sample exactly on a grid point
    x = np.concatenate([d[1] for d in b])[:151]
    import utils.buffer
    monkeypatch.setattr(utils.buffer.time, "time", lambda: t[-1])
    old = SlidingWindow(6)
    old.append_many(list(t), x.tolist())
    new = EventTimeWindow().add(t, x)[-1]
    # The last point differs by design: the new window does not wait for a sample at the very end.
    np.testing.assert_allclose(old.get_window()[:-1], new.data[:-1], atol=1e-3)


def test_memory_is_bounded():
    w, _ = run(batches(600))
    assert len(w) <= (60 + 2.56 + 1) * 50 and len(w._done) <= 241
