"""
What a real phone does that the lab replay does not. The tests marked xfail are known failures of
the current design: they document why the buffer moves to event time. strict=True makes them fail
the build once the behaviour is fixed, so the marker cannot go stale.
"""
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.buffer import SlidingWindow  # noqa: E402


def batch(end, n=50):
    ts = [end - (n - 1 - k) * 0.02 for k in range(n)]
    return ts, np.ones((n, 6), dtype=np.float32).tolist()


def feed(buf, first_end, seconds):
    for k in range(seconds):
        buf.append_many(*batch(first_end + k))


def test_live_phone_gets_a_window():
    buf = SlidingWindow(6)
    feed(buf, time.time() - 4, 5)
    assert buf.is_full() and buf.get_window() is not None


@pytest.mark.xfail(strict=True, reason="samples older than 10 s by the server's clock are discarded")
def test_backlog_after_30_s_offline_is_kept():
    buf = SlidingWindow(6)
    feed(buf, time.time() - 30, 5)          # recorded 30 s ago, delivered on reconnect
    assert buf.is_full()


@pytest.mark.xfail(strict=True, reason="freshness is judged by the server's clock, not the phone's")
def test_phone_with_a_slow_clock_is_served():
    buf = SlidingWindow(6)
    feed(buf, time.time() - 60 - 4, 5)      # live data from a phone whose clock is 60 s behind
    assert buf.is_full()


def test_lost_data_is_rejected_not_invented():
    buf, now = SlidingWindow(6), time.time()
    buf.append_many(*batch(now - 2))
    buf.append_many(*batch(now))            # the second in between never arrived
    assert buf.is_full() and buf.get_window() is None
    assert buf.last_gap == pytest.approx(1.02, abs=0.01)
