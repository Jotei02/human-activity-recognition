"""
What a real phone does that the lab replay does not: the original buffer fails, the new one does not.
"""
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.buffer import SlidingWindow  # noqa: E402
from utils.event_window import EventTimeWindow  # noqa: E402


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


@pytest.mark.parametrize("seconds_behind", [30, 64], ids=["backlog after 30 s offline", "clock 60 s slow"])
def test_data_that_looks_old_to_the_server(seconds_behind):
    first = time.time() - seconds_behind
    old, new = SlidingWindow(6), EventTimeWindow()
    feed(old, first, 5)
    assert len(old) == 0                    # every sample was discarded
    assert sum(len(new.add(*batch(first + k))) for k in range(5)) >= 2


def test_lost_data_is_rejected_not_invented():
    buf, now = SlidingWindow(6), time.time()
    buf.append_many(*batch(now - 2))
    buf.append_many(*batch(now))            # the second in between never arrived
    assert buf.is_full() and buf.get_window() is None
    assert buf.last_gap == pytest.approx(1.02, abs=0.01)
