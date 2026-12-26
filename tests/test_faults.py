"""The fault tool itself: faults may delay, drop or repeat deliveries, but never alter samples."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from replay import faults as f  # noqa: E402

T = np.arange(0, 200, 0.02)
CLEAN = f.on_schedule(T, np.column_stack([T] * 6))


@pytest.mark.parametrize("name", f.FAULTS)
def test_samples_are_never_altered_and_deliveries_are_in_send_order(name):
    out = f.FAULTS[name](CLEAN, np.random.default_rng(0))
    original = {d.x.tobytes() for d in CLEAN}
    assert out and all(d.x.tobytes() in original for d in out)
    assert all(a.sent <= b.sent for a, b in zip(out, out[1:]))
    if "lost" not in name:
        assert {d.x.tobytes() for d in out} == original


def test_nothing_is_sent_before_it_was_recorded():
    for name, fault in f.FAULTS.items():
        if "clock" not in name and "impossible" not in name:
            assert all(d.sent >= d.t[-1] for d in fault(CLEAN, np.random.default_rng(0))), name


def test_offline_holds_back_30_seconds():
    out = f.offline()(CLEAN, np.random.default_rng(0))
    assert max(np.diff([d.sent for d in out])) >= 29
