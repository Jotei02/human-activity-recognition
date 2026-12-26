"""A frozen load generator must not look like missing sensor data; a lost batch still must."""
import asyncio
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import load_test as lt  # noqa: E402


class _Resp:
    status = 200

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def read(self):
        return b""


class _Session:
    def __init__(self):
        self.ts = []

    def post(self, url, json):
        self.ts += json["ts"]
        return _Resp()


def _largest_gap(**kw):
    async def go():
        s = _Session()
        stats = {"http_ms": [], "errors": 0, "per_user": [], "status": {}}
        user = lt.run_user(s, "", 0, np.zeros((100, 6)), 1.2, 0, stats, batch=5, **kw)
        faults = [lt.stall(0.5, 0.4)] if "lose_at" not in kw else []
        await asyncio.gather(user, *faults)
        return max(np.diff(sorted(s.ts)))
    return asyncio.run(go())


def test_stall_looks_like_a_gap_only_with_send_time_stamps():
    assert _largest_gap(stamps="sent") > 0.2
    assert _largest_gap(stamps="schedule") < 0.03


def test_a_lost_batch_is_a_gap_either_way():
    assert _largest_gap(stamps="schedule", lose_at=0.5) > 0.1
