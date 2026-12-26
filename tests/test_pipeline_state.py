"""A worker can die at any message: loading its snapshot and replaying must give exactly the same windows."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.messages import decode, encode      # noqa: E402
from pipeline.state import PartitionState         # noqa: E402


def deliveries(seed=0):
    """Two devices: late, repeated and shuffled deliveries, one impossible time, and a clock that restarts."""
    rng, out = np.random.default_rng(seed), []
    for device, base in (("1", 1000.0), ("2", 5e8)):
        d = []
        for k in range(60):
            t0 = base + k if not (device == "2" and k >= 35) else 50.0 + k
            ts = t0 + (np.arange(50) + rng.random(50) * .5) / 50
            d.append([device, k + (30 if 10 <= k < 14 else 0) + rng.random() * .1, ts, rng.normal(size=(50, 6)).astype(np.float32)])
        d.append(["1" if device == "1" else "2", 20.5, d[19][2], d[19][3]])                 # sent twice
        d.append([device, 25.5, d[25][2] + 1e7, d[25][3]])                                  # impossible time
        out += d
    out.sort(key=lambda r: r[1])
    return out


def play(state, msgs, start=0):
    got = []
    for i, (device, at, ts, x) in enumerate(msgs[start:], start):
        got += [(device, w.epoch, w.end, w.data.tobytes()) for w in state.add(device, at, ts, x)]
        state.next_offset = i + 1
    return got


def test_restart_at_every_message_gives_the_same_windows():
    msgs = deliveries()
    whole = play(PartitionState(), msgs)
    assert len(whole) > 90 and {g[1] for g in whole if g[0] == "2"} == {0, 1}
    for cut in range(0, len(msgs) + 1, 3):
        first = PartitionState()
        before = play(first, msgs[:cut])
        again = PartitionState.load(first.dump())
        assert again.next_offset == cut
        assert before + play(again, msgs, cut) == whole, f"restart at message {cut}"


def test_replaying_from_an_older_snapshot_repeats_windows_but_never_changes_them():
    msgs = deliveries()
    s = PartitionState()
    play(s, msgs[:40])
    old = s.dump()
    after = play(s, msgs[:90], 40)                                   # written, then the worker dies
    replay = play(PartitionState.load(old), msgs, 40)
    assert replay[:len(after)] == after


def test_a_device_back_after_a_long_silence_gets_a_new_epoch():
    s = PartitionState()
    x, ts = np.zeros((200, 6)), 100 + np.arange(200) / 50
    first = s.add("7", 0.0, ts, x)
    s.forget_idle(600)                                                # nobody else has sent anything since
    assert "7" in s.devices
    s.add("8", 1000.0, ts, x)
    s.forget_idle(600)
    s.devices.pop("8"), s.seen.pop("8")
    assert not s.devices and PartitionState.load(s.dump()).epochs == {"7": 1}
    second = PartitionState.load(s.dump()).add("7", 2000.0, ts, x)    # same clock values as before
    assert [w.end for w in first] == [w.end for w in second] and {w.epoch for w in second} == {1}


def test_messages_survive_the_round_trip_and_bad_ones_are_refused():
    ts, x = np.arange(3) + .1, np.arange(18).reshape(3, 6) / 7
    at, t2, x2 = decode(encode(12.5, ts, x))
    assert at == 12.5 and (t2 == ts).all() and np.allclose(x2, x)
    for bad in (b"", b"\x01abc", encode(1, ts, x)[:-1], b"\x02" + encode(1, ts, x)[1:]):
        with pytest.raises(ValueError):
            decode(bad)
