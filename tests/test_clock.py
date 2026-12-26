import pytest

from pipeline.clock import SteadyClock


@pytest.mark.parametrize("jump", [1.1, -0.4])
def test_durations_survive_a_clock_jump(jump):
    now = {"steady": 100.0, "extra": 1000.0}
    c = SteadyClock(lambda: now["steady"] + now["extra"], lambda: now["steady"], watch=False)
    before = c.wall()
    now["steady"] += 2
    now["extra"] += jump
    c.check()
    now["steady"] += 3
    c.check()
    assert c.jumps == [pytest.approx(jump)]
    assert c.wall() - before == pytest.approx(5 + jump)                     # what the wall clock claims
    assert c.to_steady(c.wall()) - c.to_steady(before) == pytest.approx(5)  # what happened
