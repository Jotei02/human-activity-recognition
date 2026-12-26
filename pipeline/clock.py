"""
Measure durations on a machine whose clock jumps.

The services stamp rows with the wall clock, and a time correction moves that: on the development laptop, +1.1 s every
32 s. This records each jump, so that stored wall times can be put on a clock that never does.
"""
import bisect
import threading
import time


class SteadyClock:
    def __init__(self, wall=time.time, steady=time.monotonic, watch=True):
        self.wall, self.steady = wall, steady
        self.offset = wall() - steady()
        self.starts, self.offsets, self.jumps = [float("-inf")], [self.offset], []
        if watch:
            threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self):
        while True:
            self.check()
            time.sleep(0.005)

    def check(self):
        s = self.steady()
        offset = self.wall() - s
        if abs(offset - self.offset) > 0.02:
            self.jumps.append(round(offset - self.offset, 3))
            self.offset = offset
            # From this wall time on, the new offset applies. (After a jump back, some wall times happen twice:
            # those are read as the later one.)
            wall = s + offset
            while self.starts[-1] >= wall:
                self.starts.pop(), self.offsets.pop()
            self.starts.append(wall)
            self.offsets.append(offset)

    def to_steady(self, wall_time):
        """When a wall-clock stamp was made, on the steady clock. Good to about 10 ms around a jump."""
        i = bisect.bisect_right(self.starts, wall_time) - 1
        s = wall_time - self.offsets[i]
        if i + 1 < len(self.starts):                       # stamped just before the jump was noticed
            s = min(s, self.starts[i + 1] - self.offsets[i + 1])
        return s
