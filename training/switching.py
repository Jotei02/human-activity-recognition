"""
How long does the answer lag behind a change of activity? A longer window sees more, but it also keeps
seeing the previous activity.

HHAR has few clean changes, so they are made: 10.24 s of one activity followed by 10.24 s of another, from
the same person and phone. The join itself is artificial (no half-step between walking and sitting).
"""
import numpy as np

RATE = 50
STEPS = np.arange(-2, 10.01, 0.5)          # seconds after the change at which a window ends


def pairs(y, device, user, keep, per_stream=40, seed=0):
    """Indices (before, after): random windows with different activities, same person and phone."""
    rng, A, B = np.random.default_rng(seed), [], []
    for d, u in sorted({(d, u) for d, u in zip(device[keep], user[keep])}):
        i = np.flatnonzero(keep & (device == d) & (user == u))
        a, b = rng.choice(i, per_stream * 3), rng.choice(i, per_stream * 3)
        ok = np.flatnonzero(y[a] != y[b])[:per_stream]
        A.append(a[ok]), B.append(b[ok])
    return np.concatenate(A), np.concatenate(B)


def spliced(before, after, n):
    """(pairs * steps, n, 6): the window of n samples ending at each step. A window that would start
    before the recording is filled with its first samples (only the longest size, before the change)."""
    x = np.concatenate([before, after], 1).astype(np.float32)
    ends = before.shape[1] + np.round(STEPS * RATE).astype(int)
    idx = np.clip(ends[:, None] + np.arange(-n, 0), 0, x.shape[1] - 1)
    return x[:, idx].reshape(-1, n, x.shape[2])


def delay(correct):
    """Seconds until the answer is right and stays right, per pair; inf if it never settles.
    `correct` is (pairs, steps) for the new activity."""
    after = STEPS >= 0
    c, s = correct[:, after], STEPS[after]
    stays = np.logical_and.accumulate(c[:, ::-1], axis=1)[:, ::-1]
    return np.where(stays.any(1), s[stays.argmax(1)], np.inf)
