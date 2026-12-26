"""
Rhythm, shape and movement features for a window. The service and the training code both use this file.
Plain NumPy.

Signals: the 6 sensor axes (these depend on the phone's angle), and 6 that do not: the size of each
sensor's vector, and its movement along and across gravity.
For each signal: spread and shape, how fast it changes, and its rhythm (from the spectrum).
"""
import numpy as np

RATE = 50.0
BANDS = [(0.3, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 25.1)]         # Hz; steps are around 1.5-2.5


def upright(x):
    """(n, 128, 6) -> (n, 128, 4): movement along gravity and across it, for each sensor. The window's mean
    acceleration stands in for gravity. The result does not depend on the phone's angle."""
    down = x[..., :3].mean(1, keepdims=True)
    down = down / np.maximum(np.linalg.norm(down, axis=2, keepdims=True), 1e-6)
    out = []
    for s in (x[..., :3], x[..., 3:]):
        along = (s * down).sum(2, keepdims=True)
        out += [along, np.linalg.norm(s - along * down, axis=2, keepdims=True)]
    return np.concatenate(out, 2)


def _per_signal(s):
    """(n, 128, k) -> (n, k * number of features)"""
    mean, std = s.mean(1), s.std(1)
    c = s - mean[:, None]
    z = c / (std[:, None] + 1e-6)
    q = np.percentile(s, [5, 25, 50, 75, 95], axis=1)
    d = np.diff(s, axis=1) * RATE
    p = np.abs(np.fft.rfft(c * np.hanning(s.shape[1])[None, :, None], axis=1)) ** 2
    f = np.fft.rfftfreq(s.shape[1], 1 / RATE)
    p, f = p[:, f >= 0.3], f[f >= 0.3]
    total = p.sum(1) + 1e-9
    share = p / total[:, None]
    return np.concatenate(
        [mean, std, *q, q[3] - q[1], (z ** 3).mean(1), (z ** 4).mean(1), d.std(1), np.abs(d).mean(1),
         (np.diff(np.signbit(c), axis=1) != 0).mean(1), np.log(total), f[p.argmax(1)], share.max(1),
         -(share * np.log(share + 1e-12)).sum(1), (share * f[None, :, None]).sum(1),
         *[share[:, (f >= a) & (f < b)].sum(1) for a, b in BANDS]], axis=1)


def _correlations(s):
    z = (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-6)
    r = np.einsum("nti,ntj->nij", z, z) / s.shape[1]
    i, j = np.triu_indices(s.shape[2], 1)
    return r[:, i, j]


def rich(X, upright_only=False, chunk=4096):
    out = []
    for k in range(0, len(X), chunk):
        x = np.asarray(X[k:k + chunk], np.float32)
        size = np.stack([np.linalg.norm(x[..., :3], axis=2), np.linalg.norm(x[..., 3:], axis=2)], 2)
        free = np.concatenate([size, upright(x)], 2)
        s = free if upright_only else np.concatenate([x, free], 2)
        out.append(np.concatenate([_per_signal(s), _correlations(s)], 1).astype(np.float32))
    return np.concatenate(out)
