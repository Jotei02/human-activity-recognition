"""One delivery from one device, as bytes. Compact, because this is what the log stores.

    version (1 byte) | received at (f8) | n (u4) | n timestamps (f8) | n x 6 samples (f4)
"""
import struct

import numpy as np

HEAD = struct.Struct("<BdI")


def encode(received_at: float, ts, samples) -> bytes:
    ts, x = np.asarray(ts, "<f8"), np.asarray(samples, "<f4").reshape(-1, 6)
    if len(ts) != len(x):
        raise ValueError("timestamps and samples must have equal length")
    return HEAD.pack(1, received_at, len(ts)) + ts.tobytes() + x.tobytes()


def decode(b: bytes):
    """(received at, timestamps, samples). Raises ValueError on anything malformed."""
    if len(b) < HEAD.size:
        raise ValueError("message too short")
    version, received_at, n = HEAD.unpack_from(b)
    if version != 1 or len(b) != HEAD.size + n * 32:
        raise ValueError("unknown version or wrong length")
    return received_at, np.frombuffer(b, "<f8", n, HEAD.size), np.frombuffer(b, "<f4", n * 6, HEAD.size + 8 * n).reshape(n, 6)


# Windows a phone sends for a second opinion: 128 x 6 little-endian 16-bit numbers each. Must match pack() in web/har.js.
WINDOW_BYTES = 128 * 6 * 2
SCALE = np.array([2048] * 3 + [900] * 3, np.float32)         # up to 16 g and 36 rad/s


def unpack(body: bytes):
    """-> (n, 128, 6) in g and rad/s"""
    return np.frombuffer(body, "<i2").reshape(-1, 128, 6).astype(np.float32) / SCALE
