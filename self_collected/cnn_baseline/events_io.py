"""Time surfaces on the original 128 x 128 pixel grid."""
from pathlib import Path

import numpy as np
import torch

TAU_US = 100_000


def split_ids():
    return tuple([i for i in range(1, 41) if i % 8 in group]
                 for group in (range(1, 7), (7,), (0,)))


def read_events(path):
    a = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(1, 3, 4, 5),
                   dtype=np.int64, ndmin=2)
    if not len(a):
        raise ValueError(f"Empty event input: {path}")
    _, x, y, p = a.T
    if not ((p >= 0) & (p <= 1) & (x >= 0) & (x < 128) & (y >= 0) & (y < 128)).all():
        raise ValueError(f"Expected 128x128 events and binary feature: {path}")
    return a


def read_labels(folder):
    path = Path(folder) / "events_manual_pupil_sliding.csv"
    a = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(1, 4, 5), ndmin=2)
    if (not len(a) or not np.isfinite(a).all() or not (np.diff(a[:, 0]) > 0).all()
            or not (a[:, 0] == a[:, 0].astype(np.int64)).all()):
        raise ValueError(f"Expected finite labels at increasing microsecond timestamps: {path}")
    return a


def surfaces(events, times, device, batch_size=128):
    """Yield [B, 2, 128, 128] chunks using only events at or before t."""
    times = np.asarray(times, dtype=np.int64)
    if batch_size < 1 or not len(times) or not (np.diff(times) > 0).all():
        raise ValueError("Need increasing timestamps and a positive batch size")
    t, x, y, p = events.T
    if (np.diff(t) < 0).any():
        t, x, y, p = events[np.argsort(t, kind="stable")].T
    last = np.full((2, 128, 128), times[0] - 10_000_000, dtype=np.int64)
    left = 0
    for start in range(0, len(times), batch_size):
        q = times[start:start + batch_size]
        right = np.searchsorted(t, q[-1], side="right")
        s = slice(left, right)
        # Each event enters at the first query time >= its timestamp.
        slot = np.searchsorted(q, t[s], side="left")
        stamp = np.broadcast_to(last, (len(q), 2, 128, 128)).copy()
        np.maximum.at(stamp, (slot, p[s], y[s], x[s]), t[s])
        np.maximum.accumulate(stamp, axis=0, out=stamp)
        last = stamp[-1].copy()
        left = right
        age = torch.as_tensor(q[:, None, None, None] - stamp, device=device, dtype=torch.float32)
        yield torch.exp(age / -TAU_US).half()
