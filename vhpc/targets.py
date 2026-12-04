"""CenterNet-style training targets (NumPy only, so it runs in DataLoader workers)."""
from __future__ import annotations

import numpy as np


def build_targets(labels: np.ndarray, num_classes: int, out_size: int, stride: int):
    """labels: [N, 4] (cx, cy, cls, r) in INPUT pixel coords.
    Returns heatmap [C, H, W], offset [2, H, W], mask [H, W] (1 at object centers)."""
    hm = np.zeros((num_classes, out_size, out_size), np.float32)
    off = np.zeros((2, out_size, out_size), np.float32)
    mask = np.zeros((out_size, out_size), np.float32)
    ys, xs = np.mgrid[0:out_size, 0:out_size].astype(np.float32)
    for cx, cy, cls, r in np.asarray(labels, np.float32).reshape(-1, 4):
        fx, fy = cx / stride, cy / stride
        ix, iy = int(fx), int(fy)
        if not (0 <= ix < out_size and 0 <= iy < out_size):
            continue
        sigma = max(0.8, (r / stride) / 2.0)
        g = np.exp(-((xs - ix) ** 2 + (ys - iy) ** 2) / (2 * sigma ** 2))
        c = int(cls)
        np.maximum(hm[c], g, out=hm[c])
        off[0, iy, ix], off[1, iy, ix] = fx - ix, fy - iy
        mask[iy, ix] = 1.0
    return hm, off, mask
