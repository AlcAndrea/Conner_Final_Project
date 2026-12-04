"""Training data: on-the-fly synthetic minimaps + optional real labeled crops (YOLO txt format).

Real data format (what Roboflow / CVAT / Label Studio export as "YOLO"):
    real_data_dir/images/xxx.png
    real_data_dir/labels/xxx.txt     # one line per object: cls cx cy w h   (normalized 0..1)
Images should be minimap crops (use scripts/extract_crops.py to make them from your VODs).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .synth import render_scene
from .targets import build_targets


def load_yolo_folder(root: str) -> list[tuple[str, np.ndarray]]:
    root = Path(root)
    items = []
    for img in sorted((root / "images").glob("*")):
        if img.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
            continue
        lab = root / "labels" / (img.stem + ".txt")
        rows = np.loadtxt(lab, ndmin=2) if lab.exists() and lab.stat().st_size else np.zeros((0, 5))
        items.append((str(img), rows.astype(np.float32)))
    return items


def yolo_to_labels(rows: np.ndarray, w: int, h: int) -> np.ndarray:
    """YOLO (cls, cx, cy, bw, bh) normalized -> (cx, cy, cls, r) in pixels."""
    if len(rows) == 0:
        return np.zeros((0, 4), np.float32)
    cx, cy = rows[:, 1] * w, rows[:, 2] * h
    r = 0.25 * (rows[:, 3] * w + rows[:, 4] * h)
    return np.stack([cx, cy, rows[:, 0], r], 1).astype(np.float32)


class SampleSource:
    """Produces (image[S,S,3] uint8 BGR, labels[N,4]) pairs at the network input size."""

    def __init__(self, cfg: dict, seed: int = 0):
        self.size = cfg["model"]["input_size"]
        self.rng = np.random.default_rng(seed)
        rd = cfg["train"].get("real_data_dir")
        self.real = load_yolo_folder(rd) if rd else []
        self.real_fraction = cfg["train"].get("real_fraction", 0.5) if self.real else 0.0

    def sample(self):
        if self.real and self.rng.random() < self.real_fraction:
            path, rows = self.real[self.rng.integers(len(self.real))]
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            labels = yolo_to_labels(rows, w, h)
        else:
            render = int(self.rng.integers(int(self.size * 1.1), int(self.size * 1.8)))
            img, labels = render_scene(self.rng, render)
            h = w = render
        img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        labels = labels.copy()
        labels[:, 0] *= self.size / w
        labels[:, 1] *= self.size / h
        labels[:, 3] *= self.size / max(w, h)
        if self.rng.random() < 0.5:  # horizontal flip
            img = img[:, ::-1].copy()
            labels[:, 0] = self.size - 1 - labels[:, 0]
        return img, labels


def make_torch_dataset(cfg: dict, seed: int = 0):
    """Infinite IterableDataset yielding (image CHW float, heatmap, offset, mask)."""
    import torch
    from torch.utils.data import IterableDataset, get_worker_info

    m = cfg["model"]
    out = m["input_size"] // m["stride"]
    mean = np.array(m["mean"], np.float32).reshape(3, 1, 1)
    std = np.array(m["std"], np.float32).reshape(3, 1, 1)

    class _DS(IterableDataset):
        def __iter__(self):
            wi = get_worker_info()
            src = SampleSource(cfg, seed=seed + (wi.id if wi else 0) * 7919)
            while True:
                img, labels = src.sample()
                hm, off, mask = build_targets(labels, m["num_classes"], out, m["stride"])
                x = (img.astype(np.float32).transpose(2, 0, 1) / 255.0 - mean) / std
                yield (torch.from_numpy(x), torch.from_numpy(hm), torch.from_numpy(off), torch.from_numpy(mask))

    return _DS()
