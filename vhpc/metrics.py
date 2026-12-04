"""Detection accuracy: point-based precision / recall / F1 (center-distance matching)."""
from __future__ import annotations

import numpy as np


def match_points(pred: np.ndarray, gt: np.ndarray, max_dist: float) -> tuple[int, int, int]:
    """pred: [N, 4] (x, y, score, cls); gt: [M, 3+] (x, y, cls, ...). Returns (tp, fp, fn)."""
    pred = np.asarray(pred, np.float32).reshape(-1, 4)
    gt = np.asarray(gt, np.float32)
    gt = gt.reshape(0, 4) if gt.size == 0 else gt.reshape(len(gt), -1)
    tp = 0
    used = np.zeros(len(gt), bool)
    for p in pred[np.argsort(-pred[:, 2])]:
        cand = np.where((~used) & (gt[:, 2].astype(int) == int(p[3])))[0]
        if len(cand) == 0:
            continue
        d = np.linalg.norm(gt[cand, :2] - p[:2], axis=1)
        k = int(np.argmin(d))
        if d[k] <= max_dist:
            used[cand[k]] = True
            tp += 1
    return tp, len(pred) - tp, len(gt) - tp


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn}
