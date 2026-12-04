"""Lightweight multi-object tracker for minimap icons.

Minimap icons are small and move a few pixels per frame at 60 FPS, so a greedy
nearest-neighbor association per class (with track aging) is accurate and costs
microseconds on the CPU -- it never becomes the bottleneck next to the GPU stages.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Track:
    track_id: int
    cls: int
    x: float
    y: float
    score: float
    age: int = 0          # frames since last matched
    hits: int = 1
    trail: deque = field(default_factory=deque)


class MinimapTracker:
    def __init__(self, max_dist: float = 20.0, max_age: int = 10, trail_len: int = 30, min_hits: int = 2):
        self.max_dist, self.max_age, self.trail_len, self.min_hits = max_dist, max_age, trail_len, min_hits
        self.tracks: list[Track] = []
        self._next_id = 1

    def update(self, dets: np.ndarray) -> list[Track]:
        """dets: [N, 4] array of (x, y, score, cls) for ONE frame. Returns confirmed tracks."""
        dets = np.asarray(dets, np.float32).reshape(-1, 4)
        for t in self.tracks:
            t.age += 1  # matched tracks get reset to 0 below
        unmatched = set(range(len(dets)))
        for cls in np.unique(np.concatenate([dets[:, 3], [t.cls for t in self.tracks]])).astype(int):
            tr_idx = [i for i, t in enumerate(self.tracks) if t.cls == cls]
            de_idx = [j for j in unmatched if int(dets[j, 3]) == cls]
            if not tr_idx or not de_idx:
                continue
            tp = np.array([[self.tracks[i].x, self.tracks[i].y] for i in tr_idx])
            dp = dets[de_idx, :2]
            dist = np.linalg.norm(tp[:, None, :] - dp[None, :, :], axis=-1)
            # greedy: repeatedly take the globally closest pair
            for flat in np.argsort(dist, axis=None):
                a, b = np.unravel_index(flat, dist.shape)
                if dist[a, b] > self.max_dist:
                    break
                if np.isinf(dist[a, b]):
                    continue
                t, j = self.tracks[tr_idx[a]], de_idx[b]
                t.x, t.y, t.score = float(dets[j, 0]), float(dets[j, 1]), float(dets[j, 2])
                t.age, t.hits = 0, t.hits + 1
                unmatched.discard(j)
                dist[a, :] = np.inf
                dist[:, b] = np.inf
        for j in sorted(unmatched):
            x, y, s, c = dets[j]
            self.tracks.append(Track(self._next_id, int(c), float(x), float(y), float(s), age=0))
            self._next_id += 1
        self.tracks = [t for t in self.tracks if t.age <= self.max_age]
        for t in self.tracks:
            if t.age == 0:
                t.trail.append((t.x, t.y))
                while len(t.trail) > self.trail_len:
                    t.trail.popleft()
        return [t for t in self.tracks if t.hits >= self.min_hits and t.age == 0]
