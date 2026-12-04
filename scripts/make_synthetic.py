"""Generate synthetic assets: a 1080p60 'gameplay' clip and a grid of labeled training samples.

    python scripts/make_synthetic.py --frames 600
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from vhpc.config import load_config
from vhpc.data import SampleSource
from vhpc.synth import make_synthetic_video

COLORS = {0: (205, 215, 80), 1: (75, 70, 235), 2: (40, 220, 255)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--out", default="results")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    path = out / "synthetic_1080p60.mp4"
    gt = make_synthetic_video(str(path), num_frames=args.frames, roi=cfg["video"]["minimap_roi"])
    np.save(out / "synthetic_1080p60_gt.npy", gt)
    print(f"wrote {path} ({args.frames} frames) + ground truth")

    src = SampleSource(cfg, seed=0)
    tiles = []
    for _ in range(12):
        img, labels = src.sample()
        img = img.copy()
        for cx, cy, cls, r in labels:
            r = int(max(r, 4)) + 2
            cv2.rectangle(img, (int(cx) - r, int(cy) - r), (int(cx) + r, int(cy) + r), COLORS[int(cls)], 1)
        tiles.append(img)
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, 12, 4)]
    cv2.imwrite(str(out / "synthetic_samples.png"), np.vstack(rows))
    print(f"wrote {out / 'synthetic_samples.png'} (training samples with label boxes)")


if __name__ == "__main__":
    main()
