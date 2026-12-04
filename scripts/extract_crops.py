"""Export minimap crops from your own VODs for labeling (Roboflow / CVAT / Label Studio).

    python scripts/extract_crops.py --video my_vod.mp4 --every 30 --out data/real_crops/images

Label each crop with boxes for: ally, enemy, smoke (class ids 0, 1, 2), export as
"YOLO" format into data/real_crops/labels/, then fine-tune:
    python scripts/train.py --real-dir data/real_crops --init checkpoints/minimapnet.pt --steps 2000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from vhpc.config import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--every", type=int, default=30, help="keep one frame out of N")
    ap.add_argument("--max", type=int, default=500)
    ap.add_argument("--out", default="data/real_crops/images")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    x, y, w, h = load_config(args.config)["video"]["minimap_roi"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(args.video)
    i = saved = 0
    stem = Path(args.video).stem
    while saved < args.max:
        ok, frame = cap.read()
        if not ok:
            break
        if i % args.every == 0:
            cv2.imwrite(str(out / f"{stem}_{i:07d}.png"), frame[y:y + h, x:x + w])
            saved += 1
        i += 1
    print(f"saved {saved} crops to {out}")


if __name__ == "__main__":
    main()
