"""Check / tune the minimap ROI for your footage.

    python scripts/calibrate_roi.py --video my_vod.mp4 --time 30
    python scripts/calibrate_roi.py --video my_vod.mp4 --roi 30 30 420 420

Writes results/roi_check.png (full frame with the ROI drawn) and results/roi_crop.png.
When it looks right, copy the numbers into configs/default.yaml -> video.minimap_roi.
Tip: Valorant's minimap size/zoom is a game setting; keep it constant across your VODs.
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
    ap.add_argument("--time", type=float, default=10.0, help="seconds into the video")
    ap.add_argument("--roi", nargs=4, type=int, default=None, metavar=("X", "Y", "W", "H"))
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    roi = args.roi or load_config(args.config)["video"]["minimap_roi"]
    cap = cv2.VideoCapture(args.video)
    cap.set(cv2.CAP_PROP_POS_MSEC, args.time * 1000)
    ok, frame = cap.read()
    if not ok:
        sys.exit("could not read a frame at that time")
    x, y, w, h = roi
    Path("results").mkdir(exist_ok=True)
    cv2.imwrite("results/roi_crop.png", frame[y:y + h, x:x + w])
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 3)
    cv2.putText(frame, f"ROI {roi}  frame {frame.shape[1]}x{frame.shape[0]}", (x, y + h + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    cv2.imwrite("results/roi_check.png", frame)
    print(f"wrote results/roi_check.png and results/roi_crop.png  (ROI = {roi})")


if __name__ == "__main__":
    main()
