"""End-to-end demo: video in -> annotated video + per-frame tracks CSV + position heatmap out.

    python scripts/run_demo.py --video my_vod.mp4 --checkpoint checkpoints/minimapnet.pt
    python scripts/run_demo.py            # uses the synthetic 1080p60 clip

Outputs (results/demo/):
    annotated.mp4   full frame with minimap boxes, track IDs, trails, live FPS
    tracks.csv      frame, track_id, class, x, y (minimap pixels at model input size), score
    heatmap.png     where allies/enemies spent time on the minimap
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch

from vhpc.config import load_config
from vhpc.model import load_model
from vhpc.pipeline import PipelineOptions, build_pipeline, filter_dets
from vhpc.synth import make_synthetic_video
from vhpc.tracker import MinimapTracker
from vhpc.video import ThreadedVideoReader

COLORS = {0: (205, 215, 80), 1: (75, 70, 235), 2: (215, 205, 200)}


def draw(frame, tracks, roi, S, names, fps_pipe, fps_e2e, panel=360):
    x0, y0, w, h = roi
    sx, sy = w / S, h / S
    cv2.rectangle(frame, (x0, y0), (x0 + w, y0 + h), (0, 255, 255), 2)
    for t in tracks:
        c = COLORS.get(t.cls, (255, 255, 255))
        pts = [(int(x0 + px * sx), int(y0 + py * sy)) for px, py in t.trail]
        for a, b in zip(pts, pts[1:]):
            cv2.line(frame, a, b, c, 1, cv2.LINE_AA)
        cx, cy = int(x0 + t.x * sx), int(y0 + t.y * sy)
        r = 14 if t.cls == 2 else 9
        cv2.rectangle(frame, (cx - r, cy - r), (cx + r, cy + r), c, 2)
        cv2.putText(frame, f"{names[t.cls][0].upper()}{t.track_id}", (cx + r + 2, cy - r),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
    # enlarged minimap panel on the right
    H, W = frame.shape[:2]
    mini = cv2.resize(frame[y0:y0 + h, x0:x0 + w], (panel, panel))
    frame[20:20 + panel, W - panel - 20:W - 20] = mini
    cv2.putText(frame, f"pipeline {fps_pipe:6.0f} FPS | end-to-end {fps_e2e:5.0f} FPS | tracks {len(tracks)}",
                (20, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--checkpoint", default="checkpoints/minimapnet.pt")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out", default="results/demo")
    ap.add_argument("--no-video", action="store_true", help="skip writing annotated.mp4 (faster)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    roi = tuple(cfg["video"]["minimap_roi"])
    S, names = cfg["model"]["input_size"], cfg["model"]["class_names"]
    video = args.video or "results/synthetic_1080p60.mp4"
    if not Path(video).exists():
        Path(video).parent.mkdir(parents=True, exist_ok=True)
        make_synthetic_video(video, num_frames=600, roi=roi)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ckpt = args.checkpoint if Path(args.checkpoint).exists() else None
    if ckpt is None:
        print(f"[warn] {args.checkpoint} not found: running with untrained weights (train first!)")
    cuda = torch.cuda.is_available()
    opts = PipelineOptions(device="cuda" if cuda else "cpu", fp16=cuda, fused_kernel=cuda, channels_last=cuda)
    pipe = build_pipeline(load_model(len(names), ckpt, "cpu"), cfg, opts, optimized=cuda,
                          max_batch=args.batch)
    reader = ThreadedVideoReader(video, batch_size=args.batch, max_frames=args.max_frames)
    writer = None if args.no_video else cv2.VideoWriter(
        str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), reader.fps, (reader.width, reader.height))
    tracker = MinimapTracker(**{k: cfg["tracker"][k] for k in ("max_dist", "max_age", "trail_len")})
    heat = np.zeros((2, S, S), np.float32)

    queued: deque = deque()

    def feed():
        for b in reader:
            queued.append(b)
            yield b

    rows, n, t_pipe = [], 0, 0.0
    t_start = time.perf_counter()
    t_last = t_start
    for dets in pipe.run(feed()):
        t_pipe += time.perf_counter() - t_last
        frames = queued.popleft()
        for frame, d in zip(frames, filter_dets(dets, cfg["inference"]["score_thresh"])):
            tracks = tracker.update(d)
            for t in tracks:
                rows.append((n, t.track_id, names[t.cls], round(t.x, 2), round(t.y, 2), round(t.score, 3)))
                if t.cls < 2:
                    heat[t.cls, int(np.clip(t.y, 0, S - 1)), int(np.clip(t.x, 0, S - 1))] += 1
            n += 1
            if writer is not None:
                fps_e2e = n / (time.perf_counter() - t_start)
                writer.write(draw(frame, tracks, roi, S, names, n / max(t_pipe, 1e-9), fps_e2e))
        t_last = time.perf_counter()
    total = time.perf_counter() - t_start
    if writer is not None:
        writer.release()

    with open(out / "tracks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "track_id", "class", "x", "y", "score"])
        w.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for i, (ax, title, cmap) in enumerate(zip(axes, ["Allies", "Enemies"], ["GnBu", "OrRd"])):
        ax.imshow(cv2.GaussianBlur(heat[i], (0, 0), 3), cmap=cmap)
        ax.set_title(f"{title}: minimap occupancy")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "heatmap.png", dpi=150)
    print(f"{n} frames | pipeline-only {n / max(t_pipe, 1e-9):.1f} FPS | end-to-end {n / total:.1f} FPS")
    print(f"wrote {out}/tracks.csv, heatmap.png" + ("" if args.no_video else ", annotated.mp4"))


if __name__ == "__main__":
    main()
