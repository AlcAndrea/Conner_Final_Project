"""Profile the pipeline with the PyTorch Profiler and/or NVIDIA Nsight Systems.

PyTorch Profiler (Chrome/Perfetto trace + kernel table):
    python scripts/profile_pipeline.py --mode optimized
    python scripts/profile_pipeline.py --mode naive
    -> results/profile_<mode>/trace.json  (open in https://ui.perfetto.dev or chrome://tracing)
    -> results/profile_<mode>/top_kernels.txt

Nsight Systems (timeline with the NVTX ranges this code emits: h2d_async, gpu_preprocess, model, ...):
    nsys profile -t cuda,nvtx,osrt,cudnn,cublas --capture-range=cudaProfilerApi \
        -o results/nsys_optimized python scripts/profile_pipeline.py --mode optimized --nsys
    nsys-ui results/nsys_optimized.nsys-rep      (or: nsys stats results/nsys_optimized.nsys-rep)

Nsight Compute (per-kernel DRAM throughput / occupancy of the fused kernel):
    ncu --kernel-name regex:crop_resize_norm --launch-count 5 \
        --section SpeedOfLight --section MemoryWorkloadAnalysis \
        python scripts/profile_pipeline.py --mode optimized --nsys --batches 10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.profiler import ProfilerActivity, profile, schedule

from vhpc.config import load_config
from vhpc.model import load_model
from vhpc.pipeline import PipelineOptions, build_pipeline
from vhpc.synth import make_synthetic_video
from vhpc.video import iter_batches, load_frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--mode", choices=["naive", "optimized"], default="optimized")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--batches", type=int, default=30)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--nsys", action="store_true", help="only mark a cudaProfilerApi capture range")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("Profiling GPU kernels needs a CUDA GPU.")

    cfg = load_config(args.config)
    video = args.video or "results/synthetic_1080p60.mp4"
    if not Path(video).exists():
        Path(video).parent.mkdir(parents=True, exist_ok=True)
        make_synthetic_video(video, num_frames=600, roi=cfg["video"]["minimap_roi"])
    frames = load_frames(video, args.batch * args.batches)

    optimized = args.mode == "optimized"
    opts = PipelineOptions(device="cuda", fp16=not args.fp32, fused_kernel=optimized,
                           channels_last=optimized)
    pipe = build_pipeline(load_model(cfg["model"]["num_classes"], None, "cpu"), cfg, opts, optimized=optimized)
    for _ in pipe.run(iter_batches(frames[: args.batch * 5], args.batch)):  # warmup / JIT build
        pass
    torch.cuda.synchronize()

    if args.nsys:
        torch.cuda.profiler.start()
        for _ in pipe.run(iter_batches(frames, args.batch)):
            pass
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        print("nsys capture range finished")
        return

    out = Path(f"results/profile_{args.mode}")
    out.mkdir(parents=True, exist_ok=True)
    sched = schedule(wait=2, warmup=3, active=8, repeat=1)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], schedule=sched,
                 record_shapes=True, profile_memory=True) as prof:
        for _ in pipe.run(iter_batches(frames, args.batch)):
            prof.step()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(out / "trace.json"))
    ka = prof.key_averages()
    table = None
    for key in ("self_cuda_time_total", "self_device_time_total"):  # name differs across torch versions
        try:
            table = ka.table(sort_by=key, row_limit=25)
            break
        except Exception:  # noqa: BLE001
            continue
    (out / "top_kernels.txt").write_text(table or str(ka))
    print(table)
    print(f"\nTrace: {out / 'trace.json'}   (open in https://ui.perfetto.dev)")


if __name__ == "__main__":
    main()
