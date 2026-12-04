"""CPU vs GPU benchmark ladder: each rung adds one optimization so you can attribute speedup.

    python scripts/benchmark.py                       # synthetic 1080p60 video, all modes
    python scripts/benchmark.py --video my_vod.mp4    # your own footage
    python scripts/benchmark.py --sweep-batch 1 2 4 8 16 32 64
    python scripts/benchmark.py --kernel-bench        # fused CUDA kernel vs PyTorch ops + PCIe copies

Outputs: results/benchmark.csv, results/batch_sweep.csv, results/kernel_bench.csv, results/system.json
Then: python scripts/plot_results.py
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from vhpc.config import load_config
from vhpc.gpu_monitor import GPUMonitor
from vhpc.kernels import fused_available, preprocess_fused, preprocess_reference
from vhpc.model import load_model
from vhpc.pipeline import PipelineOptions, build_pipeline
from vhpc.synth import make_synthetic_video
from vhpc.video import iter_batches, load_frames

# The optimization ladder. Each rung changes ONE thing vs. the previous rung.
MODES = [
    # name                       device  batch fp16   optimized fused  ch_last compile
    ("1_cpu_fp32_b1",            "cpu",  1,    False, False,    False, False,  False),
    ("2_gpu_fp32_b1_naive",      "cuda", 1,    False, False,    False, False,  False),
    ("3_gpu_fp32_b16_batched",   "cuda", 16,   False, False,    False, False,  False),
    ("4_gpu_fp16_b16",           "cuda", 16,   True,  False,    False, False,  False),
    ("5_gpu_fp16_b16_chlast",    "cuda", 16,   True,  False,    False, True,   False),
    ("6_gpu_fp16_b16_pinned_async", "cuda", 16, True, True,     False, True,   False),
    ("7_gpu_fp16_b16_fusedkernel",  "cuda", 16, True, True,     True,  True,   False),
    ("8_gpu_fp16_b16_compiled",     "cuda", 16, True, True,     True,  True,   True),
]


def get_frames(args, cfg) -> np.ndarray:
    path = args.video
    if path is None:
        path = "results/synthetic_1080p60.mp4"
        if not Path(path).exists():
            print(f"Generating synthetic 1080p60 test video -> {path}")
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            make_synthetic_video(path, num_frames=max(args.frames, 600), roi=cfg["video"]["minimap_roi"])
    print(f"Decoding up to {args.frames} frames from {path} ...")
    frames = load_frames(path, args.frames)
    print(f"  frames: {frames.shape}  ({frames.nbytes / 2**30:.2f} GiB in RAM)")
    return frames


def time_pipeline(pipe, frames, batch, warmup_batches=5, device="cuda"):
    frames = frames[: max(batch, len(frames) // batch * batch)]  # equal batches (no recompiles)
    warm = frames[: batch * warmup_batches]
    for _ in pipe.run(iter_batches(warm, batch)):
        pass
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    pipe.bytes_h2d = 0
    lat = []
    mon = GPUMonitor()
    with mon:
        t0 = last = time.perf_counter()
        n_out = 0
        for out in pipe.run(iter_batches(frames, batch)):
            now = time.perf_counter()
            lat.append((now - last) * 1000)
            last = now
            n_out += len(out)
        if device == "cuda":
            torch.cuda.synchronize()
        total = time.perf_counter() - t0
    assert n_out == len(frames)
    res = {
        "frames": len(frames), "seconds": total, "fps": len(frames) / total,
        "ms_per_frame": 1000 * total / len(frames),
        "batch_ms_p50": float(np.percentile(lat, 50)), "batch_ms_p95": float(np.percentile(lat, 95)),
        "h2d_GBps": pipe.bytes_h2d / total / 1e9,
        "peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
    }
    if device == "cuda":
        res.update(mon.summary())
    else:
        res.update(gpu_util_pct=None, mem_bw_util_pct=None, nvml_mem_used_mb=None)
    return res


def run_mode(spec, cfg, frames, args):
    name, device, batch, fp16, optimized, fused, ch_last, comp = spec
    if device == "cuda" and not torch.cuda.is_available():
        print(f"[skip] {name}: no CUDA device")
        return None
    if fused and not fused_available():
        print(f"[note] {name}: custom kernel unavailable -> PyTorch fallback preprocessing")
    f = frames[: args.cpu_frames] if device == "cpu" else frames
    model = load_model(cfg["model"]["num_classes"], args.checkpoint, "cpu")
    opts = PipelineOptions(device=device, fp16=fp16, fused_kernel=fused, channels_last=ch_last,
                           compile=comp, transfer=args.transfer)
    pipe = build_pipeline(model, cfg, opts, optimized=optimized, max_batch=max(batch, 64))
    print(f"[run ] {name:30s} ({len(f)} frames) ...", flush=True)
    try:
        r = time_pipeline(pipe, f, batch, device=device)
    except Exception as e:  # e.g. torch.compile without Triton on Windows
        msg = str(e).strip().splitlines()[0][:160] if str(e).strip() else type(e).__name__
        print(f"[skip] {name}: failed -> {msg}")
        del pipe, model
        if device == "cuda":
            torch.cuda.empty_cache()
        return None
    r.update(mode=name, device=device, batch=batch, fp16=fp16, optimized=optimized,
             fused_kernel=fused, channels_last=ch_last, compiled=comp)
    print(f"       {r['fps']:9.1f} FPS | {r['ms_per_frame']:.3f} ms/frame | "
          f"GPU util {r['gpu_util_pct'] if r['gpu_util_pct'] is not None else '-'}")
    del pipe, model
    if device == "cuda":
        torch.cuda.empty_cache()
    return r


def kernel_bench(cfg, iters=200, batch=16):
    """Fused CUDA preprocessing kernel vs. PyTorch-op chain, plus pageable vs pinned PCIe copies."""
    out = []
    m = cfg["model"]
    roi, S = tuple(cfg["video"]["minimap_roi"]), m["input_size"]
    frames = torch.randint(0, 256, (batch, 1080, 1920, 3), dtype=torch.uint8, device="cuda")
    useful_bytes = batch * (roi[2] * roi[3] * 3 + 3 * S * S * 2)  # min read + write

    def cuda_time(fn):
        for _ in range(10):
            fn()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(); s.record()
        for _ in range(iters):
            fn()
        e.record(); torch.cuda.synchronize()
        return s.elapsed_time(e) / iters  # ms

    ref = lambda: preprocess_reference(frames, roi, S, m["mean"], m["std"], torch.float16)  # noqa: E731
    fus = lambda: preprocess_fused(frames, roi, S, m["mean"], m["std"])  # noqa: E731
    if fused_available():
        err = (ref().float() - fus().float()).abs().max().item()
        print(f"  fused vs reference max abs diff: {err:.4f} (fp16 rounding level expected)")
    for name, fn in [("preprocess_pytorch_ops", ref), ("preprocess_fused_cuda", fus)]:
        ms = cuda_time(fn)
        out.append({"test": name, "ms": ms, "GBps_effective": useful_bytes / (ms / 1e3) / 1e9})
        print(f"  {name:28s} {ms:8.4f} ms/batch  {out[-1]['GBps_effective']:8.1f} GB/s effective")

    # PCIe host->device: pageable vs pinned, full 1080p frame vs minimap crop
    for label, shape in [("full_1080p", (batch, 1080, 1920, 3)), ("minimap_crop", (batch, roi[3], roi[2], 3))]:
        dev = torch.empty(shape, dtype=torch.uint8, device="cuda")
        for mem in ("pageable", "pinned"):
            host = torch.empty(shape, dtype=torch.uint8)
            if mem == "pinned":
                host = host.pin_memory()
            ms = cuda_time(lambda: dev.copy_(host, non_blocking=(mem == "pinned")))
            gbps = host.numel() / (ms / 1e3) / 1e9
            out.append({"test": f"h2d_{label}_{mem}", "ms": ms, "GBps_effective": gbps})
            print(f"  h2d {label:13s} {mem:8s} {ms:8.3f} ms/batch  {gbps:6.1f} GB/s")
    return out


def write_csv(rows, path):
    rows = [r for r in rows if r]
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--checkpoint", default=None, help="weights don't affect speed; optional")
    ap.add_argument("--frames", type=int, default=1200)
    ap.add_argument("--cpu-frames", type=int, default=120, help="CPU is slow; time fewer frames")
    ap.add_argument("--cpu-threads", type=int, default=None)
    ap.add_argument("--transfer", choices=["crop", "full"], default="crop")
    ap.add_argument("--modes", nargs="*", default=None, help="subset of mode names (prefix match)")
    ap.add_argument("--sweep-batch", nargs="*", type=int, default=None)
    ap.add_argument("--kernel-bench", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    cfg = load_config(args.config)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.cpu_threads:
        torch.set_num_threads(args.cpu_threads)
    torch.backends.cudnn.benchmark = True

    system = {"gpu": GPUMonitor.device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
              "cpu": platform.processor() or platform.machine(), "cpu_threads": torch.get_num_threads(),
              "python": platform.python_version()}
    print(json.dumps(system, indent=2))
    with open(f"{args.out}/system.json", "w") as f:
        json.dump(system, f, indent=2)

    if args.kernel_bench:
        if not torch.cuda.is_available():
            sys.exit("--kernel-bench needs a CUDA GPU")
        write_csv(kernel_bench(cfg), f"{args.out}/kernel_bench.csv")
        return

    frames = get_frames(args, cfg)

    if args.sweep_batch:
        rows = []
        for b in args.sweep_batch:
            spec = (f"sweep_b{b}", "cuda", b, True, True, True, True, False)
            r = run_mode(spec, cfg, frames, args)
            rows.append(r)
        write_csv(rows, f"{args.out}/batch_sweep.csv")
        return

    modes = [m for m in MODES if not args.modes or any(m[0].startswith(p) for p in args.modes)]
    rows = [run_mode(spec, cfg, frames, args) for spec in modes]
    base = next((r for r in rows if r and r["device"] == "cpu"), None)
    for r in rows:
        if r:
            r["speedup_vs_cpu"] = r["fps"] / base["fps"] if base else None
            r["realtime_60fps"] = r["fps"] >= 60
    write_csv(rows, f"{args.out}/benchmark.csv")

    print("\n{:32s} {:>10s} {:>10s} {:>9s}".format("mode", "FPS", "speedup", "GPU%"))
    for r in rows:
        if r:
            sp = f"{r['speedup_vs_cpu']:.1f}x" if r.get("speedup_vs_cpu") else "-"
            gu = f"{r['gpu_util_pct']:.0f}" if r.get("gpu_util_pct") is not None else "-"
            print(f"{r['mode']:32s} {r['fps']:10.1f} {sp:>10s} {gu:>9s}")


if __name__ == "__main__":
    main()
