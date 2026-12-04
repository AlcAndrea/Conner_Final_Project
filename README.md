# GPU-Accelerated Object Detection & Minimap Tracking for Valorant Gameplay Footage

**Course:** High Performance Computing · **Category:** Software-Based / GPU-Accelerated Computer Vision

A custom PyTorch + CUDA inference pipeline that finds agents (ally / enemy) and smoke utility on the
Valorant minimap frame by frame, tracks them over time, and is benchmarked step by step from a
CPU-only baseline up to a fully optimized GPU pipeline (batching, FP16, channels-last, pinned memory +
async copy streams, a hand-written fused CUDA kernel, and `torch.compile`).

> Scope note: this analyzes **recorded** footage (VODs / match replays) offline. It is not an in-game
> overlay and never touches the game client.

---

## 1. Pipeline architecture

```
 ┌──────────────┐   ┌──────────────┐   ┌───────────────┐   ┌──────────────────┐   ┌─────────────┐   ┌──────────┐
 │ Video decode │──▶│ Pinned host  │──▶│ Async H2D on  │──▶│ Fused CUDA kernel│──▶│ MinimapNet  │──▶│ GPU decode│
 │ (CPU thread) │   │ buffer (x2)  │   │ copy stream   │   │ crop+resize+norm │   │ FP16, NHWC  │   │ NMS+top-K │
 └──────────────┘   └──────────────┘   └───────────────┘   │ +fp16+HWC→CHW    │   └─────────────┘   └─────┬────┘
        ▲ producer/consumer queue        double buffering:  └──────────────────┘                          │ tiny D2H
        │                                batch i+1 uploads while batch i computes                         ▼
                                                                                      ┌───────────────────────────┐
                                                                                      │ CPU tracker (greedy NN),  │
                                                                                      │ CSV export, heatmap, video│
                                                                                      └───────────────────────────┘
```

| Stage | File | HPC idea it demonstrates |
|---|---|---|
| Threaded decode | `vhpc/video.py` | Producer/consumer overlap of I/O and compute |
| Pinned buffers + copy stream | `vhpc/pipeline.py` (`OptimizedPipeline`) | DMA transfers, CUDA streams/events, double buffering |
| Fused preprocessing kernel | `vhpc/kernels.py` | Kernel fusion for a memory-bound op; custom CUDA C++ via `load_inline` |
| MinimapNet detector | `vhpc/model.py` | Dense conv workload on Tensor Cores (FP16), channels-last layout |
| GPU-side decode | `vhpc/model.py` (`decode`) | Keep data on device; one small D2H per batch instead of CPU NMS |
| Tracker | `vhpc/tracker.py` | Keep the serial part tiny (Amdahl's law) |
| Profiling | `scripts/profile_pipeline.py` | PyTorch Profiler, NVTX ranges for Nsight Systems, Nsight Compute |

---

## 2. Setup

You need an NVIDIA GPU with a recent driver. No GPU at home? Google Colab (T4) or your university
cluster works. On Colab, the PyTorch Profiler works; Nsight Systems may need a manual install.

```bash
# 1) PyTorch with CUDA (pick the command for your CUDA version at pytorch.org/get-started/locally)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# 2) Everything else
pip install -r requirements.txt
# 3) For the custom CUDA kernel you need nvcc (CUDA toolkit) matching torch.version.cuda.
#    If it can't build, the pipeline automatically falls back to PyTorch ops and prints a warning.
nvcc --version
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
```

Run the correctness tests first (the fused kernel must match the reference; the optimized pipeline must
match the baseline):

```bash
pytest -q tests/
```

---

## 3. Run order (what to do, in order)

```bash
# A. Synthetic assets (a 1080p60 "gameplay" clip with a moving minimap + training sample grid)
python scripts/make_synthetic.py --frames 600

# B. Train the detector on synthetic minimaps (~10-20 min on a mid-range GPU)
python scripts/train.py --steps 4000 --out checkpoints/minimapnet.pt

# C. (Recommended) Real footage: calibrate the minimap box, export crops, label, fine-tune
python scripts/calibrate_roi.py --video my_vod.mp4 --time 30          # check results/roi_check.png
python scripts/extract_crops.py --video my_vod.mp4 --every 30         # -> data/real_crops/images
#   label 150-300 crops in Roboflow/CVAT (classes: 0 ally, 1 enemy, 2 smoke), export "YOLO" txt
#   into data/real_crops/labels/, then:
python scripts/train.py --real-dir data/real_crops --init checkpoints/minimapnet.pt --steps 2000

# D. Benchmarks (the core HPC results)
python scripts/benchmark.py --video my_vod.mp4                         # optimization ladder
python scripts/benchmark.py --video my_vod.mp4 --sweep-batch 1 2 4 8 16 32 64
python scripts/benchmark.py --kernel-bench                             # fused kernel + PCIe test
python scripts/benchmark.py --video my_vod.mp4 --transfer full         # ablation: upload full frames
python scripts/plot_results.py                                         # -> results/figures/*.png

# E. Profiling
python scripts/profile_pipeline.py --mode naive
python scripts/profile_pipeline.py --mode optimized                    # open trace.json in ui.perfetto.dev
nsys profile -t cuda,nvtx,osrt,cudnn,cublas --capture-range=cudaProfilerApi \
    -o results/nsys_optimized python scripts/profile_pipeline.py --mode optimized --nsys
ncu --kernel-name regex:crop_resize_norm --launch-count 5 --section SpeedOfLight \
    --section MemoryWorkloadAnalysis python scripts/profile_pipeline.py --mode optimized --nsys --batches 10

# F. Demo video for the presentation
python scripts/run_demo.py --video my_vod.mp4 --checkpoint checkpoints/minimapnet.pt
#   -> results/demo/annotated.mp4, tracks.csv, heatmap.png
```

Leave out `--video` anywhere to use the synthetic clip.

---

## 4. The optimization ladder (what `benchmark.py` measures)

Each rung changes **one** thing, so the speedup of every technique can be attributed:

| # | Mode | What changes | Why it should help |
|---|---|---|---|
| 1 | `cpu_fp32_b1` | CPU only, one frame at a time | Baseline |
| 2 | `gpu_fp32_b1_naive` | Model on GPU; CPU preprocessing, blocking pageable copies | Massive parallel conv compute |
| 3 | `gpu_fp32_b16_batched` | Batch 16 frames | Amortizes kernel-launch + Python overhead, fills the SMs |
| 4 | `gpu_fp16_b16` | Half precision | Tensor Cores, half the memory traffic |
| 5 | `gpu_fp16_b16_chlast` | NHWC memory layout | Layout cuDNN's Tensor-Core kernels prefer (fewer transposes) |
| 6 | `gpu_fp16_b16_pinned_async` | Pinned memory, copy stream, double buffering, GPU preprocessing | Overlaps PCIe transfers with compute; removes CPU preprocessing |
| 7 | `gpu_fp16_b16_fusedkernel` | Custom fused CUDA preprocessing kernel | ~6 memory-bound kernels → 1 |
| 8 | `gpu_fp16_b16_compiled` | `torch.compile` | Operator fusion inside the network |

**Metrics reported** (`results/benchmark.csv`), matching the proposal's evaluation plan:

* **FPS** and ms/frame; p50/p95 batch latency; whether it clears 60 FPS real-time
* **Speedup vs. CPU-only** execution
* **GPU utilization %** and **memory-bandwidth utilization %** (NVML sampling, `vhpc/gpu_monitor.py`)
* **Host→device data rate** (GB/s) and **peak GPU memory** (MiB)
* `--kernel-bench`: fused kernel vs. PyTorch ops (ms, effective GB/s) and pageable vs. pinned PCIe bandwidth
* Nsight Compute: DRAM throughput as % of peak for the custom kernel (exact memory-bandwidth number)

Detection quality is reported as precision / recall / F1 by center-distance matching (`vhpc/metrics.py`),
printed during training.

### Things worth discussing in the presentation
* **Amdahl's law:** once the GPU stages are fast, decode (CPU) and the tracker become the ceiling.
  `run_demo.py` prints *pipeline-only* vs *end-to-end* FPS to show exactly this.
  Stretch goal: GPU video decode with NVDEC (`torchvision.io.VideoReader` with the cuda backend or
  NVIDIA's PyNvVideoCodec) so frames never touch host memory.
* **Transfer what you need:** `--transfer crop` uploads only the 400×400 minimap (≈0.5 MB/frame) instead
  of the full 1080p frame (≈6.2 MB/frame), a ~13× cut in PCIe traffic. Run both and compare.
* **Batch size trade-off:** throughput rises then plateaus while latency and memory keep growing
  (`batch_sweep_*.png`). For live use you'd pick the smallest batch that still sustains 60 FPS.
* **Memory-bound vs. compute-bound:** preprocessing is memory-bound (fusion helps); the CNN is
  compute-bound (FP16/Tensor Cores help). Nsight Compute's Speed-of-Light section shows which is which.

---

## 5. Results table template

Fill this in from `results/benchmark.csv` (GPU model and CPU from `results/system.json`):

| Mode | FPS | Speedup vs CPU | GPU util % | Mem-BW util % | Peak mem (MiB) |
|---|---:|---:|---:|---:|---:|
| CPU FP32 b1 | | 1.0× | — | — | — |
| GPU FP32 b1 naive | | | | | |
| GPU FP32 b16 | | | | | |
| GPU FP16 b16 | | | | | |
| + channels-last | | | | | |
| + pinned/async | | | | | |
| + fused kernel | | | | | |
| + torch.compile | | | | | |

---

## 6. Suggested presentation outline (10–12 slides)

1. **Title**: project name, your name, course
2. **Problem**: 1080p60 esports footage = 60 frames/s × 6.2 MB = ~370 MB/s of pixels; analysts want positions + utility per frame
3. **Why it's an HPC problem**: dense pixel math + CNN inference per frame; CPU can't keep up (show CPU FPS)
4. **Pipeline architecture**: the diagram in §1
5. **Detector**: MinimapNet (ResNet-18 + FPN, heatmap head), synthetic data + real fine-tuning, sample image (`results/synthetic_samples.png`)
6. **Optimization ladder**: the table in §4
7. **Result: throughput**: `fps_by_mode.png` + `speedup_vs_cpu.png`
8. **Result: GPU utilization & memory**: `gpu_utilization.png`, `h2d_bandwidth.png`
9. **Custom CUDA kernel**: code snippet + `kernel_preprocess.png` + Nsight Compute DRAM %
10. **Profiling**: Nsight Systems timeline screenshot, naive (gaps between kernels) vs optimized (overlapped copy/compute)
11. **Demo**: `annotated.mp4` clip + `heatmap.png`
12. **Lessons & future work**: Amdahl's law / NVDEC, TensorRT INT8, multi-stream for several VODs at once

---

## 7. Project layout

```
configs/default.yaml        ROI, model, inference, tracker, training settings
vhpc/
  video.py                  threaded decoder, batching
  synth.py                  synthetic minimap + 1080p video generator
  data.py                   training dataset (synthetic + YOLO-format real crops)
  targets.py                CenterNet heatmap/offset targets
  model.py                  MinimapNet, GPU decode, losses
  kernels.py                fused CUDA preprocessing kernel (+ PyTorch reference)
  pipeline.py               NaivePipeline / OptimizedPipeline (streams, pinned memory, NVTX)
  tracker.py                multi-object tracker
  metrics.py                precision / recall / F1
  gpu_monitor.py            NVML utilization sampler
scripts/
  make_synthetic.py  train.py  benchmark.py  profile_pipeline.py
  plot_results.py    run_demo.py  calibrate_roi.py  extract_crops.py
tests/test_pipeline.py      correctness tests (kernel == reference, optimized == baseline)
```

## 8. Known limitations
* The detector is bootstrapped on synthetic minimaps; real accuracy depends on fine-tuning with your
  own labeled crops (minimap appearance varies by map, zoom setting, and streamer overlay).
* Minimap ROI is fixed per video; recalibrate if the HUD scale or resolution changes.
* Agent identity (which agent) is not classified, only team; adding agent classes is a natural extension.
