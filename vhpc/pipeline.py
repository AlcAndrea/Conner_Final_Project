"""Inference pipelines: a naive baseline and an HPC-optimized GPU pipeline.

NaivePipeline (baseline, also used for CPU-only runs)
  decode -> CPU crop/resize/normalize (OpenCV/NumPy) -> pageable H2D copy (blocking)
  -> model -> decode -> blocking D2H

OptimizedPipeline
  * pinned (page-locked) host buffers  -> DMA transfers without a staging copy
  * a dedicated copy stream + double buffering -> H2D of batch i+1 overlaps compute of batch i
  * GPU preprocessing via the fused CUDA kernel (crop+resize+normalize+fp16 in one launch)
  * FP16 weights/activations (Tensor Cores), channels_last memory format, optional torch.compile
  * GPU-side decode (max-pool NMS + top-k) and one tiny async D2H copy per batch
  * NVTX ranges around each stage so Nsight Systems shows a labeled timeline
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Iterable, Iterator

import cv2
import numpy as np
import torch

from .kernels import preprocess_fused, preprocess_reference
from .model import decode


@dataclass
class PipelineOptions:
    device: str = "cuda"
    fp16: bool = True
    fused_kernel: bool = True
    channels_last: bool = True
    compile: bool = False
    transfer: str = "crop"      # "crop": slice the ROI on CPU before upload; "full": upload whole frames


@contextlib.contextmanager
def nvtx(name: str):
    if torch.cuda.is_available():
        torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            torch.cuda.nvtx.range_pop()
    else:
        yield


def prepare_model(model: torch.nn.Module, opts: PipelineOptions) -> torch.nn.Module:
    model = model.to(opts.device).eval()
    if opts.fp16 and opts.device != "cpu":
        model = model.half()
    if opts.channels_last:
        model = model.to(memory_format=torch.channels_last)
    if opts.compile:
        model = torch.compile(model)
    return model


class NaivePipeline:
    def __init__(self, model, cfg: dict, opts: PipelineOptions, roi=None):
        if opts.device == "cpu":
            opts.fp16 = False
        self.opts, self.cfg = opts, cfg
        self.model = prepare_model(model, opts)
        self.roi = tuple(roi or cfg["video"]["minimap_roi"])
        m = cfg["model"]
        self.size, self.stride, self.k = m["input_size"], m["stride"], cfg["inference"]["max_dets"]
        self.mean = np.array(m["mean"], np.float32).reshape(1, 3, 1, 1)
        self.std = np.array(m["std"], np.float32).reshape(1, 3, 1, 1)
        self.bytes_h2d = 0

    def preprocess_cpu(self, frames: np.ndarray) -> np.ndarray:
        x0, y0, w, h = self.roi
        crops = [cv2.resize(f[y0:y0 + h, x0:x0 + w], (self.size, self.size), interpolation=cv2.INTER_LINEAR)
                 for f in frames]
        x = np.stack(crops).astype(np.float32).transpose(0, 3, 1, 2) / 255.0
        return np.ascontiguousarray((x - self.mean) / self.std)

    @torch.inference_mode()
    def __call__(self, frames: np.ndarray) -> np.ndarray:
        with nvtx("cpu_preprocess"):
            x = self.preprocess_cpu(frames)
        with nvtx("h2d"):
            t = torch.from_numpy(x).to(self.opts.device)
            self.bytes_h2d += x.nbytes
            if self.opts.fp16:
                t = t.half()
            if self.opts.channels_last:
                t = t.contiguous(memory_format=torch.channels_last)
        with nvtx("model"):
            hm, off = self.model(t)
        with nvtx("decode"):
            dets = decode(hm, off, self.k, self.stride)
        with nvtx("d2h"):
            return dets.cpu().numpy()

    def run(self, batches: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        for b in batches:
            yield self(b)


class OptimizedPipeline:
    def __init__(self, model, cfg: dict, opts: PipelineOptions, roi=None, max_batch: int = 64):
        assert opts.device.startswith("cuda") and torch.cuda.is_available(), "OptimizedPipeline needs CUDA"
        self.opts, self.cfg = opts, cfg
        self.model = prepare_model(model, opts)
        self.roi = tuple(roi or cfg["video"]["minimap_roi"])
        m = cfg["model"]
        self.size, self.stride, self.k = m["input_size"], m["stride"], cfg["inference"]["max_dets"]
        self.mean, self.std = list(m["mean"]), list(m["std"])
        self.max_batch = max_batch
        self.copy_stream = torch.cuda.Stream()
        self._bufs_ready = False
        self.bytes_h2d = 0

    # ---- buffers -------------------------------------------------------------------------
    def _alloc(self, frame_shape):
        H, W = frame_shape[:2]
        x0, y0, w, h = self.roi
        if self.opts.transfer == "crop":
            shape, self.dev_roi = (self.max_batch, h, w, 3), (0, 0, w, h)
        else:
            shape, self.dev_roi = (self.max_batch, H, W, 3), self.roi
        self.pinned = [torch.empty(shape, dtype=torch.uint8).pin_memory() for _ in range(2)]
        self.pinned_np = [p.numpy() for p in self.pinned]
        self.dev = [torch.empty(shape, dtype=torch.uint8, device="cuda") for _ in range(2)]
        self.out_pinned = [torch.empty((self.max_batch, self.k, 4), dtype=torch.float32).pin_memory()
                           for _ in range(2)]
        self.h2d_done = [torch.cuda.Event() for _ in range(2)]
        self.consumed = [torch.cuda.Event() for _ in range(2)]
        self.d2h_done = [torch.cuda.Event() for _ in range(2)]
        self._bufs_ready = True

    # ---- stages --------------------------------------------------------------------------
    def _upload(self, slot: int, frames: np.ndarray) -> int:
        n = len(frames)
        assert n <= self.max_batch, f"batch {n} > max_batch {self.max_batch}"
        self.h2d_done[slot].synchronize()   # host may now overwrite this pinned buffer
        self.d2h_done[slot].synchronize()   # ...and this slot's previous results were consumed
        with nvtx("host_stage"):
            if self.opts.transfer == "crop":
                x0, y0, w, h = self.roi
                np.copyto(self.pinned_np[slot][:n], frames[:, y0:y0 + h, x0:x0 + w])
            else:
                np.copyto(self.pinned_np[slot][:n], frames)
        with torch.cuda.stream(self.copy_stream), nvtx("h2d_async"):
            self.copy_stream.wait_event(self.consumed[slot])  # GPU finished reading dev[slot]
            self.dev[slot][:n].copy_(self.pinned[slot][:n], non_blocking=True)
            self.h2d_done[slot].record(self.copy_stream)
        self.bytes_h2d += self.pinned_np[slot][:n].nbytes
        return n

    @torch.inference_mode()
    def _compute(self, slot: int, n: int) -> None:
        stream = torch.cuda.current_stream()
        stream.wait_event(self.h2d_done[slot])
        src = self.dev[slot][:n]
        with nvtx("gpu_preprocess"):
            if self.opts.fused_kernel:
                x = preprocess_fused(src, self.dev_roi, self.size, self.mean, self.std)
                if not self.opts.fp16:
                    x = x.float()
            else:
                x = preprocess_reference(src, self.dev_roi, self.size, self.mean, self.std,
                                         torch.float16 if self.opts.fp16 else torch.float32)
            if self.opts.channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
        self.consumed[slot].record(stream)
        with nvtx("model"):
            hm, off = self.model(x)
        with nvtx("decode"):
            dets = decode(hm, off, self.k, self.stride)
        with nvtx("d2h_async"):
            self.out_pinned[slot][:n].copy_(dets, non_blocking=True)
            self.d2h_done[slot].record(stream)

    def _collect(self, slot: int, n: int) -> np.ndarray:
        self.d2h_done[slot].synchronize()
        return self.out_pinned[slot][:n].numpy().copy()

    def run(self, batches: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        pending: tuple[int, int] | None = None
        slot = 0
        for frames in batches:
            if not self._bufs_ready:
                self._alloc(frames.shape[1:])
            n = self._upload(slot, frames)       # async H2D for this batch...
            self._compute(slot, n)               # ...queued behind it on the compute stream
            if pending is not None:
                yield self._collect(*pending)    # CPU waits on the PREVIOUS batch only
            pending = (slot, n)
            slot ^= 1
        if pending is not None:
            yield self._collect(*pending)

    def __call__(self, frames: np.ndarray) -> np.ndarray:
        return next(iter(self.run([frames])))


def build_pipeline(model, cfg, opts: PipelineOptions, optimized: bool, roi=None, max_batch: int = 64):
    if optimized:
        return OptimizedPipeline(model, cfg, opts, roi=roi, max_batch=max_batch)
    return NaivePipeline(model, cfg, opts, roi=roi)


def filter_dets(dets: np.ndarray, thresh: float) -> list[np.ndarray]:
    """[B, K, 4] -> list of [N_i, 4] arrays with score >= thresh."""
    return [d[d[:, 2] >= thresh] for d in dets]
