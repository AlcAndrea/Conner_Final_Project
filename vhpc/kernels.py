"""Custom CUDA kernel: fused crop + bilinear resize + normalize + uint8->fp16 + HWC->CHW.

The "PyTorch reference" preprocessing launches ~6 separate kernels
(slice/permute copy, cast to float, divide, interpolate, subtract, divide, cast to half),
and every one of them reads and writes a full tensor in GPU global memory.
Preprocessing is memory-bound, so those extra round trips are pure waste.

The fused kernel reads each needed uint8 source pixel once and writes each fp16
output value once: one launch, minimal DRAM traffic. Compare them with
`python scripts/benchmark.py --kernel-bench` and inspect with Nsight Compute.

The extension is JIT-compiled on first use with torch.utils.cpp_extension.load_inline
(needs nvcc / CUDA toolkit matching your PyTorch build). If compilation fails, we fall back
to the PyTorch reference so the rest of the pipeline still runs.
"""
from __future__ import annotations

import os
import warnings

import torch
import torch.nn.functional as F

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

__global__ void crop_resize_norm_kernel(
    const uint8_t* __restrict__ src, __half* __restrict__ dst,
    int H, int W, int x0, int y0, int cw, int ch, int S,
    float m0, float m1, float m2, float is0, float is1, float is2)
{
    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int oy = blockIdx.y * blockDim.y + threadIdx.y;
    const int b  = blockIdx.z;
    if (ox >= S || oy >= S) return;

    // Same sampling convention as F.interpolate(mode='bilinear', align_corners=False)
    float sx = (ox + 0.5f) * ((float)cw / S) - 0.5f;
    float sy = (oy + 0.5f) * ((float)ch / S) - 0.5f;
    sx = fminf(fmaxf(sx, 0.f), (float)(cw - 1));
    sy = fminf(fmaxf(sy, 0.f), (float)(ch - 1));
    const int xl = (int)sx, yl = (int)sy;
    const int xh = min(xl + 1, cw - 1), yh = min(yl + 1, ch - 1);
    const float ax = sx - xl, ay = sy - yl;

    const uint8_t* img = src + (size_t)b * H * W * 3;
    const uint8_t* p00 = img + ((size_t)(y0 + yl) * W + (x0 + xl)) * 3;
    const uint8_t* p01 = img + ((size_t)(y0 + yl) * W + (x0 + xh)) * 3;
    const uint8_t* p10 = img + ((size_t)(y0 + yh) * W + (x0 + xl)) * 3;
    const uint8_t* p11 = img + ((size_t)(y0 + yh) * W + (x0 + xh)) * 3;

    const float mean[3] = {m0, m1, m2};
    const float istd[3] = {is0, is1, is2};
    const size_t plane = (size_t)S * S;
    __half* out = dst + (size_t)b * 3 * plane + (size_t)oy * S + ox;

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        float top = (1.f - ax) * p00[c] + ax * p01[c];
        float bot = (1.f - ax) * p10[c] + ax * p11[c];
        float v = ((1.f - ay) * top + ay * bot) * (1.f / 255.f);
        out[c * plane] = __float2half((v - mean[c]) * istd[c]);
    }
}

torch::Tensor fused_preprocess(torch::Tensor src, int64_t x0, int64_t y0, int64_t cw, int64_t ch,
                               int64_t S, std::vector<double> mean, std::vector<double> std) {
    TORCH_CHECK(src.is_cuda(), "src must be a CUDA tensor");
    TORCH_CHECK(src.scalar_type() == torch::kUInt8, "src must be uint8");
    TORCH_CHECK(src.dim() == 4 && src.size(3) == 3, "src must be [B, H, W, 3]");
    TORCH_CHECK(src.is_contiguous(), "src must be contiguous");
    const int B = src.size(0), H = src.size(1), W = src.size(2);
    TORCH_CHECK(x0 >= 0 && y0 >= 0 && x0 + cw <= W && y0 + ch <= H, "crop out of bounds");
    auto out = torch::empty({B, 3, S, S}, src.options().dtype(torch::kHalf));
    dim3 block(32, 8);
    dim3 grid((S + block.x - 1) / block.x, (S + block.y - 1) / block.y, B);
    crop_resize_norm_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        src.data_ptr<uint8_t>(), reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        H, W, (int)x0, (int)y0, (int)cw, (int)ch, (int)S,
        (float)mean[0], (float)mean[1], (float)mean[2],
        (float)(1.0 / std[0]), (float)(1.0 / std[1]), (float)(1.0 / std[2]));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_CPP_SRC = ("torch::Tensor fused_preprocess(torch::Tensor src, int64_t x0, int64_t y0, int64_t cw, "
            "int64_t ch, int64_t S, std::vector<double> mean, std::vector<double> std);")

_ext = None
_ext_failed = False


def _load_extension():
    global _ext, _ext_failed
    if _ext is not None or _ext_failed:
        return _ext
    try:
        from torch.utils.cpp_extension import load_inline
        _ext = load_inline(
            name="vhpc_fused_preprocess",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=["fused_preprocess"],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=os.environ.get("VHPC_VERBOSE_BUILD") == "1",
        )
    except Exception as e:  # noqa: BLE001 - any build failure -> fallback
        _ext_failed = True
        warnings.warn(f"Custom CUDA kernel failed to build, using PyTorch fallback: {e}")
    return _ext


def fused_available() -> bool:
    return torch.cuda.is_available() and _load_extension() is not None


def preprocess_reference(frames: torch.Tensor, roi, size: int, mean, std, dtype=torch.float16) -> torch.Tensor:
    """PyTorch-ops version (works on CPU and GPU). frames: uint8 [B, H, W, 3]."""
    x0, y0, w, h = roi
    x = frames[:, y0:y0 + h, x0:x0 + w, :].permute(0, 3, 1, 2).float().div_(255.0)
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    m = torch.tensor(mean, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device).view(1, 3, 1, 1)
    return ((x - m) / s).to(dtype)


def preprocess_fused(frames: torch.Tensor, roi, size: int, mean, std) -> torch.Tensor:
    ext = _load_extension()
    if ext is None:
        return preprocess_reference(frames, roi, size, mean, std, torch.float16)
    x0, y0, w, h = roi
    return ext.fused_preprocess(frames.contiguous(), x0, y0, w, h, size, list(mean), list(std))
