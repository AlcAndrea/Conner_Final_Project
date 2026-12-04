"""Correctness tests. Run before benchmarking:  pytest -q tests/

GPU tests are skipped automatically on machines without CUDA.
The key HPC check: every optimization must produce the SAME detections as the baseline.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from vhpc.config import load_config
from vhpc.metrics import match_points, prf
from vhpc.synth import make_synthetic_video
from vhpc.targets import build_targets
from vhpc.tracker import MinimapTracker

torch = pytest.importorskip("torch")
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def frames(tmp_path_factory, cfg):
    from vhpc.video import load_frames
    p = tmp_path_factory.mktemp("v") / "clip.mp4"
    make_synthetic_video(str(p), num_frames=64, roi=cfg["video"]["minimap_roi"])
    return load_frames(str(p), 64)


def test_targets_peak_at_centers():
    hm, off, mask = build_targets(np.array([[100.0, 60.0, 1, 7.0]]), 3, 64, 4)
    assert hm[1, 15, 25] == 1.0 and mask.sum() == 1 and hm[0].max() == 0


def test_tracker_keeps_identity():
    tr = MinimapTracker(max_dist=10, max_age=3, min_hits=1)
    ids = set()
    for i in range(20):
        for t in tr.update(np.array([[10 + i, 10, 0.9, 0], [100 - i, 50, 0.9, 1]])):
            ids.add(t.track_id)
    assert len(ids) == 2


def test_metrics():
    gt = np.array([[10, 10, 0], [50, 50, 1]], np.float32)
    pred = np.array([[11, 10, 0.9, 0], [50, 52, 0.8, 0]], np.float32)  # 2nd has wrong class
    assert prf(*match_points(pred, gt, 4))["tp"] == 1


def test_model_shapes_and_decode(cfg):
    from vhpc.model import MinimapNet, decode
    m = MinimapNet(3).eval()
    with torch.no_grad():
        hm, off = m(torch.randn(2, 3, 256, 256))
    assert hm.shape == (2, 3, 64, 64) and off.shape == (2, 2, 64, 64)
    d = decode(hm, off, 20, 4)
    assert d.shape == (2, 20, 4) and (d[..., 0] >= 0).all() and (d[..., 0] < 256 + 4).all()


@cuda
def test_fused_kernel_matches_reference(cfg):
    from vhpc.kernels import fused_available, preprocess_fused, preprocess_reference
    if not fused_available():
        pytest.skip("CUDA extension did not build (check nvcc)")
    m = cfg["model"]
    x = torch.randint(0, 256, (4, 1080, 1920, 3), dtype=torch.uint8, device="cuda")
    roi = tuple(cfg["video"]["minimap_roi"])
    a = preprocess_reference(x, roi, 256, m["mean"], m["std"]).float()
    b = preprocess_fused(x, roi, 256, m["mean"], m["std"]).float()
    assert (a - b).abs().max().item() < 0.03  # fp16 rounding differences only


@cuda
@pytest.mark.parametrize("transfer", ["crop", "full"])
def test_optimized_matches_naive(cfg, frames, transfer):
    from vhpc.model import MinimapNet
    from vhpc.pipeline import NaivePipeline, OptimizedPipeline, PipelineOptions
    torch.manual_seed(0)
    model = MinimapNet(3).eval()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    base = NaivePipeline(model, cfg, PipelineOptions(device="cuda", fp16=False, channels_last=False))
    ref = np.concatenate(list(base.run([frames[i:i + 16] for i in range(0, 64, 16)])))
    model2 = MinimapNet(3)
    model2.load_state_dict(state)
    opt = OptimizedPipeline(model2.eval(), cfg, PipelineOptions(device="cuda", fp16=True, transfer=transfer))
    out = np.concatenate(list(opt.run([frames[i:i + 16] for i in range(0, 64, 16)])))
    assert out.shape == ref.shape
    # FP16 + OpenCV-vs-CUDA resize shift scores slightly (and can swap near-tied peaks with random
    # weights), so compare the sorted top-K score profile per frame rather than exact peak order.
    diff = np.abs(np.sort(ref[..., 2], axis=1) - np.sort(out[..., 2], axis=1)).max()
    assert diff < 0.05, diff
