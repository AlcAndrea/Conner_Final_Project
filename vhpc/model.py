"""MinimapNet: a small anchor-free (CenterNet-style) detector for minimap icons.

Why anchor-free heatmaps instead of YOLO/Faster R-CNN?
  * Minimap icons are tiny, roughly fixed-size points -> a per-pixel heatmap fits naturally.
  * Decoding is a 3x3 max-pool + top-k, which runs ENTIRELY on the GPU. No CPU-side NMS,
    so the only device->host transfer per batch is a tiny [B, K, 4] tensor.
  * Fully convolutional = dense, regular compute that maps well to Tensor Cores in FP16.

Backbone: ResNet-18 (first 3 stages) + a light FPN that fuses back to stride 4.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def _head(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64, cout, 1))


class MinimapNet(nn.Module):
    def __init__(self, num_classes: int = 3, pretrained: bool = False):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
        r = torchvision.models.resnet18(weights=weights)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)   # stride 4
        self.layer1, self.layer2, self.layer3 = r.layer1, r.layer2, r.layer3  # 4, 8, 16
        self.lat1 = nn.Conv2d(64, 128, 1)
        self.lat2 = nn.Conv2d(128, 128, 1)
        self.lat3 = nn.Conv2d(256, 128, 1)
        self.smooth = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.hm_head = _head(128, num_classes)
        self.off_head = _head(128, 2)
        nn.init.constant_(self.hm_head[-1].bias, -2.19)  # prior p=0.1 -> stable focal loss start

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c1 = self.layer1(self.stem(x))
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        p = self.lat3(c3)
        p = F.interpolate(p, size=c2.shape[-2:], mode="nearest") + self.lat2(c2)
        p = F.interpolate(p, size=c1.shape[-2:], mode="nearest") + self.lat1(c1)
        p = self.smooth(p)
        return self.hm_head(p), self.off_head(p)  # heatmap LOGITS, sub-pixel offsets


@torch.no_grad()
def decode(hm_logits: torch.Tensor, offset: torch.Tensor, k: int, stride: int) -> torch.Tensor:
    """GPU-side decode. Returns [B, K, 4] float32: (x, y, score, cls) in input pixels.
    Callers threshold on score after the (single, small) device->host copy."""
    B, C, H, W = hm_logits.shape
    hm = torch.sigmoid(hm_logits.float())
    peaks = hm * (F.max_pool2d(hm, 3, stride=1, padding=1) == hm)   # 3x3 "NMS"
    scores, idx = peaks.reshape(B, -1).topk(k)  # reshape: outputs may be channels_last
    cls = torch.div(idx, H * W, rounding_mode="floor")
    pix = idx % (H * W)
    ys = torch.div(pix, W, rounding_mode="floor")
    xs = pix % W
    off = offset.float().reshape(B, 2, -1)
    ox = off[:, 0].gather(1, pix)
    oy = off[:, 1].gather(1, pix)
    x = (xs.float() + ox) * stride
    y = (ys.float() + oy) * stride
    return torch.stack([x, y, scores, cls.float()], dim=-1)


def focal_loss(hm_logits: torch.Tensor, target: torch.Tensor, alpha: float = 2.0, beta: float = 4.0):
    """CenterNet penalty-reduced focal loss (computed in fp32 for stability under AMP)."""
    pred = torch.sigmoid(hm_logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    neg = 1.0 - pos
    pos_loss = torch.log(pred) * (1 - pred) ** alpha * pos
    neg_loss = torch.log(1 - pred) * pred ** alpha * (1 - target) ** beta * neg
    num_pos = pos.sum().clamp(min=1.0)
    return -(pos_loss.sum() + neg_loss.sum()) / num_pos


def offset_loss(off_pred: torch.Tensor, off_target: torch.Tensor, mask: torch.Tensor):
    m = mask.unsqueeze(1)
    return (F.l1_loss(off_pred.float() * m, off_target * m, reduction="sum") / m.sum().clamp(min=1.0))


def load_model(num_classes: int, checkpoint: str | None, device: str, pretrained: bool = False) -> MinimapNet:
    model = MinimapNet(num_classes, pretrained=pretrained and checkpoint is None)
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"] if "model" in state else state)
    return model.to(device).eval()
