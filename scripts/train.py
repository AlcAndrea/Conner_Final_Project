"""Train MinimapNet on synthetic minimaps (+ optional real labeled crops).

Uses mixed precision (torch.amp) and channels_last on GPU, so training itself
also benefits from Tensor Cores.

    python scripts/train.py --steps 4000 --out checkpoints/minimapnet.pt
    python scripts/train.py --real-dir data/real_crops --init checkpoints/minimapnet.pt --steps 2000
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.utils.data import DataLoader

from vhpc.config import load_config
from vhpc.data import SampleSource, make_torch_dataset
from vhpc.metrics import match_points, prf
from vhpc.model import MinimapNet, decode, focal_loss, offset_loss


@torch.inference_mode()
def evaluate(model, cfg, device, n=200, seed=12345):
    model.eval()
    src = SampleSource({**cfg, "train": {**cfg["train"], "real_data_dir": None}}, seed=seed)
    m = cfg["model"]
    mean = torch.tensor(m["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(m["std"], device=device).view(1, 3, 1, 1)
    tot = np.zeros(3, int)
    for _ in range(n):
        img, labels = src.sample()
        x = torch.from_numpy(img).to(device).permute(2, 0, 1)[None].float() / 255.0
        hm, off = model((x - mean) / std)
        d = decode(hm, off, cfg["inference"]["max_dets"], m["stride"])[0].cpu().numpy()
        d = d[d[:, 2] >= cfg["inference"]["score_thresh"]]
        tot += match_points(d, labels[:, :3], max_dist=6.0)
    model.train()
    return prf(*tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--real-dir", default=None, help="folder with images/ and labels/ (YOLO txt)")
    ap.add_argument("--init", default=None, help="checkpoint to fine-tune from")
    ap.add_argument("--out", default="checkpoints/minimapnet.pt")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    t = cfg["train"]
    if args.steps: t["steps"] = args.steps
    if args.batch_size: t["batch_size"] = args.batch_size
    if args.real_dir: t["real_data_dir"] = args.real_dir
    if args.workers is not None: t["num_workers"] = args.workers

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    m = cfg["model"]
    model = MinimapNet(m["num_classes"], pretrained=m["pretrained_backbone"] and not args.init)
    if args.init:
        sd = torch.load(args.init, map_location="cpu", weights_only=True)
        model.load_state_dict(sd["model"] if "model" in sd else sd)
    model = model.to(device)
    if device == "cuda":
        model = model.to(memory_format=torch.channels_last)
        torch.backends.cudnn.benchmark = True

    loader = DataLoader(make_torch_dataset(cfg), batch_size=t["batch_size"], num_workers=t["num_workers"],
                        pin_memory=device == "cuda", persistent_workers=t["num_workers"] > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=t["lr"], total_steps=t["steps"], pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.train()
    t0, it = time.time(), iter(loader)
    for step in range(1, t["steps"] + 1):
        x, hm_t, off_t, mask = (v.to(device, non_blocking=True) for v in next(it))
        if device == "cuda":
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
            hm, off = model(x)
        loss_hm = focal_loss(hm, hm_t)
        loss_off = offset_loss(off, off_t, mask)
        loss = loss_hm + loss_off
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if step % 50 == 0:
            ips = step * t["batch_size"] / (time.time() - t0)
            print(f"step {step:5d}/{t['steps']}  loss {loss.item():.4f}  (hm {loss_hm.item():.4f}, "
                  f"off {loss_off.item():.4f})  {ips:.0f} img/s")
        if step % 1000 == 0 or step == t["steps"]:
            print("  eval (synthetic val):", {k: round(v, 3) if isinstance(v, float) else v
                                              for k, v in evaluate(model, cfg, device).items()})
            torch.save({"model": model.state_dict(), "config": cfg, "step": step}, args.out)
            print(f"  saved {args.out}")


if __name__ == "__main__":
    main()
