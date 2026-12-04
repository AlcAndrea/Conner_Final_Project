"""Turn results/*.csv into presentation-ready PNG charts in results/figures/.

    python scripts/plot_results.py
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlelocation": "left",
})


def read(path):
    if not Path(path).exists():
        return []
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def pretty(mode: str) -> str:
    return mode.split("_", 1)[1].replace("_", " ") if mode[0].isdigit() else mode


def hbar(ax, labels, values, fmt, color=BLUE):
    y = range(len(labels))
    ax.barh(y, values, height=0.55, color=color, edgecolor="white", linewidth=2)
    ax.set_yticks(list(y), labels)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    for i, v in enumerate(values):
        ax.text(v, i, " " + fmt.format(v), va="center", color=TEXT, fontsize=10)


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=200)
    plt.close(fig)
    print(f"wrote {out / name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    res = Path(args.results)
    out = res / "figures"
    out.mkdir(parents=True, exist_ok=True)

    rows = read(res / "benchmark.csv")
    if rows:
        labels = [pretty(r["mode"]) for r in rows]
        fps = [r["fps"] for r in rows]
        fig, ax = plt.subplots(figsize=(10, 0.55 * len(rows) + 1.6))
        hbar(ax, labels, fps, "{:,.0f} FPS")
        ax.set_xscale("log")
        ax.axvline(60, color=MUTED, linestyle="--", linewidth=1.2)
        ax.text(60, len(rows) - 0.4, " 60 FPS real-time", color=MUTED, fontsize=9)
        ax.set_xlabel("Throughput, frames per second (log scale)")
        ax.set_title("Throughput by optimization step")
        save(fig, out, "fps_by_mode.png")

        sp = [(pretty(r["mode"]), r["speedup_vs_cpu"]) for r in rows if isinstance(r.get("speedup_vs_cpu"), float)]
        if sp:
            fig, ax = plt.subplots(figsize=(10, 0.55 * len(sp) + 1.6))
            hbar(ax, [s[0] for s in sp], [s[1] for s in sp], "{:,.1f}x")
            ax.set_xlabel("Speedup vs. CPU-only FP32, batch 1")
            ax.set_title("Speedup over CPU baseline")
            save(fig, out, "speedup_vs_cpu.png")

        gpu = [r for r in rows if isinstance(r.get("gpu_util_pct"), float)]
        if gpu:
            fig, ax = plt.subplots(figsize=(10, 0.7 * len(gpu) + 1.8))
            y = list(range(len(gpu)))
            h = 0.36
            ax.barh([i - h / 2 for i in y], [r["gpu_util_pct"] for r in gpu], height=h, color=BLUE,
                    edgecolor="white", linewidth=2, label="GPU (SM) utilization")
            ax.barh([i + h / 2 for i in y], [r["mem_bw_util_pct"] for r in gpu], height=h, color=ORANGE,
                    edgecolor="white", linewidth=2, label="Memory-bandwidth utilization")
            ax.set_yticks(y, [pretty(r["mode"]) for r in gpu])
            ax.invert_yaxis()
            ax.set_xlim(0, 100)
            ax.grid(axis="y", visible=False)
            ax.set_xlabel("% of time busy (NVML sampling)")
            ax.set_title("GPU utilization by optimization step")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)
            save(fig, out, "gpu_utilization.png")

    sweep = read(res / "batch_sweep.csv")
    if sweep:
        b = [int(r["batch"]) for r in sweep]
        for key, ylabel, title, name in [
            ("fps", "Frames per second", "Throughput vs. batch size (optimized pipeline)", "batch_sweep_fps.png"),
            ("peak_mem_mb", "Peak GPU memory (MiB)", "GPU memory vs. batch size", "batch_sweep_memory.png"),
            ("batch_ms_p50", "Median batch latency (ms)", "Latency vs. batch size", "batch_sweep_latency.png"),
        ]:
            if not isinstance(sweep[0].get(key), float):
                continue
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.plot(b, [r[key] for r in sweep], color=BLUE, linewidth=2, marker="o", markersize=8)
            ax.set_xscale("log", base=2)
            ax.set_xticks(b, [str(v) for v in b])
            ax.set_xlabel("Batch size (frames)")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            save(fig, out, name)

    kb = read(res / "kernel_bench.csv")
    if kb:
        pre = [r for r in kb if r["test"].startswith("preprocess")]
        h2d = [r for r in kb if r["test"].startswith("h2d")]
        if pre:
            fig, ax = plt.subplots(figsize=(9, 2.8))
            hbar(ax, [r["test"].replace("preprocess_", "").replace("_", " ") for r in pre],
                 [r["ms"] for r in pre], "{:.3f} ms")
            ax.set_xlabel("GPU time per 16-frame batch (ms, lower is better)")
            ax.set_title("Preprocessing: fused CUDA kernel vs. PyTorch op chain")
            save(fig, out, "kernel_preprocess.png")
        if h2d:
            fig, ax = plt.subplots(figsize=(9, 3.6))
            hbar(ax, [r["test"].replace("h2d_", "").replace("_", " ") for r in h2d],
                 [r["GBps_effective"] for r in h2d], "{:.1f} GB/s")
            ax.set_xlabel("Host-to-device bandwidth (GB/s)")
            ax.set_title("PCIe transfers: pageable vs. pinned memory")
            save(fig, out, "h2d_bandwidth.png")

    if not (rows or sweep or kb):
        print("No results found. Run scripts/benchmark.py first.")


if __name__ == "__main__":
    main()
