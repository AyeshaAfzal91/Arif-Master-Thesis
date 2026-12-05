#!/usr/bin/env python3
"""
Classify kernels from Nsight Systems cuda_gpu_kern_sum.csv files into
communication/compute categories by kernel name, and plot a per-category
grouped bar chart comparing GPU/rank values.

Usage:
    python plot_kernel_breakdown.py <csv_folder> [--out figure.png]

Example:
    python plot_kernel_breakdown.py nsys_csv_output/8GPU_Zero-2_4096
"""
import argparse
import csv
import glob
import os
import re
import sys
from collections import defaultdict

import matplotlib.pyplot as plt

COLOR_GPU0 = "#2a78d6"  # slot 1 - blue
COLOR_GPU1 = "#eb6834"  # slot 2 - orange
GPU_COLORS = [COLOR_GPU0, COLOR_GPU1]

CATEGORY_ORDER = [
    "communication",
    "gemm",
    "cudnn_attention",
    "elementwise",
    "reduce",
    "other_compute",
]


def classify(name: str) -> str:
    if name.startswith("nccl") or "ncclDevKernel" in name or "nccl::" in name:
        return "communication"
    if name.startswith("nvjet") or "::gemm" in name.lower():
        return "gemm"
    if "cudnn" in name:
        return "cudnn_attention"
    if "elementwise_kernel" in name or "vectorized_elementwise" in name:
        return "elementwise"
    if "reduce_kernel" in name:
        return "reduce"
    return "other_compute"


def load_category_times(csv_path: str) -> dict:
    """Return total GPU time (seconds) per category for one CSV file."""
    times = defaultdict(float)
    with open(csv_path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            cat = classify(row["Name"])
            times[cat] += float(row["Total Time (ns)"]) / 1e9
    return times


def find_kernel_sum_csvs(folder: str) -> list:
    pattern = os.path.join(folder, "*_cuda_gpu_kern_sum.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        sys.exit(f"No *_cuda_gpu_kern_sum.csv files found in '{folder}'.")
    return files


def rank_label(path: str) -> str:
    # train_bench_..._<jobid>_<host>_cuda_gpu_kern_sum.csv -> extract host part
    base = os.path.basename(path).replace("_cuda_gpu_kern_sum.csv", "")
    m = re.search(r"_(h\d+-\d+)$", base)
    return m.group(1) if m else base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", help="Folder containing the cuda_gpu_kern_sum.csv files")
    parser.add_argument("--out", default=None, help="Output PNG filename (default: <folder>_kernel_breakdown.png, written inside the input folder)")
    args = parser.parse_args()

    files = find_kernel_sum_csvs(args.folder)
    if len(files) > 2:
        print(f"Warning: found {len(files)} files, using the first 2: {files[:2]}")
        files = files[:2]
    elif len(files) == 1:
        print(f"Only 1 rank found in '{args.folder}', plotting that rank alone.")

    per_file_times = [load_category_times(f) for f in files]
    labels = [rank_label(f) for f in files]

    folder_name = os.path.basename(os.path.normpath(args.folder))
    out_name = args.out or f"{folder_name}_kernel_breakdown.png"
    out_path = out_name if os.path.isabs(out_name) else os.path.join(args.folder, out_name)

    # ---- figure ----
    surface = "#fcfcfb"
    primary_ink = "#0b0b0b"
    secondary_ink = "#52514e"
    muted_ink = "#898781"
    gridline = "#e1e0d9"
    baseline = "#c3c2b7"

    fig, ax = plt.subplots(figsize=(10, 6), facecolor=surface)
    ax.set_facecolor(surface)

    n_cat = len(CATEGORY_ORDER)
    n_files = len(per_file_times)
    x = range(n_cat)
    bar_width = 0.34
    gap = 0.02

    for i, (times, label, color) in enumerate(zip(per_file_times, labels, GPU_COLORS)):
        offset = (i - (n_files - 1) / 2) * (bar_width + gap)
        values = [times.get(cat, 0.0) for cat in CATEGORY_ORDER]
        bars = ax.bar(
            [xi + offset for xi in x],
            values,
            width=bar_width,
            color=color,
            label=label,
            zorder=3,
        )
        for rect, v in zip(bars, values):
            if v <= 0:
                continue
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                v + max(values) * 0.015,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=secondary_ink,
            )

    ax.set_xticks(list(x))
    ax.set_xticklabels(CATEGORY_ORDER, rotation=20, ha="right", color=primary_ink)
    ax.set_ylabel("GPU time (s)", color=primary_ink)
    ax.set_title(
        f"GPU time by kernel category — {folder_name}",
        color=primary_ink,
        pad=14,
    )

    ax.yaxis.grid(True, color=gridline, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(baseline)
    ax.tick_params(axis="both", colors=muted_ink, length=0)

    ax.legend(frameon=False, loc="upper right", labelcolor=secondary_ink)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=surface)
    print(f"Figure saved to: {out_path}")

    # ---- console summary ----
    print("\nCategory (s)".ljust(20), *[f"{l:>12}" for l in labels])
    for cat in CATEGORY_ORDER:
        vals = [f"{t.get(cat, 0.0):12.3f}" for t in per_file_times]
        print(cat.ljust(20), *vals)


if __name__ == "__main__":
    main()
