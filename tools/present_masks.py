"""Slide figures of BandIR's frequency bands, drawn from logged shape parameters (no model run).

  python tools/present_masks.py --params ../results/meeting_10_25/mask_shapes_epoch20/shape_params.csv \
      --out ../results/presentation_11_19

Writes
  1a_four_bands.png     the four bands at their starting shapes, one by one and together
  1b_learned_bands.png  learned partition per frequency block (rows) and degradation (columns), epoch 20
Shapes are drawn hard (each frequency goes to its largest band) on a fine grid; in the model the edges are soft
(sigmoid, tau = 0.05). Band areas under each panel are the logged means over 20 test images.
"""
import argparse
import csv
import math
import os
import sys

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from patches import shaped_bands as sb  # noqa: E402

RGB = {"dot": "#3b82f6", "star": "#f97316", "lobe": "#22c55e", "rest": "#d9d9d6"}
BLOCKS = [("fre1", "Block 1\n(32×32, deepest)"), ("fre2", "Block 2\n(64×64)"), ("fre3", "Block 3\n(128×128)")]
COLUMNS = [("clean", "Clean"), ("noise s50", "Noise σ50"), ("rain", "Rain"), ("haze", "Haze"),
           ("haze+noise s25", "Haze + noise"), ("haze+rain (CDD-11)", "Haze + rain\n(CDD-11)")]
N = 512  # drawing grid


def hex2rgb(h):
    return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])


def params_tensor(p):
    return {k: torch.tensor([float(v)], dtype=torch.float64) for k, v in p.items()}


def masks(p):
    return sb.band_masks(params_tensor(p), N, N)[0].numpy()  # (4, N, N)


def paint(ax, m):
    lab = m.argmax(0)
    img = np.stack([hex2rgb(RGB[b]) for b in sb.BANDS])[lab]
    ax.imshow(img, interpolation="nearest")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#888888"), s.set_linewidth(0.6)


def start_params(dot_r=0.15):
    p = {k: v for k, v in sb.INIT_SHAPE.items() if k != "dot_scale"}
    p["dot_r"] = dot_r
    return p


def read_params(path):
    rows = list(csv.DictReader(open(path)))
    out = {}
    for r in rows:
        p = {k: float(r[f"{k}_mean"]) for k in ("dot_r", "star_p", "star_size", "star_aspect", "lobe_vertex", "lobe_curv")}
        p["star_theta"] = math.radians(float(r["star_theta_mean"]))
        p["lobe_theta"] = math.radians(float(r["lobe_theta_mean"]))
        area = [100 * float(r[f"area_{b}_mean"]) for b in sb.BANDS]
        out[(r["degradation"], r["aflb"])] = (p, area)
    return out


def legend(fig, y):
    handles = [Patch(facecolor=RGB[b], edgecolor="#888888", label=lab) for b, lab in
               [("dot", "dot (lowest frequencies)"), ("star", "star (axis-aligned)"),
                ("lobe", "lobe (left/right high frequencies)"), ("rest", "rest (everything else)")]]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, y), ncol=4, frameon=False, fontsize=11)


def fig_four_bands(out):
    m = masks(start_params())
    names = [("dot", "Dot"), ("star", "Star"), ("lobe", "Lobe"), ("rest", "Rest")]
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.9))
    for ax, (i, (b, title)) in zip(axes, enumerate(names)):
        tint = hex2rgb(RGB[b]) if b != "rest" else np.array([0.45, 0.45, 0.45])
        img = 1 - m[i][..., None] * (1 - tint)  # white background, band in its colour
        ax.imshow(img, interpolation="bilinear")
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#888888"), s.set_linewidth(0.6)
        ax.set_title(title, fontsize=14)
    paint(axes[4], m)
    axes[4].set_title("All four together", fontsize=14)
    fig.text(0.5, 0.02, "Each square is a 2-D spectrum: centre = lowest frequencies (smooth content), edges = highest "
             "(fine detail, noise). Soft edges as in the model.", ha="center", fontsize=11, color="#444444")
    fig.suptitle("BandIR splits each spectrum into four shaped bands (starting shapes; they always cover the whole "
                 "spectrum)", fontsize=14, y=0.99)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(os.path.join(out, "1a_four_bands.png"), dpi=200, facecolor="white")
    plt.close(fig)


def fig_learned(params, out):
    cols = [("start", "Start\n(before training)")] + COLUMNS
    fig, axes = plt.subplots(len(BLOCKS), len(cols), figsize=(2.35 * len(cols) + 1.2, 2.75 * len(BLOCKS) + 1.3))
    for r, (blk, blabel) in enumerate(BLOCKS):
        for c, (deg, dlabel) in enumerate(cols):
            ax = axes[r, c]
            if deg == "start":
                p = start_params(params[("clean", blk)][0]["dot_r"])
                m = masks(p)
                lab = m.argmax(0)
                area = [100 * np.mean(lab == i) for i in range(4)]
            else:
                p, area = params[(deg, blk)]
                m = masks(p)
            paint(ax, m)
            ax.set_xlabel(" / ".join(f"{a:.0f}" for a in area) + " %", fontsize=10)
            if r == 0:
                ax.set_title(dlabel, fontsize=12)
            if c == 0:
                ax.set_ylabel(blabel, fontsize=12)
        axes[r, 0].xaxis.label.set_color("#666666")
    fig.suptitle("Learned frequency bands of BandIR (epoch 20): each degradation gets its own shapes",
                 fontsize=15, y=0.995)
    legend(fig, 0.958)
    fig.text(0.5, 0.005, "Numbers under each panel: share of the spectrum in dot / star / lobe / rest (mean over 20 test "
             "images). Shapes are predicted per image; shown here with the mean parameters.",
             ha="center", fontsize=10, color="#444444")
    fig.tight_layout(rect=(0, 0.025, 1, 0.935))
    fig.savefig(os.path.join(out, "1b_learned_bands.png"), dpi=200, facecolor="white")
    plt.close(fig)


def fig_four_bands_vertical(out):
    m = masks(start_params())
    names = [("dot", "Dot"), ("star", "Star"), ("lobe", "Lobe"), ("rest", "Rest")]
    fig, axes = plt.subplots(5, 1, figsize=(3.6, 16.2))
    for ax, (i, (b, title)) in zip(axes, enumerate(names)):
        tint = hex2rgb(RGB[b]) if b != "rest" else np.array([0.45, 0.45, 0.45])
        ax.imshow(1 - m[i][..., None] * (1 - tint), interpolation="bilinear")
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#888888"), s.set_linewidth(0.6)
        ax.set_title(title, fontsize=14)
    paint(axes[4], m)
    axes[4].set_title("All four together", fontsize=14)
    fig.suptitle("BandIR's four\nfrequency bands\n(starting shapes)", fontsize=14, y=0.995)
    fig.text(0.5, 0.008, "Centre = lowest frequencies,\nedges = highest.", ha="center", fontsize=11, color="#444444")
    fig.tight_layout(rect=(0, 0.03, 1, 0.962))
    fig.savefig(os.path.join(out, "1a_four_bands_vertical.png"), dpi=200, facecolor="white")
    plt.close(fig)


def fig_learned_vertical(params, out):
    rows = [("start", "Start\n(before training)")] + COLUMNS
    fig, axes = plt.subplots(len(rows), len(BLOCKS), figsize=(2.6 * len(BLOCKS) + 1.7, 2.75 * len(rows) + 1.5))
    for r, (deg, dlabel) in enumerate(rows):
        for c, (blk, blabel) in enumerate(BLOCKS):
            ax = axes[r, c]
            if deg == "start":
                m = masks(start_params(params[("clean", blk)][0]["dot_r"]))
                lab = m.argmax(0)
                area = [100 * np.mean(lab == i) for i in range(4)]
            else:
                p, area = params[(deg, blk)]
                m = masks(p)
            paint(ax, m)
            ax.set_xlabel(" / ".join(f"{a:.0f}" for a in area) + " %", fontsize=10,
                          color="#666666" if deg == "start" else "#111111")
            if r == 0:
                ax.set_title(blabel, fontsize=12)
            if c == 0:
                ax.set_ylabel(dlabel, fontsize=12)
    fig.suptitle("Learned frequency bands of BandIR\n(epoch 20)", fontsize=15, y=0.997)
    handles = [Patch(facecolor=RGB[b], edgecolor="#888888", label=lab) for b, lab in
               [("dot", "dot (lowest)"), ("star", "star"), ("lobe", "lobe (left/right high)"), ("rest", "rest")]]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.972), ncol=2, frameon=False, fontsize=11)
    fig.text(0.5, 0.004, "Under each panel: % of the spectrum in\ndot / star / lobe / rest (mean of 20 test images).",
             ha="center", fontsize=10, color="#444444")
    fig.tight_layout(rect=(0, 0.02, 1, 0.952))
    fig.savefig(os.path.join(out, "1b_learned_bands_vertical.png"), dpi=200, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    params = read_params(args.params)
    fig_four_bands(args.out)
    fig_learned(params, args.out)
    fig_four_bands_vertical(args.out)
    fig_learned_vertical(params, args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
