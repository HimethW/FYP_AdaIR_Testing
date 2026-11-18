"""Slide tables (PNG + Markdown) from the logged evaluation JSONs; no model is run.

  python tools/present_tables.py --out ../results/presentation_11_19

3a_table_all_in_one.png  BandIR vs released and fine-tuned AdaIR, per test set (AdaIR protocol, full test sets)
3b_table_cdd11.png       six CDD-11 classes vs published methods (OneRestore protocol; competitors from their papers)
3_tables.md              the same numbers as Markdown
"""
import argparse
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SINGLE = [("bsd68_s15", "σ=15"), ("bsd68_s25", "σ=25"), ("bsd68_s50", "σ=50"), ("rain100l", "Rain100L"), ("sots", "SOTS")]
MIXED = [("haze_noise25", "H+N"), ("rain_noise25", "R+N"), ("haze_rain", "H+R"), ("haze_rain_cdd11", "CDD H+R")]
MODELS_A = [("AdaIR (released)", "runs/eval_released/adair3d_main.json"),
            ("AdaIR (fine-tuned)", "runs/eval_baseline/epoch20_main.json"),
            ("BandIR (ours)", "runs/eval_ours_ft/epoch20_main.json")]
CDD = [("cdd11_low", "Low"), ("cdd11_haze", "Haze"), ("cdd11_rain", "Rain"), ("cdd11_haze_rain", "Haze+rain"),
       ("cdd11_low_haze", "Low+haze"), ("cdd11_low_rain", "Low+rain")]
# Published per-class numbers (PSNR, SSIM), as in the paper's Table 7.
PUBLISHED = [
    ("PromptIR", [(26.32, .805), (26.10, .969), (31.56, .946), (24.54, .924), (24.49, .789), (25.05, .771)], (26.34, .867)),
    ("OneRestore", [(26.48, .826), (32.52, .990), (33.40, .964), (29.99, .957), (25.79, .822), (25.58, .799)], (28.96, .893)),
    ("EvoIR", [(27.06, .830), (32.24, .991), (34.03, .970), (29.76, .965), (25.92, .824), (26.02, .806)], (29.17, .898)),
    ("MoCE-IR-S", [(27.26, .824), (32.66, .990), (34.31, .970), (29.93, .964), (26.24, .817), (26.25, .800)], (29.44, .894)),
]
INK, MUTED, GOOD, BAD, RULE = "#111111", "#666666", "#15803d", "#b91c1c", "#333333"


def ranks(vals, ndig):
    """1 for best, 2 for second (ties share), by rounded value; others 0."""
    r = [round(v, ndig) for v in vals]
    uniq = sorted(set(r), reverse=True)
    return [1 if v == uniq[0] else 2 if len(uniq) > 1 and v == uniq[1] else 0 for v in r]


class Grid:
    """Booktabs-style table drawn with matplotlib text, in data coordinates (x in columns, y in lines)."""

    def __init__(self, widths, nlines, scale=1.0):
        self.x = np.concatenate([[0], np.cumsum(widths)])
        self.w = self.x[-1]
        self.fig = plt.figure(figsize=(self.w * 0.95 * scale, nlines * 0.36 * scale + 0.2))
        self.ax = self.fig.add_axes([0.01, 0.01, 0.98, 0.98])
        self.ax.set_xlim(0, self.w), self.ax.set_ylim(nlines, 0), self.ax.axis("off")
        self.under = []

    def text(self, col, y, s, size=12, bold=False, under=False, color=INK, align="center", italic=False, span=1):
        x0, x1 = self.x[col], self.x[col + span]
        xx = {"center": (x0 + x1) / 2, "left": x0 + 0.08, "right": x1 - 0.08}[align]
        t = self.ax.text(xx, y, s, ha=align, va="center", fontsize=size, color=color,
                         fontweight="bold" if bold else "normal", fontstyle="italic" if italic else "normal")
        if under:
            self.under.append(t)

    def rule(self, y, lw=1.0, c0=0, c1=None, color=RULE, ls="-"):
        c1 = len(self.x) - 1 if c1 is None else c1
        self.ax.plot([self.x[c0] + 0.04, self.x[c1] - 0.04], [y, y], color=color, lw=lw, ls=ls, solid_capstyle="butt")

    def save(self, path):
        self.fig.canvas.draw()
        inv = self.ax.transData.inverted()
        for t in self.under:  # underline = second best
            bb = t.get_window_extent()
            (x0, y0), (x1, _) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
            self.ax.plot([x0, x1], [y0 + 0.02, y0 + 0.02], color=t.get_color(), lw=1.0)
        self.fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.12)
        plt.close(self.fig)


def table_all_in_one(out):
    res = {lab: json.load(open(os.path.join(ROOT, p)))["results"] for lab, p in MODELS_A}
    cols = SINGLE + [("avg_single", "Avg.")] + MIXED + [("avg_mixed", "Avg.")]
    vals = {}
    for lab, r in res.items():
        v = {k: (r[k]["psnr"], r[k]["ssim"]) for k, _ in SINGLE + MIXED}
        v["avg_single"] = tuple(np.mean([v[k][i] for k, _ in SINGLE]) for i in (0, 1))
        v["avg_mixed"] = tuple(np.mean([v[k][i] for k, _ in MIXED]) for i in (0, 1))
        vals[lab] = v
    labs = [lab for lab, _ in MODELS_A]
    g = Grid([2.3] + [1.0] * len(cols), 7.7, scale=0.95)
    g.text(1, 0.55, "Single degradations", size=12.5, span=len(SINGLE) + 1)
    g.text(len(SINGLE) + 2, 0.55, "Composite degradations", size=12.5, span=len(MIXED) + 1)
    g.rule(0.05, 1.4)
    g.rule(1.0, 0.7, 1, len(SINGLE) + 2), g.rule(1.0, 0.7, len(SINGLE) + 2)
    g.text(0, 1.5, "Model", align="left", bold=True)
    for c, (_, name) in enumerate(cols):
        g.text(c + 1, 1.5, name, bold=name == "Avg.")
    g.rule(2.0, 0.9)
    y = 2.6
    for lab in labs:
        g.text(0, y + 0.25, lab, align="left", bold=lab.startswith("BandIR"))
        for c, (k, _) in enumerate(cols):
            p_r = ranks([vals[m][k][0] for m in labs], 2)[labs.index(lab)]
            s_r = ranks([vals[m][k][1] for m in labs], 4)[labs.index(lab)]
            g.text(c + 1, y, f"{vals[lab][k][0]:.2f}", bold=p_r == 1, under=p_r == 2)
            g.text(c + 1, y + 0.5, f"{vals[lab][k][1]:.4f}".lstrip("0"), size=10.5, color=MUTED if s_r == 0 else INK,
                   bold=s_r == 1, under=s_r == 2)
        y += 1.3
    g.rule(y - 0.25, 0.6, color="#999999", ls=(0, (3, 2)))
    g.text(0, y + 0.15, "Gain over fine-tuned", align="left", size=11, color=MUTED)
    g.text(0, y + 0.65, "AdaIR (dB)", align="left", size=11, color=MUTED)
    for c, (k, _) in enumerate(cols):
        d = round(vals["BandIR (ours)"][k][0], 2) - round(vals["AdaIR (fine-tuned)"][k][0], 2)
        g.text(c + 1, y + 0.4, f"{d:+.2f}", size=11.5, bold=True, color=GOOD if d > 0 else BAD if d < 0 else MUTED)
    g.rule(y + 1.05, 1.4)
    g.save(os.path.join(out, "3a_table_all_in_one.png"))
    return vals, labs, cols


def table_cdd(out):
    d = json.load(open(os.path.join(ROOT, "runs/cdd6_ft384/test/epoch_05.json")))["results"]
    x8 = json.load(open(os.path.join(ROOT, "runs/cdd6_final/test_ep5_tile512.json")))["tile512_x8"]
    ours = [(d[k]["psnr"], d[k]["ssim"]) for k, _ in CDD]
    ours_x8 = [(x8[k]["psnr"], x8[k]["ssim"]) for k, _ in CDD]
    rows = PUBLISHED + [("BandIR (ours)", ours, tuple(np.mean(ours, 0)))]
    extra = ("BandIR+ (ours, ×8)", ours_x8, tuple(np.mean(ours_x8, 0)))
    ncol = len(CDD) + 1
    g = Grid([2.4] + [1.45] * ncol, 7.0, scale=0.95)
    g.rule(0.05, 1.4)
    g.text(0, 0.55, "Method", align="left", bold=True)
    for c, (_, name) in enumerate(CDD + [("mean", "Mean")]):
        g.text(c + 1, 0.55, name, bold=name == "Mean")
    g.rule(1.05, 0.9)
    table = [[*r[1], r[2]] for r in rows]
    y = 1.6
    for i, (name, _, _) in enumerate(rows):
        g.text(0, y, name, align="left", bold=name.startswith("BandIR"))
        for c in range(ncol):
            pr = ranks([t[c][0] for t in table], 2)[i]
            sr = ranks([t[c][1] for t in table], 3)[i]
            p, s = table[i][c]
            g.ax.text(g.x[c + 1] + 0.80, y, f"{p:.2f}", ha="right", va="center", fontsize=12,
                      fontweight="bold" if pr == 1 else "normal", color=INK)
            g.ax.text(g.x[c + 1] + 0.80, y, f" / {s:.3f}".replace("0.", "."), ha="left", va="center", fontsize=10.5,
                      fontweight="bold" if sr == 1 else "normal", color=INK if sr == 1 else MUTED)
        y += 0.8
    g.rule(y - 0.4, 0.6, color="#999999", ls=(0, (3, 2)))
    name, vals, mean = extra
    g.text(0, y + 0.05, name, align="left", italic=True, color=MUTED)
    for c, (p, s) in enumerate(list(vals) + [mean]):
        g.ax.text(g.x[c + 1] + 0.80, y + 0.05, f"{p:.2f}", ha="right", va="center", fontsize=12, color=MUTED,
                  fontstyle="italic")
        g.ax.text(g.x[c + 1] + 0.80, y + 0.05, f" / {s:.3f}".replace("0.", "."), ha="left", va="center",
                  fontsize=10.5, color=MUTED, fontstyle="italic")
    g.rule(y + 0.5, 1.4)
    g.ax.text(0.08, y + 1.05, "PSNR / SSIM, all 200 test images per class; best in bold. Competitors: numbers from "
              "their papers. BandIR+ = average over 8 flips/rotations at test time (not ranked).",
              ha="left", va="center", fontsize=9.5, color=MUTED)
    g.save(os.path.join(out, "3b_table_cdd11.png"))
    return rows, extra


def markdown(out, a, b):
    vals, labs, cols = a
    lines = ["# Presentation tables (2026-11-19)", "",
             "## A. BandIR vs AdaIR, per test set (PSNR dB / SSIM)", "",
             "AdaIR test protocol, full test sets, fp32, EMA weights. Fine-tuned = original AdaIR trained with the same "
             "data, schedule and EMA as BandIR (20 epochs). Noise at σ=25 in the composites; SOTS = all 500 images.", "",
             "| Model | " + " | ".join(n for _, n in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for lab in labs:
        lines.append(f"| {lab} | " + " | ".join(f"{vals[lab][k][0]:.2f} / {vals[lab][k][1]:.4f}" for k, _ in cols) + " |")
    lines.append("| Gain over fine-tuned (dB) | " + " | ".join(
        f"{round(vals['BandIR (ours)'][k][0], 2) - round(vals['AdaIR (fine-tuned)'][k][0], 2):+.2f}" for k, _ in cols) + " |")
    rows, extra = b
    lines += ["", "## B. Six CDD-11 classes (PSNR dB / SSIM)", "",
              "OneRestore protocol (full image, 512 tiles, 8-bit output), 200 test images per class. Competitors from "
              "their papers. BandIR+ averages 8 flips/rotations at test time.", "",
              "| Method | " + " | ".join(n for _, n in CDD) + " | Mean |", "|---" * (len(CDD) + 2) + "|"]
    for name, v, m in rows + [extra]:
        lines.append(f"| {name} | " + " | ".join(f"{p:.2f} / {s:.3f}" for p, s in list(v) + [m]) + " |")
    open(os.path.join(out, "3_tables.md"), "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    markdown(args.out, table_all_in_one(args.out), table_cdd(args.out))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
