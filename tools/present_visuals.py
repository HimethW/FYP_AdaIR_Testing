"""Slide figure: input | model 1 | model 2 | ... | ground truth, one row per test set, with a zoom strip.

Rows are not hand-picked: per set it takes the image whose PSNR gain (ours - reference, from two eval_fyp.py JSONs
with per-image results) is closest to the set's median gain. The picks are saved to picks.json; pass --picks to reuse
them (e.g. to add a model later on the same images). The zoom window is where ours beats the best other model most
(mean absolute error, window = 1/4 of the short side, 2:1). Runs on the CPU, true fp32, AdaIR test protocol.

  python tools/present_visuals.py --out ../results/presentation_11_19 \
      --model "AdaIR (released)|ckpt/adair3d.ckpt|original|raw" \
      --model "BandIR (ours)|runs/ours_ft/epochs/step_0099730.pt||ema" --ours "BandIR (ours)" \
      --ref-json runs/eval_released/adair3d_main.json --ours-json runs/eval_ours_ft/epoch20_main.json
"""
import argparse
import json
import os
import re
import sys
import time

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fyp.evaluate import load_sample, run_model, size, test_sets  # noqa: E402
from fyp.metrics import psnr_ssim  # noqa: E402
from fyp.models import build_model, load_weights  # noqa: E402

NAMES = {"rain100l": "Rain\n(Rain100L)", "sots": "Haze\n(SOTS)", "bsd68_s50": "Noise σ50\n(BSD68)",
         "rain_noise25": "Rain + noise σ25", "haze_noise25": "Haze + noise σ25", "haze_rain": "Haze + rain\n(synthetic)",
         "haze_rain_cdd11": "Haze + rain\n(CDD-11)"}
BOX = "#e11d48"


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def load(spec):
    label, ckpt, variant, mode = (spec.split("|") + ["", "", ""])[:4]
    variant = variant or torch.load(ckpt, map_location="cpu", weights_only=False).get("variant")
    model = build_model(variant)
    load_weights(model, ckpt, use_ema=(mode == "ema"))
    return label, model.eval()


def to_img(t):
    return t[0].permute(1, 2, 0).clamp(0, 1).numpy()


def zoom_window(errs_other, err_ours, h, w):
    s = max(16, min(h, w) // 4)
    kh, kw = s, min(2 * s, w)
    score = torch.stack(errs_other).min(0).values - err_ours  # >0 where ours is better than every other model
    pooled = F.avg_pool2d(score[None, None], (kh, kw), stride=4)[0, 0]
    i = int(pooled.argmax())
    y, x = (i // pooled.shape[1]) * 4, (i % pooled.shape[1]) * 4
    return y, x, kh, kw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help='"label|ckpt|variant|ema or raw" (column order)')
    ap.add_argument("--ours", required=True, help="label of our model")
    ap.add_argument("--ref-json")
    ap.add_argument("--ours-json")
    ap.add_argument("--picks", help="reuse picks.json from an earlier run")
    ap.add_argument("--sets", nargs="+",
                    default=["rain100l", "sots", "rain_noise25", "haze_noise25", "haze_rain", "haze_rain_cdd11"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="2_restored_examples")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(os.path.join(args.out, "restored_images"), exist_ok=True)
    sets = test_sets(args.data)
    models = [load(m) for m in args.model]
    labels = [lab for lab, _ in models]
    k_ours = labels.index(args.ours)

    if args.picks:
        picks = json.load(open(args.picks))["picks"]
    else:
        ra, ro = json.load(open(args.ref_json))["results"], json.load(open(args.ours_json))["results"]
        picks = {}
        for name in args.sets:
            pa, po = ra[name]["per_image"], ro[name]["per_image"]
            gain = {k: po[k][0] - pa[k][0] for k in pa}
            med = float(np.median(list(gain.values())))
            picks[name] = {"image": min(gain, key=lambda k: abs(gain[k] - med)), "median_gain_vs_ref": round(med, 3)}

    rows, record = [], {"picks": picks, "models": args.model, "results": {}}
    for name in args.sets:
        t0 = time.time()
        spec = sets[name]
        pick = picks[name]["image"]
        idx = next(i for i in range(size(spec)) if load_sample(spec, i, "adair")[0] == pick)
        _, lq, gt = load_sample(spec, idx, "adair")
        x = torch.from_numpy(lq).permute(2, 0, 1)[None].float().div(255)
        t = torch.from_numpy(gt).permute(2, 0, 1)[None].float().div(255)
        outs = [run_model(m, x).clamp(0, 1) for _, m in models]
        scores = [psnr_ssim(y, t[0]) for y in outs]
        sx = psnr_ssim(x, t[0])
        errs = [(y - t).abs().mean(1)[0] for y in outs]
        h, w = gt.shape[:2]
        win = zoom_window([e for i, e in enumerate(errs) if i != k_ours] or [(x - t).abs().mean(1)[0]], errs[k_ours], h, w)
        panels = [("Input", to_img(x), sx)] + [(lab, to_img(y), s) for lab, y, s in zip(labels, outs, scores)] + \
                 [("Ground truth", gt / 255.0, None)]
        rows.append((name, pick, panels, win))
        record["results"][name] = {"image": pick, "input": [round(float(v), 4) for v in sx],
                                   **{lab: [round(float(v), 4) for v in s] for lab, s in zip(labels, scores)},
                                   "zoom_yxhw": list(win)}
        stem = f"{slug(name)}__{os.path.splitext(pick)[0]}"
        y0, x0, kh, kw = win
        for lab, img, _ in panels:
            u8 = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
            Image.fromarray(u8).save(os.path.join(args.out, "restored_images", f"{stem}__{slug(lab)}.png"))
            Image.fromarray(u8[y0:y0 + kh, x0:x0 + kw]).save(
                os.path.join(args.out, "restored_images", f"{stem}__{slug(lab)}__zoom.png"))
        print(f"{name}: {pick}  input {sx[0]:.2f}  " + "  ".join(f"{lab} {s[0]:.2f}/{s[1]:.4f}" for lab, s in
                                                                 zip(labels, scores)) + f"  ({time.time() - t0:.0f} s)",
              flush=True)
    json.dump(record, open(os.path.join(args.out, f"{args.name}_picks.json"), "w"), indent=1)

    def draw(rows_, path):
        ncol = len(rows_[0][2])
        wpan = 3.3
        heights = []
        for _, _, panels, (_, _, kh, kw) in rows_:
            hh, ww = panels[0][1].shape[:2]
            heights += [wpan * hh / ww, wpan * kh / kw]
        fig = plt.figure(figsize=(wpan * ncol + 1.3, sum(heights) + 0.95 * len(rows_) + 0.9))
        gs = fig.add_gridspec(2 * len(rows_), ncol, height_ratios=heights, hspace=0.06, wspace=0.04,
                              left=1.3 / (wpan * ncol + 1.3), right=0.995, top=1 - 0.75 / fig.get_figheight(),
                              bottom=0.15 / fig.get_figheight())
        for r, (name, pick, panels, (y0, x0, kh, kw)) in enumerate(rows_):
            best = max(range(1, ncol - 1), key=lambda c: panels[c][2][0])
            for c, (lab, img, sc) in enumerate(panels):
                ax, az = fig.add_subplot(gs[2 * r, c]), fig.add_subplot(gs[2 * r + 1, c])
                ax.imshow(np.clip(img, 0, 1))
                ax.add_patch(mpatches.Rectangle((x0, y0), kw, kh, fill=False, ec=BOX, lw=1.6))
                az.imshow(np.clip(img[y0:y0 + kh, x0:x0 + kw], 0, 1), interpolation="nearest")
                for a in (ax, az):
                    a.set_xticks([]), a.set_yticks([])
                for s in az.spines.values():
                    s.set_color(BOX), s.set_linewidth(1.6)
                txt = f"{sc[0]:.2f} dB / {sc[1]:.3f}" if sc is not None else "reference"
                ax.set_title((f"{lab}\n" if r == 0 else "") + txt, fontsize=11,
                             fontweight="bold" if c == best else "normal", color="#111111" if sc is not None else "#777777")
                if c == 0:
                    ax.set_ylabel(NAMES.get(name, name), fontsize=12)
                    az.set_ylabel("zoom", fontsize=9, color="#666666")
        fig.suptitle("Restored test images (PSNR / SSIM against the ground truth; best in bold). Each row is the "
                     "image with the median PSNR gain of its set, not hand-picked.", fontsize=12, y=0.997)
        fig.savefig(path, dpi=170, facecolor="white")
        plt.close(fig)

    draw(rows, os.path.join(args.out, f"{args.name}.png"))
    for row in rows:
        draw([row], os.path.join(args.out, f"{args.name}_{slug(row[0])}.png"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
