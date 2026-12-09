"""Build the textures for the BandIR slide animations (CPU only, a few seconds).

    source /home/minura/Himeth/env.sh
    CUDA_VISIBLE_DEVICES= python slides_anim/make_assets.py

Inputs (already on qbits):
  results/presentation_11_19/restored_images/   real inputs, BandIR outputs and ground truth
  results/meeting_10_25/mask_shapes_epoch20/shape_params.csv   learned band shapes per degradation

Outputs (slides_anim/assets/):
  img_*.jpg              square crops of the example images (512 px)
  spec_*.png             log-magnitude spectrum of each example (256 px, centre = lowest frequency)
  band_<b>.png           |IFFT(mask_b * FFT(image))| of the haze+rain example, one per band
  specband_<b>.png       the spectrum kept by each band (rest of the spectrum dark)
  shapes.json            learned shape params of block 2 (fre2) per degradation, for the JS mask drawing

The band pictures use the real band_masks() code from patches/shaped_bands.py and the learned block-2
shapes for haze+rain (CDD-11), applied to the image itself (in the model they act on conv features,
so these pictures are an illustration of what each band keeps).
"""
import csv
import json
import math
import os
import sys

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
HIMETH = os.path.dirname(REPO)
sys.path.insert(0, REPO)
from patches.shaped_bands import band_masks  # noqa: E402

IMG = os.path.join(HIMETH, "results/presentation_11_19/restored_images")
SHAPES = os.path.join(HIMETH, "results/meeting_10_25/mask_shapes_epoch20/shape_params.csv")
OUT = os.path.join(HERE, "assets")
BANDS = ("dot", "star", "lobe", "rest")
BAND_RGB = {"dot": (64, 134, 255), "star": (255, 128, 32), "lobe": (40, 200, 100), "rest": (190, 196, 204)}


def square(path, size=512):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return im.resize((size, size), Image.LANCZOS)


def save_jpg(im, name):
    im.save(os.path.join(OUT, name), quality=92)


def log_spectrum(im, size=256):
    g = np.asarray(im.convert("L").resize((size, size), Image.LANCZOS), dtype=np.float64) / 255.0
    f = np.fft.fftshift(np.fft.fft2(g - g.mean()))
    m = np.log1p(np.abs(f))
    lo, hi = np.percentile(m, 1), np.percentile(m, 99.9)
    m = np.clip((m - lo) / (hi - lo), 0, 1) ** 1.3
    # icy colour map: dark navy -> light blue -> white
    c0, c1, c2 = np.array([8, 12, 22]), np.array([90, 150, 210]), np.array([245, 250, 255])
    t = m[..., None]
    rgb = np.where(t < 0.6, c0 + (c1 - c0) * (t / 0.6), c1 + (c2 - c1) * ((t - 0.6) / 0.4))
    return Image.fromarray(rgb.astype(np.uint8)), m


def load_shapes():
    rows = {}
    with open(SHAPES) as f:
        for r in csv.DictReader(f):
            if r["aflb"] != "fre2":
                continue
            rows[r["degradation"]] = dict(
                dot_r=float(r["dot_r_mean"]),
                star_theta=math.radians(float(r["star_theta_mean"])),
                star_p=float(r["star_p_mean"]), star_size=float(r["star_size_mean"]),
                star_aspect=float(r["star_aspect_mean"]),
                lobe_vertex=float(r["lobe_vertex_mean"]), lobe_curv=float(r["lobe_curv_mean"]),
                lobe_theta=math.radians(float(r["lobe_theta_mean"])),
                area={b: float(r[f"area_{b}_mean"]) for b in BANDS})
    # starting shapes (before training), with the clean images' dot radius as in tools/present_masks.py
    rows["start"] = dict(dot_r=rows["clean"]["dot_r"], star_theta=0.0, star_p=0.5, star_size=0.75, star_aspect=1.0,
                         lobe_vertex=0.6, lobe_curv=0.4, lobe_theta=0.0, area=None)
    return rows


def masks_for(p, n):
    t = {k: torch.tensor([v], dtype=torch.float64) for k, v in p.items() if k != "area"}
    return band_masks(t, n, n)[0].numpy()  # (4, n, n), centred, sums to 1


def main():
    os.makedirs(OUT, exist_ok=True)
    torch.set_num_threads(2)

    ex = {
        "hazerain": "haze_rain_cdd11__00366",
        "rain": "rain100l__rain-011",
        "haze": "sots__0036_1_0.08",
    }
    ims = {}
    for key, stem in ex.items():
        ims[key] = square(os.path.join(IMG, f"{stem}__input.png"))
        save_jpg(ims[key], f"img_{key}_in.jpg")
        save_jpg(square(os.path.join(IMG, f"{stem}__bandir_ours.png")), f"img_{key}_out.jpg")
        save_jpg(square(os.path.join(IMG, f"{stem}__ground_truth.png")), f"img_{key}_gt.jpg")
    # noise sigma 50: synthetic, on the clean SOTS scene (fixed seed)
    clean = np.asarray(square(os.path.join(IMG, f"{ex['haze']}__ground_truth.png")), dtype=np.float64)
    rng = np.random.default_rng(0)
    noisy = np.clip(clean + rng.normal(0, 50, clean.shape), 0, 255).astype(np.uint8)
    ims["noise50"] = Image.fromarray(noisy)
    save_jpg(ims["noise50"], "img_noise50_in.jpg")
    save_jpg(Image.fromarray(clean.astype(np.uint8)), "img_clean.jpg")
    ims["clean"] = Image.fromarray(clean.astype(np.uint8))

    for key, im in ims.items():
        spec, _ = log_spectrum(im)
        spec.save(os.path.join(OUT, f"spec_{key}.png"))

    shapes = load_shapes()
    with open(os.path.join(OUT, "shapes.json"), "w") as f:
        json.dump({"source": "results/meeting_10_25/mask_shapes_epoch20/shape_params.csv (block 2 = fre2, "
                             "epoch-20 BandIR, mean over 20 test images)", "shapes": shapes}, f, indent=1)

    # band pictures for the haze+rain example (learned block-2 shapes for haze+rain CDD-11)
    n = 256
    rgb = np.asarray(ims["hazerain"].resize((n, n), Image.LANCZOS), dtype=np.float64) / 255.0
    m = masks_for(shapes["haze+rain (CDD-11)"], n)
    spec_img, spec_mag = log_spectrum(ims["hazerain"], n)
    spec_arr = np.asarray(spec_img, dtype=np.float64)
    for i, b in enumerate(BANDS):
        mb = np.fft.ifftshift(m[i])
        out = np.stack([np.abs(np.fft.ifft2(np.fft.fft2(rgb[..., c]) * mb)) for c in range(3)], -1)
        if b != "dot":
            g = out.mean(-1)
            g = np.clip(g / np.percentile(g, 99.5), 0, 1) ** 0.8
            tint = np.array(BAND_RGB[b]) / 255.0
            out = g[..., None] * (0.35 + 0.65 * tint)
        out = np.clip(out, 0, 1)
        Image.fromarray((out * 255).astype(np.uint8)).save(os.path.join(OUT, f"band_{b}.png"))
        # spectrum kept by this band: spectrum inside the mask, dark outside, band-coloured edge glow
        keep = m[i][..., None]
        tint = np.array(BAND_RGB[b], dtype=np.float64)
        sb = spec_arr * (0.25 + 0.75 * keep) * keep + tint * 0.22 * keep + np.array([8, 12, 22]) * (1 - keep)
        Image.fromarray(np.clip(sb, 0, 255).astype(np.uint8)).save(os.path.join(OUT, f"specband_{b}.png"))
    print("areas (haze+rain CDD-11, 256 px):", {b: round(float(m[i].mean()), 3) for i, b in enumerate(BANDS)})
    print("wrote", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
