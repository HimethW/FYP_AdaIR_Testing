# Results

All measurements and comparisons. What was done and why is in [log.md](log.md).

- **Section A**: results produced in this rebuild (qbits, from 2026-10-19).
- **Section B**: results from the old server, copied from the feasibility study presentation.
  Code and checkpoints for these are lost and they have **not** been reproduced; kept as targets
  and for comparison. Test-set definitions for some of them (own synthetic haze, mixture sets) are
  not recorded and must be rebuilt before numbers are comparable.

PSNR in dB, higher is better.

---

## A. This rebuild

### A1. FreModule mask coverage, original vs `mask_fix` (2026-10-19)
Random-init AdaIR (no checkpoint), so cutoffs sit near the sigmoid's 0.5. Shows whether the mask exists
at all, not restoration quality. Area = mean of the mask over the spectrum.

| Input | AFLB feature sizes (fre1/2/3) | Original mask area | Fixed mask area (fre1/2/3) |
|---|---|---|---|
| 128x128 | 16 / 32 / 64 | 0% / 0% / 0% | 23.7% / 26.4% / 23.6% |
| 256x256 | 32 / 64 / 128 | 0% / 0% / 0% | 23.7% / 26.4% / 23.5% |
| 320x480 | 40x60 / 80x120 / 160x240 | 0% / 0% / 0% | 23.7% / 26.4% / 23.5% |
| 720x1280 | 90x160 / 180x320 / 360x640 | 0% / 0% / 0.003% | 23.7% / 26.4% / 23.5% |

On a real image (figs/AdaIR.png, 256x256), mean |low branch| original = 0.0000 in all three AFLBs;
fixed = 0.202 / 0.238 / 0.219 (high branch 0.067 / 0.051 / 0.032). Mask is 1.0 at DC, 0.0 at the corners.

### A2. Choice of tau for the soft mask edge (2026-10-19)
1-D coverage vs cutoff over cutoff in [0.15, 0.85]. Ideal: coverage = cutoff, gradient = 1.

| tau | map size | max abs(coverage - cutoff) | d(coverage)/d(cutoff) min / max |
|---|---|---|---|
| 0.01 | 16 | 0.028 | 0.05 / 3.13 |
| 0.01 | 32 | 0.005 | 0.51 / 1.59 |
| 0.02 | 16 | 0.011 | 0.50 / 1.59 |
| 0.03 | 16 | 0.004 | 0.83 / 1.17 |
| **0.05** | **16** | **0.004** | **0.94 / 1.01** |
| 0.05 | 32 / 64 / 640 | 0.003 / 0.003 / 0.002 | 0.95 / 1.00 (all) |
| 0.08 | 16 | 0.013 | 0.85 / 1.00 |
| 0.08 | 640 | 0.011 | 0.87 / 1.00 |

Chosen: **tau = 0.05** (16 px is the smallest map: fre1 on 128 crops).

### A3. `mask_fix` correctness checks (2026-10-19)
para1 set to 0.5 in all AFLBs to mimic a trained model (it is 0 at init, which blocks all gradient to the branch).

| Check | Original | Fixed |
|---|---|---|
| grad reaching rate_conv (fre1 / fre2 / fre3) | None / None / None | 1.5e-07 / 4.9e-07 / 9.0e-07 |
| Fixed model with mask forced to zero vs original, max abs diff | n/a | 0.0 |
| Fixed model with real mask vs original, max abs diff | n/a | 2e-4 (mask has an effect) |
| `remove()` vs original, max abs diff | n/a | 0.0 |
| state_dict keys | n/a | identical |

### A4. Mask fix with the released `adair3d.ckpt` on Kodak24, noise sigma 25 (2026-10-19)
`python tools/check_mask_fix.py --ckpt ckpt/adair3d.ckpt --images data/test/denoise/kodak24 --sigma 25`
(24 images, 768x512, noise as in `DenoiseTestDataset`, numpy seed 0). Figure: `figures/mask_check_adair3d.png`.

Fixed low/high split vs an independent reference on the unshifted FFT grid: max abs diff **0.0** at
16x16, 32x48, 64x64, 33x47 (odd), 127x128.

Per AFLB, mean over the 24 images:

| AFLB (feature size) | Model | Mask area | Images with a mask | Non-DC energy in low band | mean abs low | mean abs high | Cutoff h / w (range) |
|---|---|---|---|---|---|---|---|
| fre1 (64x96) | original | 0.000% | 0/24 | 0.000% | 0.0000 | 0.0931 | hard mask |
| fre1 (64x96) | fixed | 25.07% | 24/24 | 78.0% | 0.0904 | 0.0159 | 0.495 / 0.506 (0.492-0.510) |
| fre2 (128x192) | original | 0.000% | 0/24 | 0.000% | 0.0000 | 0.1390 | hard mask |
| fre2 (128x192) | fixed | 24.45% | 24/24 | 88.6% | 0.1369 | 0.0148 | 0.493 / 0.496 (0.489-0.497) |
| fre3 (256x384) | original | 0.000% | 1/24 | 0.094% | 0.0030 | 0.0834 | hard mask |
| fre3 (256x384) | fixed | 24.82% | 24/24 | 87.3% | 0.0847 | 0.0110 | 0.498 / 0.498 (0.497-0.501) |

How much each AFLB changes the decoder feature, |agg * para1| / |y * para2|:

| | fre1 | fre2 | fre3 |
|---|---|---|---|
| original | 0.0326 | 0.1235 | 0.0000 |
| fixed | 0.0298 | 0.1248 | 0.0000 |
| para1 mean abs (released) | 0.0226 | 0.0380 | 0.0012 |
| para2 mean abs (released) | 0.009 | 0.026 | 0.030 |

Released weights vs PyTorch default init U(-b, b), b = 1/sqrt(fan_in) (KS test):

| Layer | n | max abs w / b | std / (b/sqrt3) | KS p |
|---|---|---|---|---|
| fre1.rate_conv.0 | 18432 | 1.00 | 1.00 | 0.090 |
| fre1.rate_conv.2 | 96 | 1.00 | 0.93 | 0.41 |
| fre2.rate_conv.0 | 4608 | 1.00 | 1.00 | 0.46 |
| fre2.rate_conv.2 | 48 | 0.99 | 0.91 | 0.053 |
| fre3.rate_conv.0 | 1152 | 1.00 | 1.01 | 0.81 |
| fre3.rate_conv.2 | 24 | 0.73 | 0.66 | 0.029 |
| fre1.conv1 (trained, for contrast) | 10368 | 0.77 | 0.49 | 0 |
| fre2.conv1 (trained) | 5184 | 0.90 | 0.53 | 2e-202 |
| fre3.conv1 (trained) | 2592 | 0.46 | 0.46 | 6e-169 |

rate_conv is consistent with never having been trained (fre3.rate_conv.2's p = 0.029 is one of 9 tests on
24 weights, not significant after correction); conv1 is clearly trained.

Cross-attention temperatures in the released model (4 heads each). `channel_cross_h` is the one that
processes the **low** band (names are swapped in FreModule.forward):

| AFLB | channel_cross_l (high band) | channel_cross_h (low band) | channel_cross_agg |
|---|---|---|---|
| fre1 | 0.69, 0.70, 0.66, 0.42 | 0.46, 0.46, 0.46, 0.46 | 0.50, 0.55, 0.50, 0.52 |
| fre2 | 0.71, 0.68, 0.69, 0.70 | 0.46, 0.46, 0.46, 0.46 | 0.54, 0.54, 0.60, 0.52 |
| fre3 | 0.46, 0.46, 0.46, 0.46 | 0.46, 0.46, 0.46, 0.46 | 0.44, 0.41, 0.42, 0.41 |

0.46 everywhere = init 1.0 shrunk by weight decay alone (zero queries give zero gradient): the low path,
and all of fre3, never learned.

Denoising with the released weights, no retraining (Kodak24, sigma 25):

| | PSNR | SSIM |
|---|---|---|
| noisy input | 20.44 | 0.3502 |
| released AdaIR (original mask) | 32.53 | 0.8875 |
| released AdaIR + mask_fix | 32.53 | 0.8875 |

fixed - original per image: mean -0.000 dB, min -0.001, max +0.000. The fix does nothing without retraining:
the cutoffs are untrained (~0.5 for every image) and the rest of the network was trained around an empty mask.

---

## B. Old server results (from the feasibility presentation, not reproduced)

### B1. Teacher ONNX export attempts (slide 27)
| # | Model | Exporter | Opset | Result |
|---|---|---|---|---|
| A0 | unpatched | TorchScript | 17 | rank error @ FreModule |
| A17 | mask patched | TorchScript | 17 | fft_fft2 unsupported |
| A20 | mask patched | TorchScript | 20 | fft_fft2 unsupported |
| B18 | unpatched | dynamo | 18 | export failed |
| B20 | unpatched | dynamo | 20 | export failed |

Causes: dynamic slicing from the learned threshold (graph not static) and complex `torch.fft.fft2` (no ONNX op).

### B2. Mask fix + retrain vs released AdaIR (slides 63-65)
Full held-out sets. Dehazing here is our own synthetic haze, not SOTS. The deraining drop was attributed
to the fine-tuning data, not the fix (the control arm lost the same).

| Task | Released AdaIR | After fix + retrain | Change |
|---|---|---|---|
| Deraining | 38.62 | 38.33 | -0.28 |
| Denoise s15 | 34.10 | 34.13 | +0.02 |
| Denoise s25 | 31.45 | 31.47 | +0.02 |
| Denoise s50 | 28.18 | 28.20 | +0.02 |
| Dehazing | 22.80 | 28.36 | +5.57 |
| **Mean** | 31.03 | **32.10** | **+1.07** |

Learned mask coverage after the fix (AFLB1 / AFLB2 / AFLB3): denoise s25 40.4 / 19.8 / 28.2%,
dehaze 49.2 / 16.9 / 29.5%, derain 40.9 / 19.7 / 28.3%. Released AdaIR: 0.0% everywhere.

Mask on vs mask off, identical weights:

| Task | Mask off | Mask on | Gain | Images improved | p |
|---|---|---|---|---|---|
| Dehazing | 28.118 | 28.362 | +0.244 | 64.7% | 3.3e-03 |
| Deraining | 38.296 | 38.332 | +0.037 | 71.0% | 8e-05 |
| Denoise s15 | 34.128 | 34.128 | -0.000 | 54.4% | 0.81 n.s. |
| Denoise s25 | 31.469 | 31.470 | +0.000 | 54.4% | 0.36 n.s. |
| Denoise s50 | 28.202 | 28.203 | +0.001 | 76.5% | 2e-05 |
| **Overall** | 32.043 | 32.099 | +0.056 | 64.8% (241/372) | 4e-08 |

The mask is genuinely used but the gain is small; almost all of it is dehazing. The AdaIR paper's Table 7
attributes +1.58 dB to this module.

### B3. Teacher ablation steps 1-9, trained on single tasks + mixtures (slide 70)
Held-out test sets. Noise = average of s15/25/50.

| Step | Variant | Haze+noise | Haze | Noise (avg) | Rain | H+N vs original | H+N vs previous |
|---|---|---|---|---|---|---|---|
| 1 | Original AdaIR (released) | 15.74 | 31.05 | 31.24 | 38.62 | - | - |
| 2 | Mask off, trained on the mix | 22.00 | 30.91 | 30.90 | 38.21 | +6.26 | vs 1: +6.26 (p<0.001) |
| 3 | **Mask on (repaired mask)** | **22.38** | 30.93 | 30.98 | 38.21 | +6.64 | vs 2: +0.39 (p=0.004) |
| 4 | L-H gate removed | 19.76 | 30.96 | 30.44 | 38.07 | +4.02 | vs 3: -2.62 (p<0.001) |
| 5 | H-L gate removed | 22.07 | 30.91 | 30.96 | 38.22 | +6.33 | vs 3: -0.32 (p<0.001) |
| 6 | Threshold by energy (cut where share q of energy lies, q starts 50%) | 22.28 | 30.92 | 30.87 | 38.25 | +6.54 | vs 3: -0.11 (p=0.922) |
| 7 | Per-band weights (one weight per band, chosen per photo) | 22.38 | 30.94 | 30.85 | 38.22 | +6.64 | vs 3: -0.00 (p=0.002) |
| 8 | Per-band weights that also see noise (spread) | 22.54 | 30.92 | 30.83 | 38.23 | +6.80 | vs 7: +0.16 (p=0.039) |
| 9 | Energy threshold + noise-aware weights | 22.21 | 30.94 | 30.85 | 38.25 | +6.47 | vs 8: -0.33 (p=0.012) |

### B4. Rectangle mask vs arbitrary (shaped) masks (slide 81)
"Arbitrary mask" = the 4 shaped bands (dot / star / lobe / rest).

PSNR:

| Test | Original AdaIR | Step 3: rectangle mask | Step 8: rectangle + band weights + spread | Arbitrary mask |
|---|---|---|---|---|
| Rain | 38.62 | 38.21 | 38.23 | 38.32 |
| Noise s15 | 34.10 | 33.83 | 33.61 | 33.83 |
| Noise s25 | 31.45 | 31.24 | 31.11 | 31.20 |
| Noise s50 | 28.18 | 27.88 | 27.78 | 27.94 |
| Haze | 31.05 | 30.93 | 30.92 | 30.93 |
| Haze + rain | 20.25 | 20.35 | 20.38 | 20.31 |
| Haze + noise | 15.74 | 22.38 | 22.54 | 22.38 |
| Rain + noise | 24.51 | 23.55 | 23.52 | 23.62 |
| Mean, single tasks | 32.68 | 32.41 | 32.33 | 32.45 |
| Mean, mixtures | 20.17 | 22.09 | 22.15 | 22.10 |

SSIM:

| Test | Original AdaIR | Step 3 | Step 8 | Arbitrary mask |
|---|---|---|---|---|
| Rain | 0.9828 | 0.9815 | 0.9815 | 0.9819 |
| Noise s15 | 0.9347 | 0.9331 | 0.9324 | 0.9331 |
| Noise s25 | 0.8914 | 0.8898 | 0.8895 | 0.8895 |
| Noise s50 | 0.8016 | 0.7991 | 0.7986 | 0.7998 |
| Haze | 0.9796 | 0.9789 | 0.9789 | 0.9791 |
| Haze + rain | 0.8205 | 0.8154 | 0.8155 | 0.8173 |
| Haze + noise | 0.7168 | 0.7508 | 0.7480 | 0.7626 |
| Rain + noise | 0.7371 | 0.7194 | 0.7184 | 0.7206 |

### B5. Mask shape learning rate (slide 82)
| Test | Arbitrary mask | Shape LR x10 | Shape LR x100 |
|---|---|---|---|
| Rain | 38.32 | 38.32 | 38.41 |
| Noise s15 | 33.83 | 33.84 | 33.91 |
| Noise s25 | 31.20 | 31.23 | 31.29 |
| Noise s50 | 27.94 | 27.83 | 28.01 |
| Haze | 30.93 | 30.88 | 30.94 |
| Haze + rain | 20.31 | 20.32 | 20.30 |
| Haze + noise | 22.38 | 22.47 | 22.30 |
| Rain + noise | 23.62 | 23.72 | 23.66 |
| Mean, single tasks | 32.45 | 32.42 | 32.51 |
| Mean, mixtures | 22.10 | 22.17 | 22.09 |

### B6. From-scratch AdaIR variants after epoch 5 of 20 (slide 88)
`*` = v_selfattention differs from v_maskfix per image (p < 0.05).

| Test | AdaIR (single-task data) | AdaIR (+ mixtures) | v_maskfix (+ mixtures) | v_selfattention (+ mixtures, CDD-11) |
|---|---|---|---|---|
| Rain | 33.09 | 33.16 | 33.03 | 33.19* |
| Noise s15 | 33.45 | 33.09 | 33.34 | 33.10* |
| Noise s25 | 30.78 | 30.49 | 30.70 | 30.54* |
| Noise s50 | 27.41 | 27.14 | 27.30 | 27.20* |
| Haze | 28.73 | 28.95 | 28.71 | 27.91* |
| Haze + noise | 15.72 | 24.20 | 21.08 | 22.37* |
| Rain + noise | 24.49 | 28.72 | 28.81 | 28.66* |
| Haze + rain (our test) | 20.87 | 25.86 | 25.84 | 19.98* |
| Haze + rain (CDD-11 test) | 20.40 | 20.31 | 20.18 | 22.02* |
| Mean, single tasks | 30.69 | 30.57 | 30.61 | 30.39 |

### B7. Best student vs v_selfattention vs original AdaIR (slide 96)
v_selfattention at epoch 5 of 20. Brackets: S54 vs original AdaIR.

| Test | v_selfattention | S54 (student) | Original AdaIR |
|---|---|---|---|
| Rain100L | 33.19 | 37.08 | 38.62 |
| SOTS haze (424 valid) | 27.42 | 31.33 | 30.06 |
| Noise s15 | 33.10 | 33.80 (-0.3) | 34.10 |
| Noise s25 | 30.54 | 31.16 (-0.3) | 31.45 |
| Noise s50 | 27.20 | 27.92 (-0.26) | 28.18 |
| Balanced single-task mean3 | 30.30 | 33.12 (-0.19) | 33.31 |
| Synthetic haze + rain | 19.98 | 20.30 (+0.05) | 20.25 |
| Haze + noise | 22.37 | 15.72 | 15.74 |
| Rain + noise | 28.66 | 24.49 | 24.51 |
| CDD-11 haze + rain | 22.02 | 19.79 | 18.67 |

### B8. Students vs released AdaIR (slide 91)
Student work is the student team's; kept here as the reference the teacher has to beat.

| Model | Noise s15 / 25 / 50 | Noise | Rain | Haze (SOTS, unseen scenes) | Mean3 | SOTS training copies | O-HAZE | NH-HAZE |
|---|---|---|---|---|---|---|---|---|
| Released AdaIR | 34.12 / 31.46 / 28.18 | 31.25 | 38.64 | 30.07 (+6.5) | 33.32 | 36.59 | 16.22 | 12.15 |
| S11 | 33.79 / 31.16 / 27.92 | 30.96 | 36.22 | 30.42 (+4.9) | 32.53 | 34.49 | 16.31 | 12.17 |
| S48 | 33.79 / 31.15 / 27.90 | 30.95 | 37.13 | 30.29 (+5.1) | 32.79 | 34.57 | 16.45 | 12.21 |
| S54 | 33.81 / 31.17 / 27.92 | 30.97 | 37.10 | 31.34 (+3.6) | 33.14 | 35.55 | 16.38 | 12.16 |

### Note on "original AdaIR" haze numbers
They differ between tables because the test sets differ: 22.80 (B2, own synthetic haze),
31.05 (B3/B4, held-out haze set), 30.06-30.07 (B7/B8, SOTS outdoor). Compare within a table only.

### A5. Shaped bands + BSA (`patches/shaped_bands.py`), untrained (2026-10-19)
`python tools/check_shaped_bands.py`, figures from `python tools/plot_bands.py`
(`figures/bands_start_masks.png`, `figures/bands_start_kodim.png`).

Masks (random perturbed shapes, 4 samples): min 0, max 1.0000, max |sum - 1| = 1.2e-7 at 16x16, 33x47,
64x96, 256x384. Bands: max |imag| / max |real| <= 1.8e-7, max |sum of bands - P| <= 1.4e-6 (before the
DFT-mirror symmetrisation imag/real was 0.13 at 16x16 and 0.09 at 64x96). BSA at init vs identity: 0.0.
All new parameters get gradients after one Adam step.

Band areas at the starting shapes (r50 = 0.10):

| Map | dot | star | lobe | rest |
|---|---|---|---|---|
| 16x16 | 1.4% | 10.9% | 26.1% | 61.6% |
| 32x32 | 1.4% | 9.1% | 26.5% | 63.0% |
| 64x64 | 1.4% | 8.5% | 26.7% | 63.4% |
| 128x128 to 512x512 | 1.4% | 8.2-8.3% | 26.8% | 63.6% |

(Old v_selfattention_improved fre3, slide 99: 1 / 11 / 29 / 60%.)

Cost (RTX 4080 SUPER, fp32):

| Model | Params | Train step 4x3x128x128 fwd+bwd | Train memory | Inference 1x3x512x768 | Inference memory |
|---|---|---|---|---|---|
| original AdaIR | 28.78M | 239 ms | 12.53 GB | 474 ms | 3.55 GB |
| shaped bands + BSA | 31.13M | 267 ms | 13.15 GB | 510 ms | 3.57 GB |

Real images (Kodak24, untrained model, starting shapes): mean 50%-energy radius r50 and band areas
dot / star / lobe / rest per AFLB:

| Noise sigma | fre1 r50 | fre1 areas | fre2 r50 | fre2 areas | fre3 r50 | fre3 areas |
|---|---|---|---|---|---|---|
| 0 | 0.128 | 2.4 / 7.7 / 26.7 / 63.2% | 0.068 | 1.1 / 8.6 / 26.8 / 63.6% | 0.029 | 0.5 / 9.0 / 26.8 / 63.7% |
| 15 | 0.133 | 2.6 / 7.6 / 26.7 / 63.2% | 0.073 | 1.2 / 8.5 / 26.8 / 63.6% | 0.030 | 0.6 / 9.0 / 26.8 / 63.7% |
| 25 | 0.145 | 3.0 / 7.3 / 26.7 / 63.0% | 0.084 | 1.4 / 8.3 / 26.8 / 63.5% | 0.034 | 0.6 / 9.0 / 26.8 / 63.7% |
| 50 | 0.214 | 5.6 / 6.0 / 26.7 / 61.7% | 0.159 | 3.7 / 6.9 / 26.8 / 62.6% | 0.061 | 1.2 / 8.5 / 26.8 / 63.5% |

The dot follows the image: noise adds high-frequency energy, so the 50% radius grows.

### A6. Bounded mask shapes (2026-10-19)
`python tools/check_shaped_bands.py` (bounded default), `python tools/plot_bounds.py` -> `figures/bands_bounds.png`.

Decoded starting shapes vs INIT_SHAPE: max diff 2.4e-8. Raw SGB outputs in [-50, 50] (plus 1000 random draws
with std 20) all decode inside the bounds:

| Param | Start | Bounds | Space |
|---|---|---|---|
| dot_scale (x r50) | 1.0 | 0.5 - 2.0 | log |
| star_theta | 0 | -22.5 - +22.5 deg | linear |
| star_p | 0.5 | 0.4 - 1.0 (first 0.25: thin-cross collapse, see log) | linear |
| star_size | 0.75 | 0.4 - 0.95 | linear |
| star_aspect | 1.0 | 2/3 - 3/2 | log |
| lobe_vertex | 0.6 | 0.4 - 0.9 | linear |
| lobe_curv | 0.4 | 0.1 - 1.5 | log |
| lobe_theta | 0 | -30 - +30 deg | linear |

Band areas (dot / star / lobe / rest, 128x128, r50 = 0.1) at the extremes, from `figures/bands_bounds.png`:
start 1 / 8 / 27 / 64%; star_p 0.4: 1 / 4 / 27 / 68%; star_p 1.0: 1 / 27 / 25 / 46%; star_size 0.4: 1 / 2 / 27 / 70%;
star_size 0.95: 1 / 14 / 26 / 58%; lobe_vertex 0.4: 1 / 8 / 46 / 45%; lobe_vertex 0.9: 1 / 8 / 4 / 86%;
lobe_curv 0.1: 1 / 8 / 36 / 54%; lobe_curv 1.5: 1 / 8 / 14 / 76%; dot_scale 2: 4 / 6 / 27 / 63%.
All earlier shaped-band checks (A5) unchanged with bounds on.

### A7. Pixel L1 + 0.1 FFT L1: size of the terms (2026-10-19)
`python tools/check_losses.py`. fft_l1 vs SFNet's training code: difference 0.0. Kodak24 random crops
(48 per size); "AdaIR output" = released adair3d on the sigma-25 crops.

| Error | Crop | L_pix | L_fft (unnormalised) | L_fft / L_pix | FFT share of total at w 0.1 | ortho: L_fft / L_pix | ortho share |
|---|---|---|---|---|---|---|---|
| noisy sigma 25 input | 128 | 0.0758 | 6.873 | 90.7 | 90.1% | 0.71 | 6.6% |
| AdaIR output on sigma 25 | 128 | 0.0176 | 1.518 | 86.5 | 89.6% | 0.68 | 6.3% |
| hazy input (t 0.5, A 0.9) | 128 | 0.2376 | 2.012 | 8.5 | 45.9% | 0.07 | 0.7% |
| noisy sigma 25 input | 256 | 0.0757 | 13.725 | 181.4 | 94.8% | 0.71 | 6.6% |
| AdaIR output on sigma 25 | 256 | 0.0180 | 3.201 | 178.1 | 94.7% | 0.70 | 6.5% |
| hazy input (t 0.5, A 0.9) | 256 | 0.2392 | 4.323 | 18.1 | 64.4% | 0.07 | 0.7% |

Under bf16 autocast the loss is fp32 and gradients are finite.

### A8. DCPT functional check (2026-10-19)
`python tools/check_dcpt.py --iters 1500 --batch 2` on the bounded shaped-band AdaIR. Synthetic degradations on
Kodak24 128 crops (noise sigma 15/25/50, haze t 0.3-0.7 A 0.7-1.0, Gaussian blur sigma 1.5-3, low light),
4 classes, images 1-20 train, 21-24 held out. Not a real pre-training run (no datasets yet).

- Classification pass stops after decoder_level1 (refinement calls: 0); features 96x128x128, 96x64x64, 192x32x32.
- L_cls alone gives gradient to the encoder (patch_embed 39.1) and all AFLBs (conv1 2.9e-4 / 2.6e-4 / 6.4e-4,
  fre3 SGB base 4.2e-7; para1 = 0.1).
- Classifier 7.45M params; 435 ms / iteration, 12.5 GB peak (batch 2, fp32).

| Iterations | L_pix (first -> last 10%) | L_cls | train acc | held-out acc (chance 0.25) | held-out per class after (noise / haze / blur / low light) |
|---|---|---|---|---|---|
| 400 | 0.047 -> 0.031 | 0.800 -> 0.408 | 0.33 -> 0.57 | 0.19 -> 0.57 | 0.00 / 0.25 / 0.89 / 1.00 |
| 1500 | 0.039 -> 0.012 | 0.542 -> 0.069 | 0.50 -> 0.89 | 0.19 -> 0.82 | 1.00 / 1.00 / 0.42 / 0.97 |

### A9. fp32 vs bf16 (2026-10-19)
`python tools/check_precision.py`. RTX 4080 SUPER 16 GB; TF32 on for cuDNN convs (PyTorch default), off for matmul.

Training step, shaped-band AdaIR + PixelFFTLoss + AdamW, 128x128 crops:

| Batch | fp32 ms / step | fp32 peak | bf16 ms / step | bf16 peak | bf16 speed-up | ms / image fp32 -> bf16 |
|---|---|---|---|---|---|---|
| 2 | 212 | 6.8 GB | 224 | 3.8 GB | 0.95x | 106 -> 112 |
| 4 | 271 | 13.3 GB | 239 | 7.1 GB | 1.13x | 68 -> 60 |
| 6 | OOM | | 276 | 10.4 GB | | -> 46 |
| 8 | OOM | | 331 | 13.7 GB | | -> 41 |
| 12, 16 | OOM | | OOM | | | |

Best throughput: fp32 batch 4 = 68 ms / image; bf16 batch 8 = 41 ms / image (1.64x).

Released AdaIR (adair3d, frequency step in fp32) inference on Kodak24 sigma 25: fp32 32.534 dB, bf16 32.519 dB;
bf16 - fp32 per image: mean -0.015, min -0.031, max -0.003 dB (worse on every image); max pixel diff 0.0095.
-> evaluate / deploy-reference in fp32.

Shaped-band model, one training step bf16 vs fp32 (same weights, para1 0.1): output rel. diff 3.1e-3,
gradient cosine 0.99998, gradient rel. diff 7.0e-3. Training-quality effect still to be measured with a matched run.

### A10. Evaluation check: released AdaIR (adair3d.ckpt) vs the paper (2026-10-19)
`python eval_fyp.py --ckpt ckpt/adair3d.ckpt --variant original --sets paper3 sots_unseen sots_seen` (protocol adair, fp32).

| Set | Paper Table 1 (PSNR / SSIM) | Ours | Old deck |
|---|---|---|---|
| BSD68 sigma 15 | 34.12 / 0.935 | 34.119 / 0.9353 | 34.12 |
| BSD68 sigma 25 | 31.45 / 0.892 | 31.462 / 0.8921 | 31.46 |
| BSD68 sigma 50 | 28.19 / 0.802 | 28.182 / 0.8019 | 28.18 |
| Rain100L | 38.64 / 0.983 | 38.641 / 0.9830 | 38.64 |
| SOTS outdoor (500) | 31.06 / 0.980 | 31.062 / 0.9802 | |
| SOTS unseen (424) | | 30.072 / 0.9785 | 30.07 |
| SOTS seen in OTS training (76) | | 36.590 / 0.9894 | 36.59 ("SOTS training copies") |

BSD68 noise differs from the paper's draw (seeded per image), so +-0.01 dB there is noise.

### A11. Data checks (2026-10-19)
- SOTS outdoor vs OTS clear (32x32 grey cosine of the best match, 492 gt): [0, 0.8) 156, [0.8, 0.9) 161,
  [0.9, 0.95) 93, [0.95, 0.98) 7, [0.98, 0.999) 0, [0.999, 1] 75. The 75 are pixel-identical -> 76 hazy inputs seen, 424 unseen.
- Fixed mixture test sets: haze_noise25 500 (424 unseen), rain_noise25 100, haze_rain 500 (424 unseen), haze_rain_cdd11 200.
- Training throughput with the real data loader (12 workers), shaped AdaIR, 128 crops, PixelFFTLoss:
  restore fp32 batch 4: 14.5 img/s (13.5 GB); restore bf16 batch 8: 23.3 img/s (13.8 GB); DCPT stage fp32 batch 2:
  4.8 img/s (12.7 GB); original AdaIR fp32 batch 4: 15.3 img/s.
  -> one aio3_mix epoch (159,567 crops): 3.1 h fp32 / 1.9 h bf16; one aio3 epoch (111,567): 2.1 h / 1.3 h.

### A12. True fp32 vs TF32 vs bf16 (2026-10-19)
Shaped AdaIR training step, batch 4, 128 crops, PixelFFTLoss, AdamW: true fp32 (TF32 off) 74.7 ms / image;
TF32 convs + matmuls 61.1 ms; bf16 autocast 58.8 ms (41.4 ms at batch 8, A9). One 3x3 conv (96 -> 96, 64x64) vs a
float64 reference, relative error: fp32 3.2e-7, TF32 3.2e-7 (cuDNN picked a non-TF32 kernel for this shape),
bf16 2.9e-3. Released AdaIR eval in true fp32: BSD68 sigma 25 31.462 / 0.8921, Rain100L 38.641 / 0.9830
(identical to the TF32-default run in A10).
Decision: true fp32 everywhere. aio3_mix epoch ~ 159,567 x 74.7 ms ~ 3.3 h (vs 2.7 h TF32, 1.8 h bf16 batch 8).

### A13. Starting our model from the released backbone (2026-10-19)
First 10 images of each set, protocol adair, true fp32.

| Model | Rain100L | BSD68 sigma 25 | SOTS unseen |
|---|---|---|---|
| released AdaIR | 38.394 | 31.442 | 29.970 |
| released AdaIR, frequency branch off (para1 = 0) | 38.217 | 31.441 | 29.959 |
| ours at init (backbone + para2 from released, fresh AFLBs) | 38.217 | 31.441 | 29.959 |
| ours at init, para2 not carried over (= 1) | 6.094 | 4.186 | 5.644 |

Fresh in ours: 150 tensors (fre1/2/3: sgb, band_ca, bsa, merge, channel_cross_agg, conv1, para1). The released
frequency branch is worth 0.18 dB on Rain100L and ~0.01 dB elsewhere.
Frozen-backbone smoke test (3 frozen + 3 unfrozen steps): backbone tensors changed vs released after step 3: 0 / 497,
after step 6: 497 / 497; trainable 5.00M frozen / 31.13M unfrozen; frozen phase 20 img/s at 8.9 GB (batch 4).

### A14. Our model, training progress (2026-10-20 12:04)
Stage 1 `ours_dcpt` (DCPT warm-up, backbone frozen) finished 07:20 (6.3 h). DCPT top-1 on test images (10 per set):
0.90 at the end (rain100l, sots_unseen, haze_noise25, rain_noise25, haze_rain, haze_rain_cdd11 all 1.00; bsd68_s25
0.30). Train accuracy ~0.94 by step 1,500.
Stage 2 `ours_ft` first in-training validation, step 5,000 = 1.0 epoch, EMA weights, first 10 images per set (PSNR / SSIM):

| Set | ours_ft @ 1.0 epoch | released AdaIR, same 10 images (A13) |
|---|---|---|
| bsd68_s25 | 31.121 / 0.8939 | 31.442 |
| rain100l | 38.648 / 0.9823 | 38.394 |
| sots_unseen | 29.815 / 0.9779 | 29.970 |
| haze_noise25_unseen | 25.691 / 0.8456 | (not measured on these 10; full set 15.74 in B7) |
| rain_noise25 | 30.076 / 0.8624 | (full set 24.51 in B7) |
| haze_rain_unseen | 26.976 / 0.9250 | |
| haze_rain_cdd11 | 26.062 / 0.9443 | (full set 18.67 in B7) |
Early, 10-image numbers only; the comparison that counts is the full eval of both models at 20 epochs.

### A15. Our model, in-training validation through 3 epochs (2026-10-20 22:33)
EMA weights, first 10 images per set, PSNR. Released AdaIR on the same 10 images from A13 where measured.

| Step (epoch) | bsd68_s25 | rain100l | sots_unseen | haze_noise25 | rain_noise25 | haze_rain (ours) | haze_rain_cdd11 |
|---|---|---|---|---|---|---|---|
| 5,000 (1.00) | 31.121 | 38.648 | 29.815 | 25.691 | 30.076 | 26.976 | 26.062 |
| 10,000 (2.01) | 31.274 | 38.709 | 29.926 | 25.940 | 30.230 | 27.607 | 27.594 |
| 15,000 (3.01) | 31.288 | 38.773 | 30.404 | 25.749 | 30.281 | 27.902 | 28.991 |
| 20,000 (4.01) | 31.291 | 38.778 | 30.336 | 25.413 | 30.325 | 27.823 | 29.012 |
| 25,000 (5.01) | 31.365 | 38.821 | 30.155 | 24.922 | 30.327 | 27.631 | 29.420 |
| 30,000 (6.02) | 31.354 | 38.837 | 29.942 | 25.107 | 30.361 | 27.627 | 29.323 |
| 35,000 (7.02) | 31.360 | 38.813 | 30.012 | 25.415 | 30.367 | 27.974 | 29.597 |
| 40,000 (8.02) | 31.335 | 38.827 | 30.326 | 24.962 | 30.380 | 28.275 | 29.861 |
| released AdaIR (A13) | 31.442 | 38.394 | 29.970 | | | | |
Step 18,000 at 22:30 (3.61 epochs), 13.3 img/s, ~55 h left. Paused 12:44-15:45 (GPU share) without loss.

### A16. Are the new frequency blocks used? ours_ft at step 24,000 (4.8 epochs) (2026-10-21 03:00)
EMA weights, 6 images per set, centre 256 crops, CPU. "Off" = para1 = 0 in all three AFLBs (branch output removed).

| Set | Branches on | Branches off | On - off |
|---|---|---|---|
| bsd68_s25 | 31.046 | 31.017 | +0.029 |
| rain100l | 39.929 | 39.915 | +0.013 |
| sots_unseen | 31.813 | 31.802 | +0.011 |
| haze_noise25_unseen | 25.427 | 25.444 | -0.017 |
| rain_noise25 | 30.893 | 30.892 | +0.001 |
| haze_rain_cdd11 | 32.969 | 32.993 | -0.024 |

AFLB change to the decoder feature |agg * para1| / |y * para2|: fre1 0.093, fre2 0.016, fre3 0.047 (released AdaIR:
0.033 / 0.124 / 0.000). para1 mean |.|: 0.0020 / 0.0072 / 0.0060 (released 0.0226 / 0.0380 / 0.0012).
Train loss still falling (total per 5k-step window: 0.1182, 0.1050, 0.1036, 0.1026, 0.1016); band areas moving (fre2 dot
8 -> 14%, lobes wider in all AFLBs). So far the gains over the released model come from fine-tuning the backbone on
the new data / loss, not from the new blocks: the "ignored new blocks" risk (log.md DECISION) is showing.

### A17. Learned mask shapes at 5 epochs (`/home/minura/Himeth/results/mask_shapes/`, 2026-10-21 03:30)
ours_ft step 25,000 (5.01 epochs), EMA weights, 20 test images per degradation, centre 256 crops
(`tools/plot_mask_shapes.py`; figures masks_grid.png + one per degradation, numbers in shape_params.csv).
Band areas dot / star / lobe / rest (%), clean -> CDD-11 haze+rain: fre1 4/8/14/75 -> 13/4/12/71;
fre2 2/8/30/60 -> 9/4/31/56; fre3 1/6/38/56 -> 1/5/38/55.
- fre1 (deepest, 32 px at 256 input) moved most, and several params sit at or near their bounds: star angle
  -20.5 to -21.8 deg (bound -22.5), star aspect 0.70-0.74 (bound 0.667), lobe vertex 0.85-0.88 (bound 0.9),
  lobe curvature 0.101-0.104 (bound 0.1), lobe angle +14 to +18 deg. The lobes are pushed out to the edge.
- fre2 stays close to the start (p 0.50, size 0.75, aspect 1.02, vertex 0.58, curv 0.34, angles ~1 deg).
- fre3 moved a little (p 0.45, size 0.70, aspect 0.87, curv 0.14-0.15, lobe angle 3.5-4 deg).
- Per-degradation adaptation is mostly the dot (it follows the image's 50%-energy radius: fre1 dot_r 0.17 haze,
  0.19 clean / rain, 0.24 noise s50, 0.38 CDD-11 haze+rain) plus 1-3.5 deg angle shifts for haze types; the
  star / lobe shapes are nearly the same for every degradation, i.e. the shape generator adapts very little per image.

### A18. Are the new frequency blocks used? ours_ft at step 50,000 (10.0 epochs) (2026-10-21 20:20)
Same check as A16 (`tools/check_branch_usage.py`, EMA weights, first 6 images per set, centre 256 crops, CPU; numbers
in /home/minura/Himeth/results/branch_usage/step50000.json). "Off" = para1 = 0 in all three AFLBs.

| Set | Branches on | Branches off | On - off | (A16, 4.8 ep) |
|---|---|---|---|---|
| bsd68_s25 | 31.133 | 31.104 | +0.030 | +0.029 |
| rain100l | 40.065 | 40.043 | +0.021 | +0.013 |
| sots_unseen | 31.204 | 31.156 | +0.048 | +0.011 |
| haze_noise25_unseen | 25.570 | 25.580 | -0.010 | -0.017 |
| rain_noise25 | 30.941 | 30.939 | +0.001 | +0.001 |
| haze_rain_cdd11 | 33.307 | 33.528 | **-0.221** | -0.024 |

AFLB change to the decoder feature |agg * para1| / |y * para2|: fre1 0.041, fre2 0.032, fre3 0.049 (A16: 0.093 /
0.016 / 0.047). para1 mean |.|: 0.0019 / 0.0092 / 0.0085 (A16: 0.0020 / 0.0072 / 0.0060). Train loss per 5k-step
window: 0.1182, 0.1050, 0.1036, 0.1026, 0.1015, 0.1018, 0.1004, 0.1000, 0.0995, 0.0990 (still falling slowly). Band
areas from the last training batch (dot / star / lobe / rest): fre1 6 / 0.2 / 12 / 82%, fre2 13 / 2 / 29 / 55%, fre3
2 / 5 / 40 / 54%. The fre1 star has nearly vanished (0.2%).
Reading: after 10 epochs the new blocks still add about +0.03 dB on 4 of 6 sets and cost 0.22 dB on CDD-11 haze+rain
(6 images). The output barely depends on them, and para1 is still ~0.002-0.009. Our gains over the released model so
far come from fine-tuning the backbone (plus the FFT loss / DCPT), which the baseline also gets (except FFT loss / DCPT).
The ours-vs-baseline comparison decides whether ours ends up ahead.

### A19. Ours vs the baseline at matched steps (in-training validation, EMA, first 10 images per set)
Both fine-tune from the released adair3d.ckpt on aio3_mix with the same schedule (32 crops / step). Ours = shaped
bands + DCPT warm-up stage before step 0 + L1 + 0.1 FFT; baseline = original AdaIR, full released weights, L1
(Elgin). Start = the released model (baseline 60-step bench on Elgin; first three sets also measured on qbits:
31.442 / 38.394 / 29.970).

| Step (epochs) | Model | bsd68_s25 | rain100l | sots_unseen | haze_noise25 | rain_noise25 | haze_rain | cdd11 |
|---|---|---|---|---|---|---|---|---|
| 0 | released | 31.44 | 38.40 | 29.96 | 16.01 | 24.61 | 21.06 | 19.34 |
| 5,000 (1.0) | baseline | 31.118 | 38.198 | 29.563 | 25.820 | 29.905 | 26.410 | 25.659 |
| 5,000 (1.0) | ours | 31.121 | 38.648 | 29.815 | 25.691 | 30.076 | 26.976 | 26.062 |
| 5,000 | ours - baseline | +0.003 | **+0.450** | **+0.252** | -0.129 | +0.171 | **+0.566** | **+0.403** |
| 10,000 (2.0) | baseline | 30.812 | 38.261 | 29.681 | 25.659 | 30.057 | 26.502 | 26.686 |
| 10,000 (2.0) | ours | 31.274 | 38.709 | 29.926 | 25.940 | 30.230 | 27.607 | 27.594 |
| 10,000 | ours - baseline | **+0.462** | **+0.448** | **+0.245** | **+0.281** | +0.173 | **+1.105** | **+0.908** |
| 15,000 (3.0) | baseline | 31.149 | 38.306 | 30.091 | 25.855 | 30.120 | 26.980 | 27.621 |
| 15,000 (3.0) | ours | 31.288 | 38.773 | 30.404 | 25.749 | 30.281 | 27.902 | 28.991 |
| 15,000 | ours - baseline | +0.139 | **+0.467** | **+0.313** | -0.106 | +0.161 | **+0.922** | **+1.370** |
| 20,000 (4.0) | baseline | 31.079 | 38.338 | 29.753 | 26.020 | 30.155 | 26.901 | 28.308 |
| 20,000 (4.0) | ours | 31.291 | 38.778 | 30.336 | 25.413 | 30.325 | 27.823 | 29.012 |
| 20,000 | ours - baseline | +0.212 | **+0.440** | **+0.583** | **-0.607** | +0.170 | **+0.922** | **+0.704** |
| 25,000 (5.0) | baseline | 31.234 | 38.364 | 29.549 | 25.133 | 30.186 | 26.767 | 28.419 |
| 25,000 (5.0) | ours | 31.365 | 38.821 | 30.155 | 24.922 | 30.327 | 27.631 | 29.420 |
| 25,000 | ours - baseline | +0.131 | **+0.457** | **+0.606** | -0.211 | +0.141 | **+0.864** | **+1.001** |
| 30,000 (6.0) | baseline | 31.240 | 38.367 | 30.046 | 25.415 | 30.187 | 26.994 | 28.765 |
| 30,000 (6.0) | ours | 31.354 | 38.837 | 29.942 | 25.107 | 30.361 | 27.627 | 29.323 |
| 30,000 | ours - baseline | +0.114 | **+0.470** | -0.104 | **-0.308** | +0.174 | **+0.633** | **+0.558** |
| 35,000 (7.0) | baseline | 31.284 | 38.357 | 29.963 | 24.985 | 30.217 | 26.629 | 29.329 |
| 35,000 (7.0) | ours | 31.360 | 38.813 | 30.012 | 25.415 | 30.367 | 27.974 | 29.597 |
| 35,000 | ours - baseline | +0.076 | **+0.456** | +0.049 | **+0.430** | +0.150 | **+1.345** | +0.268 |
| 40,000 (8.0) | baseline | 31.156 | 38.369 | 29.868 | 25.488 | 30.231 | 26.978 | 29.310 |
| 40,000 (8.0) | ours | 31.335 | 38.827 | 30.326 | 24.962 | 30.380 | 28.275 | 29.861 |
| 40,000 | ours - baseline | +0.179 | **+0.458** | **+0.458** | **-0.526** | +0.149 | **+1.297** | **+0.551** |
| 45,000 (9.0) | baseline | 31.323 | 38.319 | 29.594 | 25.147 | (report truncated) | | |
| 50,000 (10.0) | baseline | 31.256 | 38.353 | 29.700 | 25.428 | 30.244 | 27.214 | 29.727 |
| 50,000 (10.0) | ours | 31.386 | 38.871 | 30.003 | 25.050 | 30.410 | 28.053 | 30.576 |
| 50,000 | ours - baseline | +0.130 | **+0.518** | **+0.303** | **-0.378** | +0.166 | **+0.839** | **+0.849** |
| 55,000 (11.0) | baseline | 31.274 | 38.412 | 29.877 | 25.690 | 30.258 | 27.189 | 30.397 |
| 55,000 (11.0) | ours | 31.377 | 38.871 | 29.989 | 25.053 | 30.416 | 27.944 | 30.770 |
| 55,000 | ours - baseline | +0.103 | **+0.459** | +0.112 | **-0.637** | +0.158 | **+0.755** | **+0.373** |
| 60,000 (12.0) | baseline | 31.349 | 38.404 | 29.877 | 25.099 | 30.266 | 27.127 | 30.087 |
| 60,000 (12.0) | ours | 31.414 | 38.855 | 30.011 | 24.749 | 30.411 | 27.977 | 31.111 |
| 60,000 | ours - baseline | +0.065 | **+0.451** | +0.134 | **-0.350** | +0.145 | **+0.850** | **+1.024** |
| 65,000 (13.0) | baseline | 31.345 | 38.436 | 29.692 | 24.878 | 30.277 | 27.030 | 30.216 |
| 65,000 (13.0) | ours | 31.346 | 38.866 | 29.987 | 25.033 | 30.410 | 28.060 | 30.930 |
| 65,000 | ours - baseline | +0.001 | **+0.430** | **+0.295** | +0.155 | +0.133 | **+1.030** | **+0.714** |
| 70,000 (14.0) | baseline | 31.274 | 38.429 | 29.945 | 25.311 | 30.282 | 27.244 | 30.274 |
| 70,000 (14.0) | ours | 31.421 | 38.863 | 30.209 | 24.557 | 30.420 | 28.213 | 30.873 |
| 70,000 | ours - baseline | +0.147 | **+0.434** | **+0.264** | **-0.754** | +0.138 | **+0.969** | **+0.599** |
| 75,000 (15.0) | baseline | 31.329 | 38.448 | 29.930 | 25.183 | 30.284 | 27.115 | 30.284 |
| 75,000 (15.0) | ours | 31.401 | 38.862 | 30.128 | 24.947 | 30.420 | 28.174 | 30.954 |
| 75,000 | ours - baseline | +0.072 | **+0.414** | +0.198 | -0.236 | +0.136 | **+1.059** | **+0.670** |
| 80,000 (16.0) | baseline | 31.341 | 38.468 | 30.020 | 25.184 | 30.290 | 27.151 | 30.222 |
| 80,000 (16.0) | ours | 31.409 | 38.876 | 30.155 | 24.515 | 30.423 | 28.109 | 31.071 |
| 80,000 | ours - baseline | +0.068 | **+0.408** | +0.135 | **-0.669** | +0.133 | **+0.958** | **+0.849** |
| 85,000 (17.0) | baseline | 31.361 | 38.480 | 29.994 | 25.089 | 30.290 | 27.116 | 30.306 |
| 85,000 (17.0) | ours | 31.405 | 38.888 | 30.249 | 24.576 | 30.425 | 28.142 | 31.182 |
| 85,000 | ours - baseline | +0.044 | **+0.408** | **+0.255** | **-0.513** | +0.135 | **+1.026** | **+0.876** |
| 90,000 (18.0) | baseline | 31.362 | 38.482 | 29.878 | 25.082 | 30.295 | 27.064 | 30.514 |
| 90,000 (18.0) | ours | 31.401 | 38.891 | 30.264 | 24.818 | 30.429 | 28.151 | 31.277 |
| 90,000 | ours - baseline | +0.039 | **+0.409** | **+0.386** | **-0.264** | +0.134 | **+1.087** | **+0.763** |
| 95,000 (19.0) | baseline | 31.362 | 38.486 | 29.895 | 25.057 | 30.296 | 27.043 | 30.554 |
| 95,000 (19.0) | ours | 31.421 | 38.893 | 30.204 | 24.678 | 30.428 | 28.166 | 31.261 |
| 95,000 | ours - baseline | +0.059 | **+0.407** | **+0.309** | **-0.379** | +0.132 | **+1.123** | **+0.707** |
| 99,730 (20.0) | baseline | 31.361 | 38.485 | 29.892 | 25.022 | 30.297 | 27.058 | 30.536 |
| 99,730 (20.0) | ours | 31.426 | 38.885 | 30.194 | 24.648 | 30.426 | 28.156 | 31.328 |
| 99,730 | ours - baseline | +0.065 | **+0.400** | **+0.302** | **-0.374** | +0.129 | **+1.098** | **+0.792** |

Ours (for later rows): 10k 31.274 / 38.709 / 29.926 / 25.940 / 30.230 / 27.607 / 27.594; 20k 31.291 / 38.778 / 30.336 /
25.413 / 30.325 / 27.823 / 29.012; 30k 31.354 / 38.837 / 29.942 / 25.107 / 30.361 / 27.627 / 29.323; 40k 31.335 /
38.827 / 30.326 / 24.962 / 30.380 / 28.275 / 29.861; 50k 31.386 / 38.871 / 30.003 / 25.050 / 30.410 / 28.053 / 30.576.
At step 5,000 ours is ahead on 5 of 7 sets (rain +0.45, haze +0.25, haze+rain +0.57 / +0.40), equal on noise,
behind on haze+noise (-0.13). The baseline dipped below the released model on the single tasks (-0.3 to -0.4 dB);
ours didn't. Caveats: 10 images per set; ours also had the 1-epoch DCPT warm-up before step 0. Since the new blocks
barely matter (A18), the edge more likely comes from the FFT loss / DCPT stage than from the shaped bands.

### A20. Ours (ours_ft) finished: in-training validation at every epoch (EMA, first 10 images per set) (2026-10-23 07:18)
Finished 99,730 iterations (20.0 epochs) at 2026-10-23 07:18, no non-finite gradient. Weights kept (model + EMA) for
the epochs marked *: runs/ours_ft/iter_0020000.pt, iter_0040000.pt (full) and runs/ours_ft/epochs/step_*.pt;
epochs without * only have these validation numbers. Released model on the same images: 31.442 / 38.394 / 29.970 /
16.01 / 24.61 / 21.06 / 19.34.

| Step | Epoch | bsd68_s25 | rain100l | sots_unseen | haze_noise25 | rain_noise25 | haze_rain | cdd11 | mean 7 |
|---|---|---|---|---|---|---|---|---|---|
| 5,000 | 1.0 | 31.121 | 38.648 | 29.815 | 25.691 | 30.076 | 26.976 | 26.062 | 29.770 |
| 10,000 | 2.0 | 31.274 | 38.709 | 29.926 | 25.940 | 30.230 | 27.607 | 27.594 | 30.183 |
| 15,000 | 3.0 | 31.288 | 38.773 | 30.404 | 25.749 | 30.281 | 27.902 | 28.991 | 30.484 |
| 20,000 | 4.0* | 31.291 | 38.778 | 30.336 | 25.413 | 30.325 | 27.823 | 29.012 | 30.425 |
| 25,000 | 5.0 | 31.365 | 38.821 | 30.155 | 24.922 | 30.327 | 27.631 | 29.420 | 30.377 |
| 30,000 | 6.0 | 31.354 | 38.837 | 29.942 | 25.107 | 30.361 | 27.627 | 29.323 | 30.364 |
| 35,000 | 7.0 | 31.360 | 38.813 | 30.012 | 25.415 | 30.367 | 27.974 | 29.597 | 30.505 |
| 40,000 | 8.0* | 31.335 | 38.827 | 30.326 | 24.962 | 30.380 | 28.275 | 29.861 | 30.567 |
| 45,000 | 9.0 | 31.376 | 38.864 | 30.032 | 25.152 | 30.395 | 28.211 | 30.275 | 30.615 |
| 50,000 | 10.0 | 31.386 | 38.871 | 30.003 | 25.050 | 30.410 | 28.053 | 30.576 | 30.621 |
| 55,000 | 11.0 | 31.377 | 38.871 | 29.989 | 25.053 | 30.416 | 27.944 | 30.770 | 30.631 |
| 60,000 | 12.0* | 31.414 | 38.855 | 30.011 | 24.749 | 30.411 | 27.977 | 31.111 | 30.647 |
| 65,000 | 13.0* | 31.346 | 38.866 | 29.987 | 25.033 | 30.410 | 28.060 | 30.930 | 30.662 |
| 70,000 | 14.0* | 31.421 | 38.863 | 30.209 | 24.557 | 30.420 | 28.213 | 30.873 | 30.651 |
| 75,000 | 15.0* | 31.401 | 38.862 | 30.128 | 24.947 | 30.420 | 28.174 | 30.954 | 30.698 |
| 80,000 | 16.0* | 31.409 | 38.876 | 30.155 | 24.515 | 30.423 | 28.109 | 31.071 | 30.651 |
| 85,000 | 17.0* | 31.405 | 38.888 | 30.249 | 24.576 | 30.425 | 28.142 | 31.182 | 30.695 |
| 90,000 | 18.0* | 31.401 | 38.891 | 30.264 | 24.818 | 30.429 | 28.151 | 31.277 | 30.747 |
| 95,000 | 19.1* | 31.421 | 38.893 | 30.204 | 24.678 | 30.428 | 28.166 | 31.261 | 30.722 |
| 99,730 | 20.0* | 31.426 | 38.885 | 30.194 | 24.648 | 30.426 | 28.156 | 31.328 | 30.723 |

Best mean at epochs 18-20 (~30.72-30.75); flat from epoch 17 on (every set within +-0.15 dB). haze_noise25 peaked at
epoch 2 (25.940) and drifted down to ~24.6-24.8; cdd11 rose all the way (27.6 at epoch 2 -> 31.3).
Single tasks vs the released model (same 10 images), epoch 20: noise s25 -0.02, Rain100L +0.49, SOTS unseen +0.22.

### A21. Full test-set evaluation (the standard numbers for the paper) (2026-10-23)
`eval_fyp.py --sets main` (every image, AdaIR's test protocol: centre crop to a multiple of 16, true fp32, EMA weights
for our runs). PSNR / SSIM. Released = adair3d.ckpt measured here (runs/eval_released/adair3d_main.json); ours =
runs/ours_ft/epochs/step_0099730.pt, epoch 20 (runs/eval_ours_ft/epoch20_main.json). Baseline column to follow.

| Set | n | Paper (AdaIR, ICLR'25 Table 1) | Released (measured) | Ours, epoch 20 | Ours - released |
|---|---|---|---|---|---|
| BSD68 s15 | 68 | 34.12 / 0.935 | 34.119 / 0.9353 | 33.746 / 0.9350 | -0.373 |
| BSD68 s25 | 68 | 31.45 / 0.892 | 31.462 / 0.8921 | 31.152 / 0.8917 | -0.310 |
| BSD68 s50 | 68 | 28.19 / 0.802 | 28.182 / 0.8019 | 27.946 / 0.8029 | -0.236 |
| Rain100L | 100 | 38.64 / 0.983 | 38.641 / 0.9830 | 37.863 / 0.9826 | -0.778 |
| SOTS outdoor (all) | 500 | 31.06 / 0.980 | 31.062 / 0.9802 | 31.220 / 0.9809 | +0.158 |
| SOTS unseen | 424 | | 30.071 / 0.9785 | 30.209 / 0.9793 | +0.138 |
| SOTS seen in OTS | 76 | | 36.590 / 0.9894 | 36.861 / 0.9897 | +0.271 |
| Haze + noise s25 (all) | 500 | | 15.741 / 0.7173 | 24.933 / 0.8438 | +9.192 |
| Haze + noise s25 (unseen) | 424 | | 15.700 / 0.7159 | 24.444 / 0.8397 | +8.744 |
| Rain + noise s25 | 100 | | 24.510 / 0.7374 | 30.744 / 0.8735 | +6.234 |
| Haze + rain (all) | 500 | | 20.457 / 0.8096 | 29.006 / 0.9545 | +8.549 |
| Haze + rain (unseen) | 424 | | 20.336 / 0.8073 | 28.367 / 0.9526 | +8.031 |
| Haze + rain CDD-11 | 200 | | 18.670 / 0.7703 | 29.549 / 0.9615 | +10.879 |

The first-10-image subset reproduces the in-training validation exactly (31.426 / 38.885 / 30.194), but it was not
representative: on all of Rain100L ours is -0.78 dB vs released (+0.49 on the first 10), on BSD68 s25 -0.31 (-0.02).
The 10-image validation tracks trends, not final numbers.

Baseline column added (runs/eval_baseline/epoch6_main.json on Elgin; baseline_ft step 30,000 = epoch 6, EMA; Elgin GPU0,
training paused 50 min for it, no progress lost):

| Set | Paper | Released | Baseline, epoch 6 | Ours, epoch 20 | Ours - baseline |
|---|---|---|---|---|---|
| Noise s15 (BSD68) | 34.12 / 0.935 | 34.119 / 0.9353 | 33.619 / 0.9327 | 33.746 / 0.9350 | +0.127 |
| Noise s25 (BSD68) | 31.45 / 0.892 | 31.462 / 0.8921 | 31.035 / 0.8882 | 31.152 / 0.8917 | +0.117 |
| Noise s50 (BSD68) | 28.19 / 0.802 | 28.182 / 0.8019 | 27.695 / 0.7939 | 27.946 / 0.8029 | +0.251 |
| Rain (Rain100L) | 38.64 / 0.983 | 38.641 / 0.9830 | 37.566 / 0.9812 | 37.863 / 0.9826 | +0.297 |
| Haze (SOTS, all 500) | 31.06 / 0.980 | 31.062 / 0.9802 | 30.865 / 0.9793 | 31.220 / 0.9809 | +0.355 |
| Haze (SOTS, 424 unseen) |  | 30.071 / 0.9785 | 29.848 / 0.9776 | 30.209 / 0.9793 | +0.361 |
| Haze (SOTS, 76 seen in OTS) |  | 36.590 / 0.9894 | 36.540 / 0.9889 | 36.861 / 0.9897 | +0.321 |
| Haze + noise s25 (all 500) |  | 15.741 / 0.7173 | 25.209 / 0.8361 | 24.933 / 0.8438 | -0.276 |
| Haze + noise s25 (424 unseen) |  | 15.700 / 0.7159 | 24.809 / 0.8323 | 24.444 / 0.8397 | -0.365 |
| Rain + noise s25 |  | 24.510 / 0.7374 | 30.313 / 0.8657 | 30.744 / 0.8735 | +0.431 |
| Haze + rain (all 500) |  | 20.457 / 0.8096 | 28.225 / 0.9431 | 29.006 / 0.9545 | +0.781 |
| Haze + rain (424 unseen) |  | 20.336 / 0.8073 | 27.658 / 0.9408 | 28.367 / 0.9526 | +0.709 |
| Haze + rain (CDD-11) |  | 18.670 / 0.7703 | 27.077 / 0.9445 | 29.549 / 0.9615 | +2.472 |
| Avg, paper 5 (s15/25/50, rain, SOTS all) | 32.69 / 0.918 | 32.693 | 32.156 | 32.385 | +0.229 |
| Avg, 4 mixtures (all) | | 19.845 | 27.706 | 28.558 | +0.852 |

Ours (epoch 20) beats the baseline (epoch 6) on 11 of 13 sets: single tasks +0.12..+0.36, rain+noise +0.43, haze+rain
+0.71..+0.78, CDD-11 +2.47; behind only on haze+noise (-0.28 all / -0.37 unseen). The fine-tuned baseline loses more
single-task quality than ours (rain -1.08 vs released, ours -0.78), so that cost comes from multi-degradation
fine-tuning. Caveat: epochs not matched (6 vs 20); ours at epoch 8 is being evaluated, and the baseline continues to 20.

### A22. Matched comparison, full test sets: baseline epoch 6 vs ours epoch 8 and epoch 20 (2026-10-23 12:05)
Same protocol as A21 (every image, AdaIR test protocol, fp32, EMA). Ours epoch 8 = runs/ours_ft/iter_0040000.pt
(runs/eval_ours_ft/epoch8_main.json); epoch 8 is the closest saved epoch of ours to the baseline's 6. PSNR / SSIM;
differences are PSNR (dB) vs the baseline.

| Degradation | Released (measured) | Baseline, epoch 6 | Ours, epoch 8 | Ours ep8 − baseline | Ours, epoch 20 | Ours ep20 − baseline |
|---|---|---|---|---|---|---|
| Noise σ15 (BSD68) | 34.119 / 0.9353 | 33.619 / 0.9327 | 33.624 / 0.9344 | +0.005 | 33.746 / 0.9350 | +0.127 |
| Noise σ25 (BSD68) | 31.462 / 0.8921 | 31.035 / 0.8882 | 31.040 / 0.8912 | +0.005 | 31.152 / 0.8917 | +0.117 |
| Noise σ50 (BSD68) | 28.182 / 0.8019 | 27.695 / 0.7939 | 27.670 / 0.8008 | -0.025 | 27.946 / 0.8029 | +0.251 |
| Rain (Rain100L) | 38.641 / 0.9830 | 37.566 / 0.9812 | 37.862 / 0.9823 | +0.296 | 37.863 / 0.9826 | +0.297 |
| Haze (SOTS, all 500) | 31.062 / 0.9802 | 30.865 / 0.9793 | 31.224 / 0.9807 | +0.359 | 31.220 / 0.9809 | +0.355 |
| Haze + noise σ25 | 15.741 / 0.7173 | 25.209 / 0.8361 | 24.992 / 0.8432 | -0.217 | 24.933 / 0.8438 | -0.276 |
| Rain + noise σ25 | 24.510 / 0.7374 | 30.313 / 0.8657 | 30.659 / 0.8725 | +0.346 | 30.744 / 0.8735 | +0.431 |
| Haze + rain (ours) | 20.457 / 0.8096 | 28.225 / 0.9431 | 28.833 / 0.9528 | +0.608 | 29.006 / 0.9545 | +0.781 |
| Haze + rain (CDD-11) | 18.670 / 0.7703 | 27.077 / 0.9445 | 28.089 / 0.9576 | +1.012 | 29.549 / 0.9615 | +2.472 |
| Average, single tasks (5) | 32.693 | 32.156 | 32.284 | +0.128 | 32.385 | +0.229 |
| Average, mixtures (4) | 19.845 | 27.706 | 28.143 | +0.437 | 28.558 | +0.852 |

At (nearly) matched epochs ours wins 7 of 9 degradations, ties noise s15 / s25 (+0.005) and loses haze+noise
(-0.22 PSNR, but higher SSIM 0.8432 vs 0.8361) and noise s50 by 0.03. Epoch 8 -> 20 adds noise (+0.12..0.28) and
CDD-11 (+1.46); rain and SOTS were already at their final level by epoch 8.

### A23. Exactly matched epochs, full test sets: baseline epoch 8 vs ours epoch 8 (and ours epoch 20) (2026-10-24)
Baseline = Elgin runs/baseline_ft/epochs/step_0040000.pt (EMA), evaluated with the same eval_fyp.py --sets main (log on
Elgin: runs/eval_baseline/epoch8_main.log, 3012 s; summary kept locally in runs/eval_baseline/epoch8_main.json).
Training was paused 21:12-22:02 UTC for it (from step 40,012, resumed automatically).

| Degradation | Released AdaIR (measured) | Baseline, epoch 8 | Ours, epoch 8 | Δ vs baseline | Ours, epoch 20 | Δ vs baseline |
|---|---|---|---|---|---|---|
| Noise σ15 (BSD68) | 34.12 / 0.9353 | 33.49 / 0.9323 | 33.62 / 0.9344 | +0.14 | 33.75 / 0.9350 | +0.26 |
| Noise σ25 (BSD68) | 31.46 / 0.8921 | 31.01 / 0.8883 | 31.04 / 0.8912 | +0.03 | 31.15 / 0.8917 | +0.15 |
| Noise σ50 (BSD68) | 28.18 / 0.8019 | 27.77 / 0.7949 | 27.67 / 0.8008 | -0.10 | 27.95 / 0.8029 | +0.18 |
| Rain (Rain100L) | 38.64 / 0.9830 | 37.64 / 0.9815 | 37.86 / 0.9823 | +0.22 | 37.86 / 0.9826 | +0.23 |
| Haze (SOTS outdoor) | 31.06 / 0.9802 | 30.90 / 0.9795 | 31.22 / 0.9807 | +0.33 | 31.22 / 0.9809 | +0.32 |
| Haze + noise σ25 | 15.74 / 0.7173 | 25.14 / 0.8364 | 24.99 / 0.8432 | -0.15 | 24.93 / 0.8438 | -0.21 |
| Rain + noise σ25 | 24.51 / 0.7374 | 30.40 / 0.8671 | 30.66 / 0.8725 | +0.26 | 30.74 / 0.8735 | +0.34 |
| Haze + rain | 20.46 / 0.8096 | 28.18 / 0.9441 | 28.83 / 0.9528 | +0.65 | 29.01 / 0.9545 | +0.82 |
| Haze + rain (CDD-11) | 18.67 / 0.7703 | 27.78 / 0.9479 | 28.09 / 0.9576 | +0.31 | 29.55 / 0.9615 | +1.76 |
| Average, single (5) | 32.69 | 32.16 | 32.28 | +0.12 | 32.39 | +0.23 |
| Average, mixed (4) | 19.84 | 27.88 | 28.14 | +0.27 | 28.56 | +0.68 |

Other baseline epoch-8 sets: SOTS unseen 29.894 / 0.9778 (ours ep8 30.204), SOTS seen 36.497 / 0.9889 (36.912),
haze+noise unseen 24.720 / 0.8325 (24.535), haze+rain unseen 27.600 / 0.9419 (28.208).
At the same epoch (8 vs 8) ours wins 7 of 9 degradations (rain +0.22, SOTS +0.33, rain+noise +0.26, haze+rain +0.65,
CDD-11 +0.31, noise s15 +0.14, s25 +0.03) and loses noise s50 (-0.10) and haze+noise (-0.15 PSNR, but higher SSIM
0.843 vs 0.836). From epoch 6 to 8 the baseline lost a little on noise s15 (-0.13) and gained on CDD-11 (+0.71), as the
10-image validation suggested; the CDD-11 gap narrowed from +1.01 to +0.31.

### A24. Both runs finished, full test sets: baseline epoch 20 vs ours epoch 20 (matched), plus epoch 8 (2026-10-28)
Baseline = Elgin runs/baseline_ft/epochs/step_0099730.pt (EMA, final), same eval_fyp.py --sets main (log on Elgin:
runs/eval_baseline/epoch20_main.log, 2995 s; summary kept locally in runs/eval_baseline/epoch20_main.json). Table made
with `tools/compare_table.py` (each Δ now taken against the baseline at the same epoch: `--diff "Ours, epoch 20:Baseline,
epoch 20"`); also /home/minura/Himeth/results/meeting_10_25/2_comparison_table.{md,csv,png}.

| Degradation | Released AdaIR (measured) | Baseline, epoch 8 | Ours, epoch 8 | Δ vs baseline | Baseline, epoch 20 | Ours, epoch 20 | Δ vs baseline |
|---|---|---|---|---|---|---|---|
| Noise σ15 (BSD68) | 34.12 / 0.9353 | 33.49 / 0.9323 | 33.62 / 0.9344 | +0.14 | 33.65 / 0.9333 | 33.75 / 0.9350 | +0.10 |
| Noise σ25 (BSD68) | 31.46 / 0.8921 | 31.01 / 0.8883 | 31.04 / 0.8912 | +0.03 | 31.05 / 0.8890 | 31.15 / 0.8917 | +0.10 |
| Noise σ50 (BSD68) | 28.18 / 0.8019 | 27.77 / 0.7949 | 27.67 / 0.8008 | -0.10 | 27.84 / 0.7976 | 27.95 / 0.8029 | +0.10 |
| Rain (Rain100L) | 38.64 / 0.9830 | 37.64 / 0.9815 | 37.86 / 0.9823 | +0.22 | 37.83 / 0.9824 | 37.86 / 0.9826 | +0.04 |
| Haze (SOTS outdoor) | 31.06 / 0.9802 | 30.90 / 0.9795 | 31.22 / 0.9807 | +0.33 | 31.00 / 0.9800 | 31.22 / 0.9809 | +0.22 |
| Haze + noise σ25 | 15.74 / 0.7173 | 25.14 / 0.8364 | 24.99 / 0.8432 | -0.15 | 25.01 / 0.8382 | 24.93 / 0.8438 | -0.08 |
| Rain + noise σ25 | 24.51 / 0.7374 | 30.40 / 0.8671 | 30.66 / 0.8725 | +0.26 | 30.52 / 0.8689 | 30.74 / 0.8735 | +0.23 |
| Haze + rain | 20.46 / 0.8096 | 28.18 / 0.9441 | 28.83 / 0.9528 | +0.65 | 28.55 / 0.9475 | 29.01 / 0.9545 | +0.46 |
| Haze + rain (CDD-11) | 18.67 / 0.7703 | 27.78 / 0.9479 | 28.09 / 0.9576 | +0.31 | 28.88 / 0.9528 | 29.55 / 0.9615 | +0.67 |
| Average, single (5) | 32.69 | 32.16 | 32.28 | +0.12 | 32.27 | 32.39 | +0.11 |
| Average, mixed (4) | 19.84 | 27.88 | 28.14 | +0.27 | 28.24 | 28.56 | +0.32 |

Other sets at epoch 20 (baseline / ours): SOTS unseen 29.995 / 0.9783 vs 30.209 / 0.9793 (+0.21), SOTS seen 36.605 vs
36.861 (+0.26), haze+noise unseen 24.541 / 0.8339 vs 24.444 / 0.8397 (-0.10), haze+rain unseen 27.946 vs 28.367 (+0.42).
- **At the same final epoch (20 vs 20) ours wins 8 of 9 degradations in PSNR and all 9 in SSIM:**
  - noise σ15 / σ25 / σ50: +0.10 / +0.10 / +0.10
  - rain: +0.04
  - SOTS: +0.22
  - rain+noise: +0.23
  - haze+rain: +0.46
  - CDD-11: +0.67
- **The only PSNR loss is haze+noise (-0.08)**, and there ours has the higher SSIM (0.8438 vs 0.8382).
- **Averages:** single +0.11 dB, mixed +0.32 dB.
- **Epoch 8 to 20:**
  - The baseline caught up on rain (37.64 → 37.83), so our rain lead shrank from +0.22 to +0.04.
  - It gained most on CDD-11 (+1.09), but ours gained more (+1.46).
  - Ours' noise σ50 deficit at epoch 8 (-0.10) became a lead (+0.10).

### A25. CDD-11 run (6 classes): DCPT and the first epoch (2026-11-07)

DCPT (runs/cdd6_dcpt, 2,000 iterations, backbone = released AdaIR 5-task, frozen): held-out degradation accuracy
**0.85** (low 1.00, haze 0.80, rain 1.00, haze+rain 0.70, low+haze 0.80, low+rain 0.80; 10 images per class).

First fine-tune attempt, after epoch 1 (214 steps). PSNR, 10 held-out images per class, OneRestore protocol, TF32:

| Weights | low | haze | rain | haze+rain | low+haze | low+rain | mean |
|---|---|---|---|---|---|---|---|
| DCPT start | 12.39 | 16.43 | 23.69 | 16.03 | 15.26 | 15.98 | 16.63 |
| EMA 0.999, step 214 | 12.62 | 19.27 | 25.23 | 18.67 | 15.25 | 16.56 | 17.93 |
| Raw weights, step 214 | 24.47 | 27.06 | 30.29 | 22.62 | 15.81 | 19.96 | **23.37** |

- The EMA at decay 0.999 is still 81% the starting weights after 214 steps. Its full-test score after epoch 1 (mean
  17.74 dB) mostly measured the starting point, not the training.
- The run was restarted with the EMA warm-up (decay min(0.999, (1+t)/(10+t))). The per-epoch table comes from the
  restarted run (runs/cdd6_ft/test/table.md).

### A26. CDD-11: why the haze classes lag (scale check, 2026-11-08)

Epoch-6 EMA weights, CPU fp32, OneRestore protocol, 4 test images per class (indices 0 / 66 / 133 / 199).
PSNR (dB). "Tiled" = the whole image restored in 256-px tiles with 64 px overlap, blended.

| Class | Whole image (= test) | Tiled 256 | Δ | Centre 256, whole image in | Centre 256, only it in | Δ |
|---|---|---|---|---|---|---|
| haze | 27.55 | 29.70 | **+2.15** | 27.66 | 34.06 | +6.40 |
| haze+rain | 23.81 | 25.69 | **+1.88** | 24.33 | 26.07 | +1.74 |
| low+haze | 21.04 | 24.45 | **+3.41** | 21.65 | 25.39 | +3.74 |
| rain | 33.73 | 32.93 | **-0.80** | 33.91 | 33.12 | -0.79 |

- The centre region is not easier than the rest (whole-image score vs centre-region score are close), so the gain
  comes from the model seeing a smaller input, not from an easier region.
- Haze classes: much better on 256-px inputs (the model was trained on 128-px crops). Removing one global colour /
  brightness offset per image recovers +0.7 to +2.0 dB, so part of the full-image error is a wrong overall level.
- Rain: slightly better on the whole image.
- Only 4 images per class, and low / low+rain were not checked: a direction, not a number for the paper.

### A27. CDD-11: running the model on smaller pieces of the image (epoch 10, 2026-11-08)

Same weights (epoch-10 EMA of runs/cdd6_ft), only how the model is run changes. Chosen on 20 held-out TRAINING scenes
per class (never the test set), then the chosen setting run once on the test. PSNR, OneRestore protocol, TF32.

| Setting (held-out scenes) | low | haze | rain | haze+rain | low+haze | low+rain | mean |
|---|---|---|---|---|---|---|---|
| Whole image | 26.23 | 30.24 | 33.35 | 26.04 | 20.97 | 23.31 | 26.69 |
| **Tiles 256** | 26.23 | 33.29 | 32.98 | 28.23 | 22.85 | 23.44 | **27.84** |
| Tiles 384 | 26.25 | 33.58 | 33.29 | 27.90 | 22.29 | 23.43 | 27.79 |
| Tiles 512 | 26.25 | 32.88 | 33.31 | 27.58 | 21.83 | 23.43 | 27.55 |
| Local attention 192 | 26.26 | 30.26 | 32.77 | 27.34 | 21.07 | 23.40 | 26.85 |
| Local attention 256 | 26.26 | 31.35 | 33.16 | 27.69 | 21.37 | 23.38 | 27.20 |
| Local attention 384 | 26.25 | 31.96 | 33.39 | 27.91 | 21.61 | 23.36 | 27.42 |
| Local attention + frequency blocks 384 | 26.25 | 31.96 | 33.39 | 27.91 | 21.62 | 23.36 | 27.42 |

Full CDD-11 test (200 per class), epoch 10:

| | low | haze | rain | haze+rain | low+haze | low+rain | mean (PSNR / SSIM) |
|---|---|---|---|---|---|---|---|
| Whole image | 25.84 | 27.93 | 32.90 | 24.90 | 22.01 | 24.32 | 26.32 / 0.8744 |
| Tiles 256 | 25.83 | 29.61 | 32.12 | 27.05 | 23.62 | 24.38 | **27.10 / 0.8838** |
| EvoIR (published) | 27.06 | 32.24 | 34.03 | 29.76 | 25.92 | 26.02 | 29.17 / 0.898 |

- Tiles help every haze class (+1.6 to +2.2 dB on the test) and cost rain 0.8 dB; low-light classes are unchanged.
- Plain tiles beat local attention (TLC-style): the convolutions seeing the whole image is not what helps.
- Making the frequency blocks local changes nothing: the whole-image effect comes from the channel attention.
- The gain on the test (+0.79) is smaller than on the held-out scenes (+1.15). Still 0.9 dB below the 28 dB target,
  so training continues on 256-px crops (runs/cdd6_ft256).

### A28. CDD-11: training continued on 256-px crops, 10 epochs (runs/cdd6_ft256, finished 2026-11-08 14:37)

Continued from the 128-px stage (runs/cdd6_ft, 10.5 epochs) on 256-px crops for 10 more epochs (20.5 in all).
Tested after every epoch on the full CDD-11 test (200 images per class, OneRestore protocol, EMA weights, TF32),
restored in 256-px tiles (the setting chosen on held-out scenes in A27). PSNR per class:

| | low | haze | rain | haze+rain | low+haze | low+rain | mean (PSNR / SSIM) |
|---|---|---|---|---|---|---|---|
| Start (128-px stage, epoch 10) | 25.83 | 29.61 | 32.12 | 27.05 | 23.62 | 24.38 | 27.10 / 0.8838 |
| epoch 1 | 25.82 | 29.50 | 32.03 | 27.60 | 24.23 | 24.51 | 27.28 / 0.8871 |
| epoch 2 | 25.84 | 30.00 | 32.11 | 27.57 | 24.25 | 24.52 | 27.38 / 0.8873 |
| epoch 3 | 25.88 | 30.33 | 31.41 | 27.79 | 24.32 | 24.58 | 27.38 / 0.8878 |
| epoch 4 | 25.86 | 30.20 | 31.85 | 27.90 | 24.42 | 24.60 | 27.47 / 0.8884 |
| epoch 5 | 25.90 | 30.04 | 31.79 | 27.95 | 24.46 | 24.63 | 27.46 / 0.8885 |
| epoch 6 | 25.88 | 30.19 | 31.83 | 28.09 | 24.49 | 24.62 | 27.52 / 0.8889 |
| epoch 7 | 25.88 | 30.35 | 32.01 | 28.07 | 24.50 | 24.62 | 27.57 / 0.8891 |
| **epoch 8 (best)** | 25.90 | 30.46 | 32.13 | 28.15 | 24.50 | 24.63 | **27.63 / 0.8896** |
| epoch 9 | 25.92 | 30.46 | 31.86 | 28.14 | 24.51 | 24.66 | 27.59 / 0.8897 |
| epoch 10 | 25.92 | 30.41 | 31.87 | 28.17 | 24.52 | 24.67 | 27.59 / 0.8896 |
| EvoIR (published) | 27.06 | 32.24 | 34.03 | 29.76 | 25.92 | 26.02 | 29.17 / 0.898 |
| OneRestore (published) | 26.48 | 32.52 | 33.40 | 29.99 | 25.79 | 25.58 | 28.96 / 0.893 |

- Best epoch by mean PSNR (smallest gap to both published methods): **epoch 8, 27.63 / 0.8896**, i.e. -1.54 dB /
  -0.008 vs EvoIR and -1.33 dB / -0.003 vs OneRestore; 0.37 dB below the 28 dB target.
  Weights: runs/cdd6_ft256/epochs/epoch_08.pt (EMA).
- 256-px crops added +0.53 dB over the 128-px stage, mostly in the three haze classes (haze +0.85, haze+rain +1.10,
  low+haze +0.88); low (+0.07) and low+rain (+0.25) hardly moved; rain wobbles by up to 0.7 dB between epochs.
- The run levelled off after epoch 8 (epochs 8-10 within 0.04 dB), so more epochs at this crop size are unlikely to
  help much.
- Gap to EvoIR at epoch 8 is spread over all classes (-1.2 to -1.9 dB). SSIM is close to OneRestore's (-0.003).
- Path so far (6-class mean): 128-px stage, whole image 26.32 -> 256-px tiles 27.10 -> 256-px crops 27.63.

### A29. CDD-11: test-time tile size and flips for the 256-px model (cdd6_ft256 epoch 8, 2026-11-08)

The model trained on 256-px crops was tested in 256-px tiles (chosen for the 128-px model in A27). Re-chosen on 20
held-out training scenes per class (never the test set); x8 = the 8 flips / 90-degree rotations of every tile,
undone and averaged (geometric self-ensemble). PSNR, OneRestore protocol, TF32.

| Setting (held-out scenes) | low | haze | rain | haze+rain | low+haze | low+rain | mean (PSNR / SSIM) |
|---|---|---|---|---|---|---|---|
| Whole image | 26.41 | 32.68 | 33.87 | 28.89 | 22.73 | 23.81 | 28.07 / 0.8835 |
| Tiles 256 | 26.37 | 33.45 | 33.25 | 29.50 | 23.91 | 23.76 | 28.37 / 0.8885 |
| Tiles 384 | 26.39 | 34.94 | 33.67 | 29.75 | 23.78 | 23.86 | 28.73 / 0.8885 |
| Tiles 512 | 26.41 | 35.18 | 33.79 | 29.89 | 23.72 | 23.90 | 28.81 / 0.8880 |
| Tiles 640 | 26.40 | 34.27 | 33.79 | 29.48 | 23.30 | 23.86 | 28.52 / 0.8863 |
| Tiles 256 + x8 | 26.42 | 33.75 | 33.40 | 29.70 | 24.06 | 23.88 | 28.53 / 0.8908 |
| Tiles 384 + x8 | 26.45 | 35.18 | 33.88 | 29.93 | 23.93 | 23.98 | 28.89 / 0.8907 |
| **Tiles 512 + x8** | 26.47 | 35.48 | 34.08 | 30.03 | 23.88 | 24.03 | **28.99 / 0.8903** |

Full CDD-11 test (200 per class), cdd6_ft256 epoch 8:

| | low | haze | rain | haze+rain | low+haze | low+rain | mean (PSNR / SSIM) |
|---|---|---|---|---|---|---|---|
| Tiles 256 (per-epoch test, A28) | 25.90 | 30.46 | 32.13 | 28.15 | 24.50 | 24.63 | 27.63 / 0.8896 |
| **Tiles 512** | 26.04 | 32.31 | 33.30 | 28.89 | 24.36 | 24.69 | **28.27 / 0.8882** |
| EvoIR (published) | 27.06 | 32.24 | 34.03 | 29.76 | 25.92 | 26.02 | 29.17 / 0.898 |
| OneRestore (published) | 26.48 | 32.52 | 33.40 | 29.99 | 25.79 | 25.58 | 28.96 / 0.893 |

- **28.27 dB without flips: above the 28 dB target**; -0.91 vs EvoIR, -0.69 vs OneRestore. Haze (32.31) is now level
  with EvoIR (32.24), rain (33.30) close to OneRestore (33.40); the gap is in the three low-light classes and
  haze+rain.
- The model trained on bigger crops prefers bigger tiles: best tile 256 for the 128-px model, 512 for the 256-px
  model; the whole image is worst for both. 512 vs 256 on the test: +0.64 (held-out +0.44); haze +1.85, rain +1.17,
  haze+rain +0.74.
- Flips (x8) add +0.16 to +0.18 on the held-out scenes at every tile size (8x the compute). Not run on the full test
  for this model (saves 4 h): it is run once on the final model after the 384-px stage.

### A30. CDD-11: training continued on 384-px crops, 5 epochs, and the final test (runs/cdd6_ft384, 2026-11-09)

Same recipe as A28 on 384-px crops (batch 1 x 32, gradient checkpointing so it fits the 16 GB GPU), from cdd6_ft256
epoch 10; fresh cosine 3e-5 -> 1e-6. EMA weights tested after every epoch on the full CDD-11 test in 512-px tiles,
no flips. PSNR / SSIM, OneRestore protocol, TF32.

| | low | haze | rain | haze+rain | low+haze | low+rain | mean (PSNR / SSIM) |
|---|---|---|---|---|---|---|---|
| Start: cdd6_ft256 ep 8, tiles 512 (A29) | 26.04 | 32.31 | 33.30 | 28.89 | 24.36 | 24.69 | 28.27 / 0.8882 |
| Epoch 1 | 26.02 | 32.15 | 32.68 | 29.22 | 24.74 | 24.83 | 28.27 / 0.8895 |
| Epoch 2 | 26.09 | 33.09 | 33.06 | 29.31 | 24.72 | 24.80 | 28.51 / 0.8899 |
| Epoch 3 | 26.12 | 32.95 | 32.93 | 29.37 | 24.77 | 24.83 | 28.50 / 0.8900 |
| Epoch 4 | 26.14 | 33.05 | 33.02 | 29.42 | 24.80 | 24.86 | 28.55 / 0.8903 |
| **Epoch 5** | 26.14 | 33.07 | 33.12 | 29.43 | 24.81 | 24.85 | **28.57 / 0.8904** |

Tile size re-chosen for epoch 5 on 20 held-out training scenes per class (never the test set):

| Setting (held-out scenes) | low | haze | rain | haze+rain | low+haze | low+rain | mean (PSNR / SSIM) |
|---|---|---|---|---|---|---|---|
| Tiles 384 | 26.39 | 34.42 | 32.77 | 29.89 | 24.14 | 24.23 | 28.64 / 0.8891 |
| **Tiles 512** | 26.43 | 35.61 | 33.74 | 30.19 | 24.20 | 24.24 | **29.07 / 0.8898** |
| Tiles 640 | 26.43 | 35.09 | 33.83 | 29.99 | 23.90 | 24.22 | 28.91 / 0.8888 |
| Tiles 720 | 26.43 | 34.72 | 33.85 | 29.65 | 23.76 | 24.42 | 28.81 / 0.8884 |

Final model (cdd6_ft384 epoch 5), full CDD-11 test (200 per class), PSNR / SSIM:

| | low | haze | rain | haze+rain | low+haze | low+rain | mean |
|---|---|---|---|---|---|---|---|
| **Ours, tiles 512** | 26.14 / 0.8294 | 33.07 / 0.9897 | 33.12 / 0.9626 | 29.43 / 0.9540 | 24.81 / 0.8169 | 24.85 / 0.7899 | **28.57 / 0.8904** |
| **Ours, tiles 512 + x8 flips** | 26.17 / 0.8308 | 33.35 / 0.9903 | 33.35 / 0.9647 | 29.75 / 0.9573 | 24.90 / 0.8192 | 24.95 / 0.7940 | **28.75 / 0.8927** |
| EvoIR (published) | 27.06 / 0.830 | 32.24 / 0.991 | 34.03 / 0.970 | 29.76 / 0.965 | 25.92 / 0.824 | 26.02 / 0.806 | 29.17 / 0.898 |
| OneRestore (published) | 26.48 / 0.826 | 32.52 / 0.990 | 33.40 / 0.964 | 29.99 / 0.957 | 25.79 / 0.822 | 25.58 / 0.799 | 28.96 / 0.893 |

- **Like-for-like (no flips): 28.57 / 0.8904**, above the 28 dB target; -0.39 / -0.0026 vs OneRestore, -0.60 /
  -0.0072 vs EvoIR. The 384-px stage added +0.30 dB / +0.0022 over the 256-px model (both in 512-px tiles).
- **With x8 flips: 28.75 / 0.8927**; -0.21 dB vs OneRestore with SSIM level (-0.0003), -0.42 / -0.0053 vs EvoIR.
  Flips add +0.18 dB / +0.0023, as on the held-out scenes (A29). EvoIR and OneRestore report no flips.
- **Haze is the best of the three methods** (33.07 without flips, +0.55 vs OneRestore, +0.83 vs EvoIR). Rain is
  -0.28 vs OneRestore without flips (-0.05 with). SSIM with flips: low above OneRestore and level with EvoIR, haze /
  rain / haze+rain level with OneRestore (without flips haze+rain is -0.003).
- **The remaining gap is the low-light mixes**: low+haze -0.98 and low+rain -0.73 vs OneRestore (no flips), low -0.34,
  haze+rain -0.56. These are where a next step would go.
- Path to the final model (no flips): 26.32 (stage 1, whole image) -> 27.10 (256 tiles) -> 27.63 (256-px crops) ->
  28.27 (512 tiles) -> 28.57 (384-px crops).

### A31. CDD-11, all 11 classes, BandIR from scratch: stage 1 (runs/cdd11_s128, 128-px crops, finished 2026-12-09 13:43)

DCPT from random weights (5,000 iterations): held-out 11-class top-1 0.882. Then stage 1 (AdaIR's from-scratch
schedule, 128-px crops). Full CDD-11 test (11 x 200 images, OneRestore protocol, 512-px tiles, EMA, TF32), PSNR / SSIM:

| model | low | haze | rain | haze+rain | low+haze | low+rain | snow | low+snow | haze+snow | low+haze+rain | low+haze+snow | **mean (11)** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ours, epoch 10 | 24.98 / 0.7841 | 24.60 / 0.9663 | 28.19 / 0.8763 | 23.19 / 0.8534 | 21.85 / 0.7661 | 22.96 / 0.7142 | 29.26 / 0.9403 | 22.61 / 0.7198 | 23.53 / 0.9155 | 21.06 / 0.7010 | 20.83 / 0.7046 | **23.91 / 0.8129** |
| ours, epoch 20 | 25.44 / 0.8071 | 26.50 / 0.9764 | 30.09 / 0.9404 | 24.85 / 0.9253 | 23.17 / 0.7934 | 24.13 / 0.7669 | 31.43 / 0.9572 | 23.67 / 0.7562 | 25.29 / 0.9367 | 22.51 / 0.7529 | 22.34 / 0.7443 | **25.40 / 0.8506** |
| ours, epoch 30 | 25.66 / 0.8161 | 27.97 / 0.9798 | 31.27 / 0.9513 | 25.74 / 0.9366 | 23.74 / 0.8038 | 24.50 / 0.7801 | 32.41 / 0.9635 | 24.11 / 0.7711 | 26.40 / 0.9467 | 22.98 / 0.7663 | 23.09 / 0.7617 | **26.17 / 0.8615** |
| ours, epoch 40 | 25.83 / 0.8212 | 28.86 / 0.9827 | 32.02 / 0.9560 | 26.56 / 0.9446 | 24.25 / 0.8111 | 24.78 / 0.7881 | 33.18 / 0.9676 | 24.39 / 0.7799 | 27.35 / 0.9538 | 23.46 / 0.7751 | 23.62 / 0.7722 | **26.76 / 0.8684** |
| ours, epoch 50 | 25.94 / 0.8248 | 29.73 / 0.9854 | 32.45 / 0.9602 | 27.16 / 0.9502 | 24.54 / 0.8153 | 24.97 / 0.7936 | 33.65 / 0.9712 | 24.60 / 0.7859 | 28.15 / 0.9587 | 23.83 / 0.7812 | 23.97 / 0.7791 | **27.18 / 0.8732** |
| ours, epoch 60 | 26.06 / 0.8261 | 30.35 / 0.9859 | 32.88 / 0.9619 | 27.77 / 0.9524 | 24.78 / 0.8166 | 25.07 / 0.7949 | 34.01 / 0.9716 | 24.75 / 0.7884 | 28.59 / 0.9601 | 24.15 / 0.7837 | 24.23 / 0.7831 | **27.51 / 0.8750** |
| ours, epoch 70 | 26.23 / 0.8277 | 31.06 / 0.9876 | 33.24 / 0.9641 | 28.47 / 0.9561 | 25.06 / 0.8197 | 25.28 / 0.7983 | 34.42 / 0.9740 | 24.99 / 0.7915 | 29.05 / 0.9631 | 24.46 / 0.7874 | 24.45 / 0.7865 | **27.88 / 0.8778** |
| ours, epoch 80 | 26.35 / 0.8286 | 31.50 / 0.9885 | 33.44 / 0.9647 | 28.74 / 0.9571 | 25.23 / 0.8201 | 25.44 / 0.7995 | 34.74 / 0.9750 | 25.10 / 0.7922 | 29.34 / 0.9640 | 24.65 / 0.7886 | 24.61 / 0.7870 | **28.10 / 0.8787** |
| ours, epoch 90 | 26.50 / 0.8291 | 31.52 / 0.9884 | 33.50 / 0.9652 | 29.07 / 0.9583 | 25.34 / 0.8200 | 25.53 / 0.8002 | 34.82 / 0.9752 | 25.19 / 0.7928 | 29.51 / 0.9647 | 24.77 / 0.7888 | 24.70 / 0.7868 | **28.22 / 0.8790** |
| ours, epoch 100 | 26.59 / 0.8299 | 31.74 / 0.9886 | 33.60 / 0.9657 | 29.34 / 0.9587 | 25.48 / 0.8209 | 25.60 / 0.8011 | 34.78 / 0.9751 | 25.25 / 0.7931 | 29.67 / 0.9650 | 24.89 / 0.7898 | 24.81 / 0.7883 | **28.34 / 0.8797** |
| ours, epoch 110 | 26.63 / 0.8307 | 31.79 / 0.9888 | 33.56 / 0.9657 | 29.26 / 0.9588 | 25.54 / 0.8216 | 25.64 / 0.8019 | 34.73 / 0.9749 | 25.30 / 0.7942 | 29.55 / 0.9651 | 24.91 / 0.7904 | 24.83 / 0.7888 | **28.34 / 0.8801** |
| ours, epoch 120 | 26.64 / 0.8309 | 31.66 / 0.9888 | 33.57 / 0.9658 | 29.22 / 0.9590 | 25.55 / 0.8222 | 25.65 / 0.8021 | 34.73 / 0.9749 | 25.30 / 0.7945 | 29.55 / 0.9651 | 24.91 / 0.7910 | 24.83 / 0.7897 | **28.33 / 0.8804** |
| BioIR (its repo's CDD.xlsx, likely the small model) | 27.14 / 0.8338 | 34.77 / 0.9922 | 34.48 / 0.9696 | 31.64 / 0.9676 | 26.11 / 0.8297 | 26.17 / 0.8088 | 36.26 / 0.9792 | 26.01 / 0.8035 | 31.60 / 0.9721 | 25.22 / 0.7992 | 25.34 / 0.8015 | **29.52 / 0.8870** |

Published 11-type means (literature list, re-check before quoting): AdaIR retrained by M2IR 28.40, OneRestore 28.47,
EvoIR 28.88, MoCE-IR-S 29.05, BioIR-B 30.54. Epoch 70 vs the repo's BioIR: low -0.91, haze -3.71, rain -1.24,
haze+rain -3.17, low+haze -1.05, low+rain -0.89, snow -1.84, low+snow -1.02, haze+snow -2.55, low+haze+rain -0.76,
low+haze+snow -0.89. The 256 / 384-px stages were lengthened to 80 + 30 epochs after this (log.md 2026-12-08).
Stage 1 levels off from epoch 100: 28.34 (ep 100), 28.34 (ep 110), **28.33 / 0.8804 (ep 120)**; best by PSNR epochs
100 / 110 (28.34), by SSIM epoch 120. Epoch 120 vs published means: -0.07 vs AdaIR (M2IR), -0.14 vs OneRestore,
-0.55 vs EvoIR, -0.72 vs MoCE-IR-S, -2.21 vs BioIR-B; vs the repo's BioIR per class: low -0.50, haze -3.11,
rain -0.91, haze+rain -2.42, low+haze -0.56, low+rain -0.52, snow -1.53, low+snow -0.71, haze+snow -2.05,
low+haze+rain -0.31, low+haze+snow -0.51 (mean -1.19). Haze classes stay the gap, as in the 6-class run before
its larger-crop stages.
Weights for epochs 10-90 were deleted on 2026-12-12 and 100-110 on 2026-12-13 to free disk (log.md); the numbers above and the test JSONs stay.

### A32. CDD-11, all 11 classes, BandIR from scratch: stage 2 (runs/cdd11_s256, 256-px crops, 2026-12-09 13:43 to 2026-12-14 05:23, finished)

Epochs 121-200 on 256-px crops from stage 1's last weights (lr 1e-4 cosine to 1e-6, batch 1 x 32 accumulation,
mix search every 5 epochs). Same test as A31 (11 x 200 images, OneRestore protocol, 512-px tiles, EMA, TF32),
PSNR / SSIM:

| model | low | haze | rain | haze+rain | low+haze | low+rain | snow | low+snow | haze+snow | low+haze+rain | low+haze+snow | **mean (11)** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ours, epoch 120 (end of stage 1) | 26.64 / 0.8309 | 31.66 / 0.9888 | 33.57 / 0.9658 | 29.22 / 0.9590 | 25.55 / 0.8222 | 25.65 / 0.8021 | 34.73 / 0.9749 | 25.30 / 0.7945 | 29.55 / 0.9651 | 24.91 / 0.7910 | 24.83 / 0.7897 | **28.33 / 0.8804** |
| ours, epoch 125 | 26.65 / 0.8304 | 32.90 / 0.9905 | 33.61 / 0.9659 | 29.87 / 0.9611 | 25.83 / 0.8265 | 25.69 / 0.8029 | 35.01 / 0.9754 | 25.45 / 0.7970 | 30.39 / 0.9671 | 25.13 / 0.7958 | 25.08 / 0.7953 | **28.69 / 0.8825** |
| ours, epoch 130 | 26.73 / 0.8309 | 33.06 / 0.9903 | 33.70 / 0.9663 | 30.02 / 0.9612 | 25.93 / 0.8270 | 25.76 / 0.8038 | 35.10 / 0.9761 | 25.48 / 0.7969 | 30.34 / 0.9673 | 25.23 / 0.7967 | 25.14 / 0.7956 | **28.77 / 0.8829** |
| ours, epoch 135 | 26.80 / 0.8312 | 33.10 / 0.9904 | 33.62 / 0.9664 | 30.11 / 0.9617 | 25.98 / 0.8271 | 25.85 / 0.8043 | 35.05 / 0.9757 | 25.60 / 0.7978 | 30.66 / 0.9680 | 25.28 / 0.7965 | 25.19 / 0.7953 | **28.84 / 0.8831** |
| ours, epoch 140 | 26.82 / 0.8323 | 33.47 / 0.9910 | 33.68 / 0.9669 | 30.28 / 0.9624 | 26.04 / 0.8280 | 25.90 / 0.8055 | 35.08 / 0.9759 | 25.64 / 0.7995 | 30.74 / 0.9684 | 25.32 / 0.7973 | 25.23 / 0.7964 | **28.93 / 0.8840** |
| ours, epoch 145 | 26.82 / 0.8317 | 33.40 / 0.9902 | 33.02 / 0.9654 | 30.22 / 0.9619 | 26.12 / 0.8286 | 25.88 / 0.8060 | 34.15 / 0.9749 | 25.66 / 0.7999 | 30.62 / 0.9679 | 25.39 / 0.7990 | 25.33 / 0.7978 | **28.78 / 0.8839** |
| ours, epoch 150 | 26.92 / 0.8325 | 33.71 / 0.9911 | 33.66 / 0.9667 | 30.47 / 0.9632 | 26.19 / 0.8283 | 25.97 / 0.8061 | 35.18 / 0.9766 | 25.73 / 0.8000 | 30.89 / 0.9690 | 25.44 / 0.7983 | 25.39 / 0.7981 | **29.05 / 0.8845** |
| ours, epoch 155 | 26.97 / 0.8327 | 33.99 / 0.9916 | 33.83 / 0.9676 | 30.61 / 0.9641 | 26.24 / 0.8280 | 26.01 / 0.8062 | 35.42 / 0.9770 | 25.81 / 0.8008 | 31.00 / 0.9694 | 25.46 / 0.7988 | 25.44 / 0.7989 | **29.16 / 0.8850** |
| ours, epoch 160 | 27.00 / 0.8332 | 34.09 / 0.9919 | 33.82 / 0.9675 | 30.72 / 0.9642 | 26.30 / 0.8289 | 26.09 / 0.8073 | 35.36 / 0.9769 | 25.87 / 0.8016 | 31.14 / 0.9700 | 25.52 / 0.7991 | 25.49 / 0.7988 | **29.22 / 0.8854** |
| ours, epoch 165 | 27.05 / 0.8335 | 34.04 / 0.9918 | 33.88 / 0.9678 | 30.77 / 0.9643 | 26.36 / 0.8290 | 26.13 / 0.8079 | 35.29 / 0.9767 | 25.91 / 0.8021 | 31.09 / 0.9698 | 25.57 / 0.7999 | 25.52 / 0.7993 | **29.24 / 0.8856** |
| ours, epoch 170 | 27.06 / 0.8337 | 34.02 / 0.9917 | 33.83 / 0.9678 | 30.74 / 0.9642 | 26.39 / 0.8299 | 26.13 / 0.8079 | 35.32 / 0.9768 | 25.93 / 0.8025 | 31.10 / 0.9699 | 25.60 / 0.8001 | 25.59 / 0.8002 | **29.25 / 0.8859** |
| ours, epoch 175 | 27.11 / 0.8337 | 34.28 / 0.9922 | 33.78 / 0.9673 | 30.77 / 0.9643 | 26.42 / 0.8292 | 26.20 / 0.8083 | 35.25 / 0.9769 | 25.98 / 0.8023 | 31.17 / 0.9701 | 25.64 / 0.7998 | 25.63 / 0.8004 | **29.29 / 0.8859** |
| ours, epoch 180 | 27.13 / 0.8336 | 34.35 / 0.9922 | 33.89 / 0.9677 | 30.87 / 0.9647 | 26.45 / 0.8289 | 26.19 / 0.8075 | 35.34 / 0.9768 | 25.98 / 0.8010 | 31.27 / 0.9703 | 25.66 / 0.7994 | 25.63 / 0.7992 | **29.34 / 0.8856** |
| ours, epoch 185 | 27.14 / 0.8338 | 34.39 / 0.9922 | 33.91 / 0.9677 | 30.92 / 0.9647 | 26.47 / 0.8292 | 26.19 / 0.8073 | 35.49 / 0.9770 | 25.99 / 0.8010 | 31.25 / 0.9701 | 25.69 / 0.7994 | 25.69 / 0.7999 | **29.37 / 0.8857** |
| ours, epoch 190 | 27.16 / 0.8339 | 34.39 / 0.9921 | 33.90 / 0.9677 | 30.90 / 0.9647 | 26.47 / 0.8286 | 26.18 / 0.8064 | 35.52 / 0.9770 | 25.99 / 0.8002 | 31.33 / 0.9704 | 25.71 / 0.7994 | 25.68 / 0.7992 | **29.38 / 0.8854** |
| ours, epoch 195 | 27.16 / 0.8339 | 34.31 / 0.9916 | 33.85 / 0.9674 | 30.84 / 0.9643 | 26.48 / 0.8288 | 26.19 / 0.8068 | 35.44 / 0.9765 | 26.01 / 0.8010 | 31.21 / 0.9698 | 25.72 / 0.7997 | 25.69 / 0.7997 | **29.35 / 0.8854** |
| ours, epoch 200 | 27.16 / 0.8340 | 34.37 / 0.9918 | 33.89 / 0.9675 | 30.87 / 0.9644 | 26.48 / 0.8287 | 26.19 / 0.8068 | 35.46 / 0.9766 | 26.01 / 0.8008 | 31.28 / 0.9700 | 25.71 / 0.7996 | 25.68 / 0.7995 | **29.37 / 0.8854** |
| BioIR (its repo's CDD.xlsx, likely the small model) | 27.14 / 0.8338 | 34.77 / 0.9922 | 34.48 / 0.9696 | 31.64 / 0.9676 | 26.11 / 0.8297 | 26.17 / 0.8088 | 36.26 / 0.9792 | 26.01 / 0.8035 | 31.60 / 0.9721 | 25.22 / 0.7992 | 25.34 / 0.8015 | **29.52 / 0.8870** |

Mix weight a (L1 share) kept by the searches: 0.8135 (ep 125), 0.9007 (ep 130), 0.7103 (ep 135), 0.6226 (ep 140),
0.8100 (ep 145), 0.8132 (ep 150), 0.8132 (ep 155), 0.8132 (ep 160), 0.9303 (ep 165), 1.0000 (ep 170), 1.0000 (ep 180), 1.0000 (ep 185), 0.9145 (ep 190), 0.9326 (ep 195).
At epoch 140: 28.93 / 0.8840 (+0.60 over the end of stage 1). Vs published 11-type means: +0.53 vs AdaIR
(M2IR), +0.46 vs OneRestore, +0.05 vs EvoIR, -0.12 vs MoCE-IR-S, -1.61 vs BioIR-B. Vs the repo's BioIR per class:
low -0.32, haze -1.30, rain -0.80, haze+rain -1.36, low+haze -0.07, low+rain -0.27, snow -1.18, low+snow -0.37,
haze+snow -0.86, low+haze+rain +0.10, low+haze+snow -0.11 (mean -0.59). The haze gap shrank from -3.11 to -1.30
and haze+rain from -2.42 to -1.36 in 20 epochs of 256-px crops.
Epoch 145 dipped to 28.78 (rain -0.66, snow -0.93 vs epoch 140; other classes level), then it recovered.
Best so far: **epoch 155, 29.16 / 0.8850** (+0.83 over the end of stage 1). Vs published 11-type means: +0.76 vs
AdaIR (M2IR), +0.69 vs OneRestore, +0.28 vs EvoIR, +0.11 vs MoCE-IR-S, -1.38 vs BioIR-B. Vs the repo's BioIR per
class: low -0.17, haze -0.78, rain -0.65, haze+rain -1.03, low+haze +0.13, low+rain -0.16, snow -0.84,
low+snow -0.20, haze+snow -0.60, low+haze+rain +0.24, low+haze+snow +0.10 (mean -0.36). On the six classes with
published per-class numbers, epoch 155 averages 29.61 (OneRestore 28.96, EvoIR 29.17, MoCE-IR-S 29.44); vs EvoIR:
low -0.09, haze +1.75, rain -0.20, haze+rain +0.85, low+haze +0.32, low+rain -0.01.
Epochs 160-175: 29.22, 29.24, 29.25, **29.29 / 0.8859 (ep 175, best so far)**; gains slow to ~0.02-0.06 per 5
epochs as the lr falls (2.4e-5 at ep 175). Epoch 175 vs published 11-type means: +0.89 vs AdaIR (M2IR), +0.82 vs
OneRestore, +0.41 vs EvoIR, +0.24 vs MoCE-IR-S, -1.25 vs BioIR-B. Vs the repo's BioIR per class: low -0.03,
haze -0.49, rain -0.70, haze+rain -0.87, low+haze +0.31, low+rain +0.03, snow -1.01, low+snow -0.03,
haze+snow -0.43, low+haze+rain +0.42, low+haze+snow +0.29 (mean -0.23).
Weights for epochs 125-150 were deleted on 2026-12-12 and 155-180 on 2026-12-13 to free disk (log.md); the numbers above and the test JSONs stay.
Model size (2026-12-12): BioIR-B (repo `options/CDD-Base.yml`: dim 48, blocks 3/3/6, 4 refinement blocks, FFN x3)
**7.28 M** parameters; the small BioIR (`options/CDD.yml`: dim 32, blocks 1/1/2) **1.32 M**. Counted layer by layer from
the official `Single_Composite/basicsr/models/archs/BioIR_arch.py`, not run; the paper's own table was not reachable.
Ours (BandIR) 31.13 M; AdaIR 28.78 M (ARCHITECTURE.md).
The all-in-one BioIR (repo `All_in_One/net/model.py`, built with its defaults in `train_eval.py`: dim 48, blocks 6/6/14)
is **15.85 M** by the same count, matching the ~16 M in our paper's deployment study and 15.86 M in the LoViF 2026 report.
So the 16 M BioIR on the phones and the 7.28 M BioIR-B on CDD-11 are different configurations of the same design.
Epochs 180-185 (training paused 3 h by another GPU user at step 23584, epoch 180, and resumed from last.pt; see
log.md): 29.34 / 0.8856 (ep 180), **29.37 / 0.8857 (ep 185, best so far)**. Epoch 185 vs published 11-type means:
+0.97 vs AdaIR (M2IR), +0.90 vs OneRestore, +0.49 vs EvoIR, +0.32 vs MoCE-IR-S, -1.17 vs BioIR-B. Vs the repo's BioIR
per class: low 0.00, haze -0.38, rain -0.57, haze+rain -0.72, low+haze +0.36, low+rain +0.02, snow -0.77,
low+snow -0.02, haze+snow -0.35, low+haze+rain +0.47, low+haze+snow +0.35 (mean -0.15).
Epoch 190 (test 2026-12-13 15:52): **29.38 / 0.8854, best so far by PSNR** (+0.01 over epoch 185; SSIM -0.0003).
Vs published 11-type means: +0.98 vs AdaIR (M2IR), +0.91 vs OneRestore, +0.50 vs EvoIR, +0.33 vs MoCE-IR-S, -1.16 vs
BioIR-B. Vs the repo's BioIR per class: low +0.02, haze -0.38, rain -0.58, haze+rain -0.74, low+haze +0.36,
low+rain +0.01, snow -0.74, low+snow -0.02, haze+snow -0.27, low+haze+rain +0.49, low+haze+snow +0.34 (mean -0.14).
A full evaluation of this checkpoint (held-out tile choice, then the full test plain and x8) ran on Elgin: A33.
Epochs 195-200: 29.35 / 0.8854 (ep 195), 29.37 / 0.8854 (ep 200); flat at lr ~1e-6. **Stage 2 best: epoch 190, 29.38 /
0.8854** (+1.05 over the end of stage 1). Weights of epochs 185 and 195 deleted 2026-12-14 (below epoch 190); kept
epoch_190.pt, epoch_200.pt and last.pt.

### A33. CDD-11 epoch 190: full evaluation on Elgin (2026-12-13; partly invalid, Elgin GPU1 is faulty)
Checkpoint `runs/cdd11_s256/epochs/epoch_190.pt` (EMA), the chain's final protocol: tile size chosen on 20 held-out
training scenes per class, then the full CDD-11 test (11 x 200, OneRestore protocol), plain and x8. True fp32 (Turing).
JSONs copied to `runs/cdd11_eval_ep190/` on qbits. Held-out tile check: 384 29.019, 512 29.548, 640 29.463 (all three on
GPU1), 720 29.608 (GPU2) -> 720 chosen.

| run | low | haze | rain | haze+rain | low+haze | low+rain | snow | low+snow | haze+snow | low+haze+rain | low+haze+snow | mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ours ep 190, plain, 512-px tiles (qbits per-epoch test, TF32) | 27.16 / 0.8339 | 34.39 / 0.9921 | 33.90 / 0.9677 | 30.90 / 0.9647 | 26.47 / 0.8286 | 26.18 / 0.8064 | 35.52 / 0.9770 | 25.99 / 0.8002 | 31.33 / 0.9704 | 25.71 / 0.7994 | 25.68 / 0.7992 | **29.38 / 0.8854** |
| ours ep 190, plain, 720-px tiles (Elgin GPU2, fp32) | 27.26 / 0.8335 | 33.39 / 0.9903 | 34.09 / 0.9681 | 30.71 / 0.9637 | 26.34 / 0.8273 | 26.18 / 0.8058 | 35.45 / 0.9769 | 26.04 / 0.7990 | 30.69 / 0.9684 | 25.60 / 0.7978 | 25.60 / 0.7970 | 29.21 / 0.8844 |
| ours ep 190, x8, 720-px tiles (Elgin GPU2; GPU1's 6 classes invalid) | - | - | - | - | - | - | 35.72 / 0.9781 | 26.13 / 0.8019 | 30.96 / 0.9701 | 25.68 / 0.8006 | 25.65 / 0.7994 | - |
| BioIR (its repo's CDD.xlsx, likely the small model) | 27.14 / 0.8338 | 34.77 / 0.9922 | 34.48 / 0.9696 | 31.64 / 0.9676 | 26.11 / 0.8297 | 26.17 / 0.8088 | 36.26 / 0.9792 | 26.01 / 0.8035 | 31.60 / 0.9721 | 25.22 / 0.7992 | 25.34 / 0.8015 | 29.52 / 0.8870 |

**GPU1 results are not usable.** GPU1's x8 part (low, haze, rain, haze+rain, low+haze, low+rain) has 4 NaN images
(low 1, low+haze 2, low+rain 1) and 9-37 images per class that come out 4-13 dB *below* the plain run, while the
median image gains +0.04 to +0.27 dB, as on GPU2. GPU2's x8 part is clean (0-5 images per class below -0.5 dB,
150-190 of 200 above plain). Sporadic corruption on one card, matching the garbage gradients / 1.3e30 loss seen on
GPU1 in the 2026-10-21 DDP test (log.md). So the held-out values for 384 / 512 / 640 (GPU1) are suspect too, and with
them the choice of 720: on the full test, 720 (GPU2) is 0.17 under 512 (qbits), mostly haze (-1.00) and haze+snow
(-0.64); low, rain and low+snow are slightly better at 720.
x8 vs plain at 720, GPU2's 5 classes: snow +0.27, low+snow +0.09, haze+snow +0.27, low+haze+rain +0.08,
low+haze+snow +0.05 (mean +0.15). If the gain is similar at 512, x8 would be ~29.5, level with the repo's BioIR
(an estimate, not measured).
Re-check (2026-12-14, `runs/cdd11_eval_ep190/recheck_x8.py`): GPU1's 10 worst images (the 4 NaN + the 6 biggest
drops) re-run with x8 / 720 three times on GPU1 and on GPU2: all 60 runs give the same, normal value per image (e.g.
haze 00018: 41.04, was 25.85 on GPU1; plain 39.04), no NaN. So the model is fine and GPU1 corrupted results only
now and then during the 7-hour run (a transient hardware fault; ECC is off on Elgin's cards). Nothing from GPU1 is
used. Note for the final step: on this test 512-px tiles beat 720 by 0.17 dB, while the (partly GPU1) held-out check
of 20 scenes per class chose 720.

### A34. CDD-11, all 11 classes, BandIR from scratch: stage 3 (runs/cdd11_s384, 384-px crops, from 2026-12-14 05:23)
Epochs 201-230 on 384-px crops from stage 2's last weights (lr 5e-5 cosine to 1e-6, batch 1 x 32 accumulation,
gradient checkpointing, mix search every 5 epochs). Same test as A31 / A32 (11 x 200 images, OneRestore protocol,
512-px tiles, EMA, TF32), PSNR / SSIM:

| model | low | haze | rain | haze+rain | low+haze | low+rain | snow | low+snow | haze+snow | low+haze+rain | low+haze+snow | **mean (11)** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ours, epoch 190 (stage 2 best) | 27.16 / 0.8339 | 34.39 / 0.9921 | 33.90 / 0.9677 | 30.90 / 0.9647 | 26.47 / 0.8286 | 26.18 / 0.8064 | 35.52 / 0.9770 | 25.99 / 0.8002 | 31.33 / 0.9704 | 25.71 / 0.7994 | 25.68 / 0.7992 | **29.38 / 0.8854** |
| ours, epoch 205 | 27.14 / 0.8338 | 34.46 / 0.9918 | 33.85 / 0.9679 | 30.87 / 0.9641 | 26.56 / 0.8316 | 26.25 / 0.8095 | 35.06 / 0.9757 | 26.09 / 0.8034 | 31.37 / 0.9699 | 25.80 / 0.8023 | 25.76 / 0.8027 | **29.38 / 0.8866** |
| ours, epoch 210 | 27.16 / 0.8348 | 34.88 / 0.9926 | 33.85 / 0.9679 | 31.10 / 0.9653 | 26.57 / 0.8321 | 26.25 / 0.8110 | 35.36 / 0.9764 | 26.10 / 0.8044 | 31.75 / 0.9713 | 25.78 / 0.8032 | 25.76 / 0.8033 | **29.50 / 0.8875** |
| ours, epoch 215 | 27.18 / 0.8349 | 34.89 / 0.9930 | 33.96 / 0.9684 | 31.09 / 0.9654 | 26.61 / 0.8335 | 26.24 / 0.8103 | 35.63 / 0.9775 | 26.09 / 0.8040 | 31.78 / 0.9717 | 25.79 / 0.8039 | 25.76 / 0.8033 | **29.55 / 0.8878** |
| ours, epoch 220 | 27.20 / 0.8353 | 34.87 / 0.9924 | 33.94 / 0.9682 | 31.14 / 0.9655 | 26.63 / 0.8337 | 26.26 / 0.8109 | 35.63 / 0.9771 | 26.13 / 0.8053 | 31.65 / 0.9713 | 25.82 / 0.8039 | 25.77 / 0.8035 | **29.55 / 0.8879** |
| BioIR (its repo's CDD.xlsx, likely the small model) | 27.14 / 0.8338 | 34.77 / 0.9922 | 34.48 / 0.9696 | 31.64 / 0.9676 | 26.11 / 0.8297 | 26.17 / 0.8088 | 36.26 / 0.9792 | 26.01 / 0.8035 | 31.60 / 0.9721 | 25.22 / 0.7992 | 25.34 / 0.8015 | **29.52 / 0.8870** |

Mix weight a (L1 share) kept by the searches: starts at 0.9326 (end of stage 2); 0.5000 (ep 205), 0.4720 (ep 210), 0.4163 (ep 215), 0.3383 (ep 220).
Epoch 205 (test 2026-12-14 21:49): 29.383 / 0.8866, level with epoch 190 (29.384) by PSNR, SSIM +0.0012.
Epoch 210 (test 2026-12-15 14:36): **29.50 / 0.8875, best so far** (+0.12 over epoch 190; haze +0.49, haze+snow +0.42,
haze+rain +0.20, low+snow +0.11, low+haze +0.10, snow -0.16, rain -0.05). Vs published 11-type means: +1.10 vs AdaIR
(M2IR), +1.03 vs OneRestore, +0.62 vs EvoIR, +0.45 vs MoCE-IR-S, -1.04 vs BioIR-B. Vs the repo's BioIR: -0.02 by
PSNR, +0.0005 by SSIM; per class low +0.02, haze +0.11, rain -0.63, haze+rain -0.54, low+haze +0.46, low+rain +0.08,
snow -0.90, low+snow +0.09, haze+snow +0.15, low+haze+rain +0.56, low+haze+snow +0.42 (ahead on 8 of 11 classes;
behind on rain, haze+rain and snow).
Epoch 215 (test 2026-12-16 07:27): **29.55 / 0.8878, best so far** (+0.04 over epoch 210; snow +0.27, rain +0.11,
low+haze +0.04). Vs published 11-type means: +1.15 vs AdaIR (M2IR), +1.08 vs OneRestore, +0.67 vs EvoIR, +0.50 vs
MoCE-IR-S, -0.99 vs BioIR-B. **Vs the repo's BioIR: +0.03 by PSNR, +0.0008 by SSIM** (first epoch ahead of it); per class
low +0.04, haze +0.12, rain -0.52, haze+rain -0.55, low+haze +0.50, low+rain +0.07, snow -0.63, low+snow +0.08,
haze+snow +0.18, low+haze+rain +0.57, low+haze+snow +0.42 (ahead on 8 of 11).
qbits rebooted 2026-12-16 09:13; stage 3 resumed from last.pt (step 6050) at 20:48 (log.md).
Epoch 220 (test 2026-12-17 11:54): 29.547 / 0.8879, best by a hair (+0.001 over epoch 215; flat). Vs the repo's BioIR:
+0.03 by PSNR, +0.0009 by SSIM; per class low +0.06, haze +0.10, rain -0.54, haze+rain -0.50, low+haze +0.52,
low+rain +0.09, snow -0.63, low+snow +0.12, haze+snow +0.05, low+haze+rain +0.60, low+haze+snow +0.43 (ahead on 8 of 11).
Final evaluation (from 2026-12-15, `scripts/cdd11_final_eval.sh`, starts when stage 3 ends): the best tested epoch on
the full test at 384 / 512 / 640 / 720-px tiles, plain and x8, into `runs/cdd11_final/`.
From 2026-12-17, tile384_x8 runs on Elgin GPU2 (fp32, checked against qbits' plain run before merging), the rest on qbits (TF32).
