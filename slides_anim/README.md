# BandIR slide animations (three.js)

Short 3D clips of the BandIR teacher for the mid-evaluation slides, in the style of the student video
(dark navy background, blue grid floor, see-through blocks, glowing dots for the data flow, arcs for skip
connections, coloured rings for the special blocks, small monospace labels, an "Input: ..." pill at the top left).

Finished clips are in `out/` (1920×1080, 30 fps, H.264; GIFs at 720 px, 12 fps, 7–14 MB, for places that can't play video):

| File | Length | What it shows |
|---|---|---|
| `01_overview.mp4` | 15 s | The whole teacher: encoder 4/6/6 blocks, latent 8, decoder 6/6/4 + 4 refine, skip arcs. The 3 band blocks (AFLB*) light up, then copies of the degraded image fly into each of them (they all take the input image). Output = restored + input. |
| `02_bandsplit.mp4` | 15 s | Inside one band block: image → Conv 3×3 → P → FFT spectrum. The SGB reads P and gives 8 shape numbers; the dot, star, lobe and rest masks grow on the spectrum; the spectrum splits into 4 cards; IFFT gives 4 band maps. |
| `03_bsa.mp4` | 14 s | 4 cross-attentions (q = band, k/v = X), then BSA: a pixel probe through the 4 band layers and the 4×4 attention at that pixel; then Σ → Conv 1×1 → CA(q = X, k/v = X_m) → α·CA + X → back to the decoder. |
| `04_shapes.mp4` | 12.5 s | The SGB adapts the bands per image: starting shapes → noise σ50 → rain → haze → haze + rain, with the share of the spectrum in each band. |
| `05_dcpt.mp4` | 14 s | Stage 1 DCPT: decoder features of 3 levels → classifier → 11 CDD-11 classes (88% held-out accuracy); the class loss also trains the band blocks. Stage 2: classifier dropped, fine-tune for restoration from the DCPT weights. |
| `00_bandir_all.mp4` | ~68 s | All five joined with short crossfades. |

Narrated copies (same video, plus a voice): `NN_<clip>_voice.mp4` and `00_bandir_all_voice.mp4`.
Subtitles for them are in `voice/*.srt`.

## Narration (voice)

- Voice: Kokoro-82M (Apache-2.0), ONNX version `kokoro-v1.0.onnx` + `voices-v1.0.bin` from
  github.com/thewh1teagle/kokoro-onnx (release model-files-v1.0), run on the CPU (4 threads) through
  `kokoro-onnx` 0.6.1 in its own venv `/home/minura/Himeth/anim_tools/tts`. Voice `am_michael` (US male), speed 1.05.
- Script: `narration.json`. Each line has `at` (the second in the silent clip where it should start) and `text`.
  This short version fits the current clips (every scene stops speaking 0.4 s before its clip ends, so nothing
  overlaps across the 0.6 s crossfades). `narration_long.json` is the fuller ~2-minute script, kept for when the
  clips are made longer.
- Re-make after editing the script (only changed lines are re-spoken; ~10 s if nothing changed, ~1.5 min from
  scratch): `bash slides_anim/voice_all.sh`. If a scene is too long it stops and says by how many seconds.
  The silent videos are never changed.
- `voice/timeline.json` lists when each line is spoken; `voice/*.wav` are the narration tracks.

## What is real and what is illustration

- Real (from our code or logs): block counts and order (`net/model.py`, `patches/shaped_bands.py`), 31.1M
  params, 7.45M classifier, 88% held-out 11-class accuracy (log.md, 2026-12-07), the input / BandIR output
  images (`results/presentation_11_19/restored_images`), and the band shapes in clips 2 and 4: the learned block-2
  (fre2) shape parameters per degradation from `results/meeting_10_25/mask_shapes_epoch20/shape_params.csv`,
  drawn with the same formula as `band_masks()`.
- The 4 band maps in clip 2 are computed with the real `band_masks()` and the learned haze+rain shapes, but on the
  image itself (in the model they act on conv features P), so they show what each band keeps.
- Illustration only: the 4×4 attention weights in clip 3 and the class bar heights in clip 5 (only the winning
  class and the 88% are real). The spectra are of the example images.

## How it works (plain words)

1. `index.html` + `anim.js` is a web page that builds the 3D scene with three.js (a JavaScript 3D library).
   Every object's position, opacity and the camera are a function of the time `t`, so any frame can be drawn exactly.
2. `render.js` opens that page in a headless Chromium (no window), sets `t = 0, 1/30, 2/30, ...`, takes a
   screenshot of each frame (the 3D canvas plus the HTML labels) and pipes it straight into ffmpeg, which writes
   the MP4. No frame files are kept on disk. Chromium draws with SwiftShader, a CPU renderer, so the GPU
   (training) is not touched.
3. `make_assets.py` makes the textures (image crops, spectra, band maps, `shapes.json`) on the CPU.

**three.js vs Blender.** The student video is a three.js page, so three.js gives the same look, the labels are
plain HTML text (easy to edit), it is light (~0.5 GB of tools) and it renders on the CPU in minutes. Blender would
give nicer lighting and shadows, but it is a ~1 GB install, its good renderers want the GPU (busy with training)
or take hours on the CPU, and text labels are harder to edit. So this uses three.js only; Blender can be added
later for one hero shot if wanted.

## Tools (installed only inside /home/minura/Himeth)

`/home/minura/Himeth/anim_tools` (~0.5 GB): three.js 0.187.0 and playwright-core 1.49.1 (Node 18 compatible)
in `node_modules`, Chromium headless shell in `browsers/`, ffmpeg 9 (static, from the imageio-ffmpeg wheel)
in `py/`, and `libs/libasound.so.2` (the one system library Chromium was missing, taken from the Ubuntu
package without root). `env_anim.sh` sets the paths. The three.js files and the JetBrains Mono font
(OFL) are copied into `vendor/`, so this folder works on its own.

## Re-render

```bash
source /home/minura/Himeth/env.sh                        # Python env (only for make_assets.py)
CUDA_VISIBLE_DEVICES= python slides_anim/make_assets.py  # only if images / shapes changed
bash slides_anim/render_all.sh                           # all clips, ~1-2 min each
CLIPS="bsa" bash slides_anim/render_all.sh               # one clip (the joined video is rebuilt)
```

Single stills for checking: `source /home/minura/Himeth/anim_tools/env_anim.sh; node slides_anim/render.js --clip bsa --stills 3,6,9 --outdir <dir>`.
Other sizes: `node slides_anim/render.js --clip overview --w 1280 --h 720 --out out/overview_720.mp4`.

## Tweak

All in `anim.js`:
- colours: the `C` table at the top (e.g. `block` is the pink of the teacher blocks; set it to `#9cc3e4` for blue);
- every label: the `TXT` table (per clip);
- clip lengths: `CLIPS`;
- timing: in each `clip...()` function, `show(object, t0, { t1 })` makes an object appear at `t0` seconds
  (and leave at `t1`); the `camPath([...])` list gives the camera position and look-at point at given times.

Live preview with mouse orbit (from the laptop through an SSH tunnel, nothing saved locally):

```bash
cd /home/minura/Himeth/AdaIR/slides_anim && python -m http.server 8090 --bind 127.0.0.1
```

```bash
ssh -N -L 8090:127.0.0.1:8090 minura@<qbits address>
```

Then open `http://localhost:8090/index.html?clip=overview` (add `&orbit=1` to drag the camera, `&title=0`
to hide the top-right title; space = pause, arrows = step).
