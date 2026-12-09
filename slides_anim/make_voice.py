"""Make the narration for the BandIR clips with Kokoro-82M on the CPU and place it on each clip's timeline.

    /home/minura/Himeth/anim_tools/tts/bin/python -I slides_anim/make_voice.py [--script slides_anim/narration.json]
    (normally run through slides_anim/voice_all.sh, which also puts the audio into the videos)

Reads the script (narration.json): per clip, lines with a start time `at` in clip seconds. A line starts at `at`
or `gap` seconds after the previous line ends, whichever is later. Clip lengths are read from anim.js (CLIPS),
so the audio always matches the silent videos.

Writes slides_anim/voice/:
  NN_<clip>.wav          narration of one clip, exactly the clip's length (24 kHz mono)
  NN_<clip>.srt          subtitles for that clip
  00_bandir_all.wav/.srt the same for the joined video (clips overlap by the 0.6 s crossfade of render_all.sh)
  timeline.json          start / end of every line, per clip and in the joined video
Fails (exit 1) if a clip's speech does not end `tail` seconds before the clip ends, and says by how much.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import wave

import numpy as np
import onnxruntime as rt
from kokoro_onnx import Kokoro

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = "/home/minura/Himeth/anim_tools/tts_models"
NUM = {"overview": "01", "bandsplit": "02", "bsa": "03", "shapes": "04", "dcpt": "05"}
ORDER = ["overview", "bandsplit", "bsa", "shapes", "dcpt"]
XFADE = 0.6  # crossfade between clips in out/00_bandir_all.mp4 (render_all.sh)
THREADS = 4  # CPU threads for the voice model (keeps the training's data loading unaffected)


def clip_lengths():
    src = open(os.path.join(HERE, "anim.js")).read()
    return {k: float(v) for k, v in re.findall(r"^\s*(\w+): \{ dur: ([\d.]+), build:", src, re.M)}


def write_wav(path, x, sr):
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm.tobytes())


def srt_time(s):
    ms = int(round(s * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def write_srt(path, items):
    with open(path, "w") as f:
        for i, (a, b, text) in enumerate(items, 1):
            f.write(f"{i}\n{srt_time(a)} --> {srt_time(b)}\n{text}\n\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", default=os.path.join(HERE, "narration.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "voice"))
    args = ap.parse_args()
    cfg = json.load(open(args.script))
    lengths = clip_lengths()
    os.makedirs(args.out, exist_ok=True)
    so = rt.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = THREADS, 1
    session = rt.InferenceSession(os.path.join(MODELS, "kokoro-v1.0.onnx"), so, providers=["CPUExecutionProvider"])
    tts = Kokoro.from_session(session, os.path.join(MODELS, "voices-v1.0.bin"))
    cache = os.path.join(args.out, "cache")  # one .npy per (voice, speed, text), so only changed lines are re-made
    os.makedirs(cache, exist_ok=True)

    def speak(text):
        f = os.path.join(cache, hashlib.sha1(f"{voice}|{speed}|{text}".encode()).hexdigest()[:16] + ".npy")
        if not os.path.exists(f):
            audio, sr = tts.create(text, voice=voice, speed=speed, lang="en-us")
            assert sr == 24000, sr
            np.save(f, audio.astype(np.float32))
        return np.load(f), 24000
    voice, speed, gap, tail = cfg["voice"], cfg.get("speed", 1.0), cfg.get("gap", 0.3), cfg.get("tail", 0.4)

    scenes, sr, problems = {}, None, []
    for sc in cfg["scenes"]:
        clip, dur = sc["clip"], lengths[sc["clip"]]
        t, placed = 0.0, []
        for ln in sc["lines"]:
            audio, sr = speak(ln["text"])
            start = max(ln["at"], t + gap if placed else ln["at"])
            end = start + len(audio) / sr
            placed.append(dict(at=ln["at"], start=round(start, 2), end=round(end, 2), text=ln["text"], audio=audio))
            t = end
        late = t - (dur - tail)
        print(f"{clip:10s} clip {dur:5.1f} s, speech ends {t:5.2f} s" + (f"  TOO LONG by {late:.2f} s" if late > 0 else
                                                                         f"  ({-late:.2f} s to spare)"))
        for p in placed:
            print(f"    at {p['at']:5.1f} -> {p['start']:5.2f}-{p['end']:5.2f}  {p['text']}")
        if late > 0:
            problems.append(clip)
        scenes[clip] = (dur, placed)
    if problems:
        sys.exit(f"Speech too long for: {', '.join(problems)}. Shorten those lines (or move their `at`), then re-run.")

    peak = max(np.abs(p["audio"]).max() for _, pl in scenes.values() for p in pl)
    gain = 0.89 / peak  # same gain for every line, so all scenes are equally loud
    timeline, offset, all_items, parts = {}, 0.0, [], []
    for clip in ORDER:
        if clip not in scenes:
            continue
        dur, placed = scenes[clip]
        track = np.zeros(int(round(dur * sr)), dtype=np.float32)
        for p in placed:
            i = int(round(p["start"] * sr))
            a = p["audio"][: len(track) - i] * gain
            track[i:i + len(a)] += a
        name = f"{NUM[clip]}_{clip}"
        write_wav(os.path.join(args.out, f"{name}.wav"), track, sr)
        write_srt(os.path.join(args.out, f"{name}.srt"), [(p["start"], p["end"], p["text"]) for p in placed])
        timeline[clip] = dict(clip_seconds=dur, offset_in_joined=round(offset, 2),
                              lines=[{k: p[k] for k in ("at", "start", "end", "text")} for p in placed])
        all_items += [(offset + p["start"], offset + p["end"], p["text"]) for p in placed]
        parts.append((offset, track))
        offset += dur - XFADE
    total = np.zeros(int(round((offset + XFADE) * sr)), dtype=np.float32)
    for off, tr in parts:
        i = int(round(off * sr))
        total[i:i + len(tr)] += tr[: len(total) - i]
    write_wav(os.path.join(args.out, "00_bandir_all.wav"), total, sr)
    write_srt(os.path.join(args.out, "00_bandir_all.srt"), all_items)
    json.dump(dict(voice=voice, speed=speed, script=os.path.basename(args.script), scenes=timeline),
              open(os.path.join(args.out, "timeline.json"), "w"), indent=1)
    print(f"wrote {args.out}: {len(parts)} clips, joined narration {len(total) / sr:.2f} s")


if __name__ == "__main__":
    main()
