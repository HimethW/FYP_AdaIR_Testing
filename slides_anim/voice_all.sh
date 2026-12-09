#!/usr/bin/env bash
# Narrate the BandIR clips (Kokoro-82M on the CPU) and put the voice into copies of the videos.
#   bash slides_anim/voice_all.sh                                  # uses slides_anim/narration.json
#   bash slides_anim/voice_all.sh --script slides_anim/narration_long.json   (needs longer clips; it will say by how much)
# Needs the silent videos from render_all.sh. The silent files are never changed; new files:
#   out/NN_<clip>_voice.mp4, out/00_bandir_all_voice.mp4 (video stream copied, AAC audio),
#   voice/*.wav, voice/*.srt (subtitles), voice/timeline.json (when each line is spoken).
set -euo pipefail
source /home/minura/Himeth/anim_tools/env_anim.sh
cd "$(dirname "$0")"
nice -n 15 /home/minura/Himeth/anim_tools/tts/bin/python -I make_voice.py "$@"
mux() {  # video, audio, output
  nice -n 15 "$FFMPEG" -y -loglevel error -i "$1" -i "$2" -map 0:v -map 1:a -c:v copy \
    -c:a aac -b:a 160k -ar 48000 -shortest -movflags +faststart "$3"
  echo "$3: $(du -h "$3" | cut -f1)"
}
for name in 01_overview 02_bandsplit 03_bsa 04_shapes 05_dcpt 00_bandir_all; do
  [ -f "out/$name.mp4" ] && [ -f "voice/$name.wav" ] && mux "out/$name.mp4" "voice/$name.wav" "out/${name}_voice.mp4"
done
