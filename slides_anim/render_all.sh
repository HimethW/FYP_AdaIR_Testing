#!/usr/bin/env bash
# Render the BandIR slide clips on the CPU (never touches the GPU).
#   bash slides_anim/render_all.sh                 # all clips
#   CLIPS="bsa shapes" bash slides_anim/render_all.sh   # only some (the joined video is rebuilt from whatever is in out/)
#   ONLY_POST=1 bash slides_anim/render_all.sh     # keep the MP4s, only remake GIFs and the joined video
# Output in slides_anim/out/: NN_<clip>.mp4 (1920x1080, 30 fps, H.264), NN_<clip>.gif (720 px, 12 fps),
# and 00_bandir_all.mp4 (all clips joined with 0.6 s crossfades).
set -euo pipefail
source /home/minura/Himeth/anim_tools/env_anim.sh
cd "$(dirname "$0")"
mkdir -p out
declare -A NUM=([overview]=01 [bandsplit]=02 [bsa]=03 [shapes]=04 [dcpt]=05)
for c in ${CLIPS:-overview bandsplit bsa shapes dcpt}; do
  name="${NUM[$c]}_$c"
  [ "${ONLY_POST:-0}" = 1 ] || nice -n 15 node render.js --clip "$c" --out "out/$name.mp4"
  nice -n 15 "$FFMPEG" -y -loglevel error -i "out/$name.mp4" -vf \
    "fps=12,scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle" \
    "out/$name.gif"
  echo "$name: $(du -h "out/$name.mp4" | cut -f1) mp4, $(du -h "out/$name.gif" | cut -f1) gif"
done

# join every clip that exists, in order, with crossfades
files=(); for c in overview bandsplit bsa shapes dcpt; do f="out/${NUM[$c]}_$c.mp4"; [ -f "$f" ] && files+=("$f"); done
if [ ${#files[@]} -ge 2 ]; then
  X=0.6; inputs=(); filter=""; prev="[0:v]"; offset=0
  for i in "${!files[@]}"; do
    inputs+=(-i "${files[$i]}")
    d=$("$FFMPEG" -i "${files[$i]}" 2>&1 | sed -n 's/.*Duration: \([0-9:.]*\).*/\1/p' | awk -F: '{print $1*3600+$2*60+$3}' || true)
    if [ "$i" -gt 0 ]; then
      filter+="${prev}[$i:v]xfade=transition=fade:duration=$X:offset=$offset[v$i];"; prev="[v$i]"
    fi
    offset=$(awk -v o="$offset" -v d="$d" -v x="$X" 'BEGIN{print o + d - x}')
  done
  nice -n 15 "$FFMPEG" -y -loglevel error "${inputs[@]}" -filter_complex "${filter%;}" -map "$prev" \
    -c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p -movflags +faststart out/00_bandir_all.mp4
  echo "00_bandir_all: $(du -h out/00_bandir_all.mp4 | cut -f1)"
fi
