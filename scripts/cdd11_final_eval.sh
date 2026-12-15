#!/bin/bash
# Final evaluation of the from-scratch BandIR CDD-11 run (scripts/run_cdd11_scratch.sh). Replaces that script's
# step 4 since 2026-12-15 (user: the full test at every tile size, plain and with the x8 flips / rotations, not one
# tile chosen on a few scenes).
#   1. Waits until stage 3 (runs/cdd11_s384) has finished and its training process is gone.
#   2. Model: best tested epoch by mean PSNR over all stages (the 512-px per-epoch test), EMA weights.
#   3. Held-out tile check (20 held-out training scenes per class, plain, 384 / 512 / 640 / 720): only picks which
#      tile size is the headline row without looking at the test set.
#   4. Full CDD-11 test (11 x 200 images, OneRestore protocol, TF32 as the per-epoch test) at 384, 512, 640 and
#      720-px tiles (N/4 overlap): all four plain first, then all four x8 (the held-out pick first). One setting per
#      call into one JSON; a rerun skips settings already in it. runs/cdd11_final/table.md is rewritten after each.
# Start detached:  setsid nohup bash scripts/cdd11_final_eval.sh >> runs/cdd11_final/final.out 2>&1 < /dev/null &
# Dry run (no waiting, prints the commands):  DRY=1 bash scripts/cdd11_final_eval.sh
set -e
export PYTHONUTF8=1
source /home/minura/Himeth/env.sh
cd /home/minura/Himeth/AdaIR
say() { echo "[$(date '+%F %T')] $*"; }
run() { if [ -n "$DRY" ]; then echo "DRY: $*"; else "$@" 2>&1 | grep --line-buffered -v -i "warning\|autocast" || true; fi; }
have() { python -c "import json, sys; sys.exit(0 if sys.argv[2] in json.load(open(sys.argv[1])) else 1)" "$1" "$2" 2>/dev/null; }
OUT=runs/cdd11_final
mkdir -p $OUT
[ -f $OUT/full_done ] && { say "final evaluation already done ($OUT/full_done)"; exit 0; }

if [ -z "$DRY" ]; then
  say "waiting for stage 3 to finish"
  until grep -q "finished [0-9]* iterations" runs/cdd11_s384/train.log 2>/dev/null \
        && ! pgrep -f "train_fyp.py --name cdd11_s384" > /dev/null; do
    sleep 600
  done
fi

BEST=$(python - <<'EOF'
import glob, json, os, sys
import numpy as np
mean = lambda f: np.mean([v["psnr"] for v in json.load(open(f))["results"].values()])
f = max(glob.glob("runs/cdd11_s*/test/epoch_*.json"), key=mean)
ck = f.replace("/test/", "/epochs/").replace(".json", ".pt")
if not os.path.exists(ck):
    sys.exit(f"best tested epoch {f} ({mean(f):.3f}) has no weights at {ck}")
print(ck, int(json.load(open(f))["epoch"]), f"{mean(f):.3f}")
EOF
)
read -r CK EP M512 <<< "$BEST"
say "final: best tested epoch $EP ($CK, 512-px per-epoch test $M512)"

H=$OUT/heldout_ep$EP.json
for S in tile384 tile512 tile640 tile720; do
  have $H $S && continue
  say "held-out tile check: $S"
  run python tools/cdd_infer_sweep.py --ckpt $CK --sets cdd11val --limit 20 --settings $S --out $H
done
T=$(python - $H <<'EOF' 2>/dev/null || echo 512
import json, sys
import numpy as np
r = json.load(open(sys.argv[1]))
print(max((k for k in r if k != "meta"), key=lambda k: np.mean([v["psnr"] for v in r[k].values()]))[4:])
EOF
)
say "held-out pick (headline row): tile $T"

F=$OUT/test_ep$EP.json
X8="tile${T}_x8"
for t in 512 720 640 384; do [ "$t" != "$T" ] && X8="$X8 tile${t}_x8"; done
for S in tile384 tile512 tile640 tile720 $X8; do
  if have $F $S; then say "skip $S (already in $F)"; continue; fi
  say "full test: $S"
  run python tools/cdd_infer_sweep.py --ckpt $CK --sets cdd11 --settings $S --out $F
  [ -n "$DRY" ] && continue
  have $F $S || { say "ERROR: $S did not finish"; exit 1; }
  python - $F $H $T <<'EOF'
import json, sys
import numpy as np
f, h, t = sys.argv[1:]
r, held = json.load(open(f)), json.load(open(h))
keys = [k for k in r if k != "meta"]
cls = list(r[keys[0]])
name = lambda c: c.split("_", 1)[1].replace("_", "+")
out = [f"Final evaluation, epoch {r['meta']['epoch']} ({r['meta']['ckpt']}), CDD-11 test 11 x 200, OneRestore "
       f"protocol, EMA, {r['meta']['precision']}. PSNR / SSIM. Held-out pick (20 scenes per class, plain): tile {t} ("
       + ", ".join(f"{k[4:]} {np.mean([v['psnr'] for v in held[k].values()]):.3f}" for k in held if k != "meta") + ").",
       "", "| setting | " + " | ".join(name(c) for c in cls) + " | **mean (11)** |", "|---" * (len(cls) + 2) + "|"]
for k in keys:
    v = r[k]
    out.append(f"| {k} | " + " | ".join(f"{v[c]['psnr']:.2f} / {v[c]['ssim']:.4f}" for c in cls)
               + f" | **{np.mean([v[c]['psnr'] for c in cls]):.2f} / {np.mean([v[c]['ssim'] for c in cls]):.4f}** |")
open(f.rsplit("/", 1)[0] + "/table.md", "w").write("\n".join(out) + "\n")
EOF
done
[ -n "$DRY" ] && { say "dry run done"; exit 0; }
touch $OUT/full_done
say "final evaluation done: $OUT/table.md"
