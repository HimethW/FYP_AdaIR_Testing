#!/bin/bash
# Final evaluation of the from-scratch BandIR CDD-11 run (scripts/run_cdd11_scratch.sh). Replaces that script's
# step 4 since 2026-12-15 (user: the full test at every tile size, plain and with the x8 flips / rotations, not one
# tile chosen on a few scenes).
#   1. Waits until stage 3 (runs/cdd11_s384) has finished and its training process is gone.
#   2. Model: best tested epoch by mean PSNR over all stages (the 512-px per-epoch test), EMA weights.
#   3. Elgin (user, 2026-12-17: "Yes, use Elgin GPU2"): tile384_x8, the slowest setting, runs on Elgin GPU2 in fp32
#      (scripts/cdd11_final_elgin.sh; weights copied over ssh and checked by sha256). Elgin GPU2 is ~2.8x slower than
#      qbits (1.56 s vs ~2.9 s per image plain, results of 2026-12-13), so one setting there is the best split: qbits
#      ~23 h, Elgin ~23 h, instead of ~31 h on qbits alone. If Elgin cannot be reached, qbits runs it too.
#   4. Held-out tile check (20 held-out training scenes per class, plain, 384 / 512 / 640 / 720): only picks which
#      tile size is the headline row without looking at the test set.
#   5. Full CDD-11 test (11 x 200 images, OneRestore protocol, TF32 as the per-epoch test) at 384, 512, 640 and
#      720-px tiles (N/4 overlap): all four plain first, then qbits' x8 settings (the held-out pick first). One setting
#      per call into one JSON; a rerun skips settings already in it. runs/cdd11_final/table.md is rewritten after each.
#   6. Fetches Elgin's JSON, checks it against qbits' plain run at the same tile (no NaN; no class with more than 8
#      images over 0.5 dB below plain, the sign of Elgin GPU1's corruption), merges it marked "Elgin GPU2, fp32". If the
#      check fails or Elgin's run died, qbits runs that setting itself.
# Start detached:  setsid nohup bash scripts/cdd11_final_eval.sh >> runs/cdd11_final/final.out 2>&1 < /dev/null &
# Dry run (no waiting, prints the commands):  DRY=1 bash scripts/cdd11_final_eval.sh
set -e
export PYTHONUTF8=1
source /home/minura/Himeth/env.sh
cd /home/minura/Himeth/AdaIR
say() { echo "[$(date '+%F %T')] $*"; }
run() { if [ -n "$DRY" ]; then echo "DRY: $*"; else "$@" 2>&1 | grep --line-buffered -v -i "warning\|autocast" || true; fi; }
have() { python -c "import json, sys; sys.exit(0 if sys.argv[2] in json.load(open(sys.argv[1])) else 1)" "$1" "$2" 2>/dev/null; }
elgin() { timeout 300 ssh -o BatchMode=yes -o ConnectTimeout=30 elgin "$@"; }
OUT=runs/cdd11_final
EL=/mnt/minura/minura/Himeth/AdaIR
EX8=tile384_x8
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
F=$OUT/test_ep$EP.json
EF=$OUT/test_ep${EP}_elgin.json
estatus() { elgin "if [ -f $EL/$EF.done ]; then echo done; elif pgrep -f '[c]dd11_final_elgin.sh' > /dev/null; then echo running; else echo idle; fi" 2>/dev/null || true; }

if have $F $EX8; then
  EX8=""
elif [ -n "$DRY" ]; then
  echo "DRY: copy $CK to elgin:$EL/$OUT/epoch_$EP.pt, start $EX8 on Elgin GPU2 into $EF"
else
  ST=$(estatus)
  if [ "$ST" = done ] || [ "$ST" = running ]; then
    say "Elgin part already $ST"
  elif [ "$ST" = idle ] && elgin "mkdir -p $EL/$OUT" && scp -q -o BatchMode=yes $CK elgin:$EL/$OUT/epoch_$EP.pt \
       && [ "$(sha256sum < $CK | cut -c1-64)" = "$(elgin "sha256sum < $EL/$OUT/epoch_$EP.pt" | cut -c1-64)" ] \
       && elgin "cd $EL || exit 1; setsid nohup bash scripts/cdd11_final_elgin.sh $OUT/epoch_$EP.pt $EF $EX8 >> $OUT/elgin.out 2>&1 < /dev/null &"; then
    say "started $EX8 on Elgin GPU2 (weights copied, sha256 matches; log $EL/$OUT/elgin.out)"
  else
    say "Elgin not reachable or the copy failed (status '$ST'): qbits runs $EX8 too"
    EX8=""
  fi
fi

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

table() {
  python - $F $H $T <<'EOF'
import json, sys
import numpy as np
f, h, t = sys.argv[1:]
r, held = json.load(open(f)), json.load(open(h))
where = r["meta"].get("where", {})
keys = [k for k in r if k != "meta"]
cls = list(r[keys[0]])
name = lambda c: c.split("_", 1)[1].replace("_", "+")
out = [f"Final evaluation, epoch {r['meta']['epoch']} ({r['meta']['ckpt']}), CDD-11 test 11 x 200, OneRestore "
       f"protocol, EMA; qbits, {r['meta']['precision']} unless marked. PSNR / SSIM. Held-out pick (20 scenes per class, "
       f"plain): tile {t} ("
       + ", ".join(f"{k[4:]} {np.mean([v['psnr'] for v in held[k].values()]):.3f}" for k in held if k != "meta") + ").",
       "", "| setting | " + " | ".join(name(c) for c in cls) + " | **mean (11)** |", "|---" * (len(cls) + 2) + "|"]
for k in keys:
    v = r[k]
    out.append(f"| {k}" + (f" ({where[k]})" if k in where else "") + " | "
               + " | ".join(f"{v[c]['psnr']:.2f} / {v[c]['ssim']:.4f}" for c in cls)
               + f" | **{np.mean([v[c]['psnr'] for c in cls]):.2f} / {np.mean([v[c]['ssim'] for c in cls]):.4f}** |")
open(f.rsplit("/", 1)[0] + "/table.md", "w").write("\n".join(out) + "\n")
EOF
}

X8=""
for t in $T 512 720 640 384; do
  s=tile${t}_x8
  [[ " $X8 " == *" $s "* || "$s" == "$EX8" ]] || X8="$X8 $s"
done
for S in tile384 tile512 tile640 tile720 $X8; do
  if have $F $S; then say "skip $S (already in $F)"; continue; fi
  say "full test: $S"
  run python tools/cdd_infer_sweep.py --ckpt $CK --sets cdd11 --settings $S --out $F
  [ -n "$DRY" ] && continue
  have $F $S || { say "ERROR: $S did not finish"; exit 1; }
  table
done

if [ -n "$EX8" ] && [ -n "$DRY" ]; then
  echo "DRY: wait for $EF.done on Elgin, fetch, check against plain, merge into $F (else run $EX8 on qbits)"
elif [ -n "$EX8" ]; then
  say "waiting for Elgin ($EX8)"
  miss=0
  while true; do
    ST=$(estatus)
    [ "$ST" = done ] || [ "$ST" = idle ] && break
    if [ -z "$ST" ]; then miss=$((miss + 1)); [ $miss -ge 36 ] && break; else miss=0; fi  # unreachable for 6 h
    sleep 600
  done
  if [ "$ST" = done ] && scp -q -o BatchMode=yes elgin:$EL/$EF $EF && python - $F $EF $EX8 <<'EOF'
import json, math, sys
f, ef, s = sys.argv[1:]
r, e = json.load(open(f)), json.load(open(ef))
plain = s.split("_x")[0]
bad = False
for c, v in e[s].items():
    p = r[plain][c]["per_image"]
    d = [a[0] - p[k][0] for k, a in v["per_image"].items()]
    nan = sum(1 for x in d if math.isnan(x))
    low = sum(1 for x in d if x < -0.5)
    print(f"  {c}: {len(d)} images, NaN {nan}, more than 0.5 dB below plain {low}, mean gain {sum(x for x in d if not math.isnan(x)) / len(d):+.3f}")
    bad |= nan > 0 or low > 8 or len(d) != len(p)
if bad:
    sys.exit("Elgin result fails the check")
r[s] = e[s]
r["meta"].setdefault("where", {})[s] = "Elgin GPU2, fp32"
json.dump(r, open(f, "w"))
EOF
  then
    say "merged $EX8 from Elgin into $F"
  else
    say "Elgin part not usable (status '$ST'): running $EX8 on qbits"
    run python tools/cdd_infer_sweep.py --ckpt $CK --sets cdd11 --settings $EX8 --out $F
    have $F $EX8 || { say "ERROR: $EX8 did not finish"; exit 1; }
  fi
  table
fi
[ -n "$DRY" ] && { say "dry run done"; exit 0; }
touch $OUT/full_done
say "final evaluation done: $OUT/table.md"
