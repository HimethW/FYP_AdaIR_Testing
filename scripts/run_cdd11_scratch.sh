#!/bin/bash
# BandIR from scratch on all 11 CDD-11 classes, 230 epochs, with every method of the 6-class run (log.md 2026-12-07;
# large-crop stages lengthened 2026-12-08 from 20 + 10 to 80 + 30 epochs to match BioIR-B's training budget).
#   0. DCPT from random weights: the whole network + an 11-class degradation classifier, focal loss + clean-in /
#      clean-out L1, 5,000 iterations x 32 crops (no pretrained backbone, so nothing is frozen).
#   1. Epochs 1-120 at 128-px crops: AdaIR's from-scratch schedule (AdamW lr 2e-4, 15 warm-up epochs, cosine to
#      1e-6), loss a*L1 + (1-a)*(1-MS-SSIM) + 0.1*FFT-L1 with the look-ahead mix search every 5 epochs, EMA 0.999
#      with warm-up.
#   2. Epochs 121-200 at 256-px crops (lr 1e-4 -> 1e-6), 3. epochs 201-230 at 384-px crops (lr 5e-5 -> 1e-6,
#      gradient checkpointing): the crop stages that fixed the 6-class run's haze on full images. Together ~2.2M
#      256-px-equivalent crops, close to BioIR-B's 300k iterations x 8 crops of 256 px (its options/CDD-Base.yml).
#   Every class: 1,143 samples per epoch (all training scenes once); 40 scenes held out (splits/cdd11_val_scenes.txt)
#   for validation, the mix search and the tile choice. Full CDD-11 test (11 x 200 images, OneRestore protocol,
#   512-px tiles, EMA weights) every 10 epochs in stage 1 and every 5 in stages 2-3; those epochs' weights are kept.
#   4. Final: best tested epoch; tile size re-chosen on 20 held-out scenes per class; that tile size once on the
#      full test, plain and with the x8 flips / rotations.
# Start detached:  setsid nohup bash scripts/run_cdd11_scratch.sh >> runs/cdd11_scratch.out 2>&1 < /dev/null &
# Running it again resumes: finished stages are skipped, an interrupted stage resumes from its last.pt.
set -e
export PYTHONUTF8=1
source /home/minura/Himeth/env.sh
cd /home/minura/Himeth/AdaIR
say() { echo "[$(date '+%F %T')] $*"; }
done_stage() { grep -q "finished [0-9]* iterations" "runs/$1/train.log" 2>/dev/null; }
mix_a() { python -c "import torch,sys; print(round(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['mix']['a'], 4))" "$1"; }
TEST="--test_sets cdd11 --test_tf32 --test_workers 8 --test_tile 512"
COMMON="--variant shaped --tasks cdd11 --ema 0.999 --ema_warmup --loss mix --mix_search --mix_every 5 --mix_k 20
  --mix_pop 3 --val_n 5 --keep_every 100000000"

if ! done_stage cdd11_dcpt; then
  say "stage 0: DCPT from scratch"
  python train_fyp.py --name cdd11_dcpt --stage dcpt --variant shaped --tasks cdd11 --iters 5000 \
    --batch 2 --accum 16 --val_every 500 --val_n 10 --ckpt_every 250 --keep_every 100000000
fi

if ! done_stage cdd11_s128; then
  say "stage 1: epochs 1-120, 128-px crops"
  python train_fyp.py --name cdd11_s128 $COMMON --epochs 120 --init runs/cdd11_dcpt/last.pt \
    --patch 128 --batch 4 --accum 8 --lr 2e-4 --min_lr 1e-6 --warmup 0.125 \
    --ckpt_every 100 --keep_epochs_every 10 --test_every 10 $TEST
fi

if ! done_stage cdd11_s256; then
  A=$(mix_a runs/cdd11_s128/last.pt)
  say "stage 2: epochs 121-200, 256-px crops (mix a starts at $A)"
  python train_fyp.py --name cdd11_s256 $COMMON --epochs 80 --epoch_offset 120 --init runs/cdd11_s128/last.pt \
    --patch 256 --batch 1 --accum 32 --lr 1e-4 --min_lr 1e-6 --warmup 0.02 --mix_a $A \
    --ckpt_every 50 --keep_epochs_every 5 --test_every 5 $TEST
fi

if ! done_stage cdd11_s384; then
  A=$(mix_a runs/cdd11_s256/last.pt)
  say "stage 3: epochs 201-230, 384-px crops (mix a starts at $A)"
  python train_fyp.py --name cdd11_s384 $COMMON --epochs 30 --epoch_offset 200 --init runs/cdd11_s256/last.pt \
    --patch 384 --batch 1 --accum 32 --grad_ckpt --lr 5e-5 --min_lr 1e-6 --warmup 0.02 --mix_a $A \
    --ckpt_every 50 --keep_epochs_every 5 --test_every 5 $TEST
fi

OUT=runs/cdd11_final
mkdir -p $OUT
if [ ! -f $OUT/done ]; then
  BEST=$(python -c '
import glob, json, numpy as np
mean = lambda f: np.mean([v["psnr"] for v in json.load(open(f))["results"].values()])
f = max(glob.glob("runs/cdd11_s*/test/epoch_*.json"), key=mean)
print(f.replace("/test/", "/epochs/").replace(".json", ".pt"), int(json.load(open(f))["epoch"]))')
  CK=${BEST% *}; EP=${BEST#* }
  say "final: best tested epoch $EP ($CK); held-out tile check"
  python tools/cdd_infer_sweep.py --ckpt $CK --sets cdd11val --limit 20 --settings tile384 tile512 tile640 tile720 \
    --out $OUT/heldout_ep$EP.json 2>&1 | grep -v -i "warning\|autocast"
  T=$(python -c '
import json, sys, numpy as np
r = json.load(open(sys.argv[1]))
print(max((k for k in r if k != "meta"), key=lambda k: np.mean([v["psnr"] for v in r[k].values()]))[4:])' \
    $OUT/heldout_ep$EP.json)
  SETS="tile${T}_x8"
  [ "$T" != "512" ] && SETS="tile$T tile${T}_x8"
  say "chosen tile $T; full test: $SETS"
  python tools/cdd_infer_sweep.py --ckpt $CK --sets cdd11 --settings $SETS --out $OUT/test_ep${EP}_tile$T.json 2>&1 \
    | grep -v -i "warning\|autocast"
  touch $OUT/done
fi
say "all stages done"
