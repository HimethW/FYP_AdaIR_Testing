#!/bin/bash
# Elgin part of scripts/cdd11_final_eval.sh (user, 2026-12-17: "Yes, use Elgin GPU2"). Runs the given full-test
# settings of the final model on Elgin GPU2 only (GPU1 corrupts results under long load, GPU0 has other users' jobs),
# in true fp32 (Turing has no TF32; --fp32 only makes the JSON say so). Started over ssh by cdd11_final_eval.sh on
# qbits, which copies the weights here first and later fetches and checks the JSON. Skips settings already in the JSON;
# writes <out>.done when all are in.
#   bash scripts/cdd11_final_elgin.sh <ckpt> <out.json> <setting>...
# LIMIT=n (environment) restricts each class to n images, for testing only.
set -e
export PYTHONUTF8=1
source /mnt/minura/minura/Himeth/env.sh > /dev/null
cd /mnt/minura/minura/Himeth/AdaIR
say() { echo "[$(date '+%F %T') UTC] $*"; }
have() { python -c "import json, sys; sys.exit(0 if sys.argv[2] in json.load(open(sys.argv[1])) else 1)" "$1" "$2" 2>/dev/null; }
CK=$1; OUT=$2; shift 2
for S in "$@"; do
  have $OUT $S && { say "skip $S (already in $OUT)"; continue; }
  say "full test on GPU2: $S ($CK)"
  CUDA_VISIBLE_DEVICES=2 python -u tools/cdd_infer_sweep.py --ckpt $CK --sets cdd11 --settings $S --fp32 --out $OUT ${LIMIT:+--limit $LIMIT} \
    2>&1 | grep --line-buffered -v -i "warning\|autocast" || true
  have $OUT $S || { say "ERROR: $S did not finish"; exit 1; }
done
touch $OUT.done
say "Elgin part done: $*"
