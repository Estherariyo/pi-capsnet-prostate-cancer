#!/bin/bash
# Component ablations of the proposed cascade (reviewer comments 1.2 and 1.4).
# Same fixed 100x100 crop, folds (seed 42) and 300-epoch recipe as the reported
# proposed model; each variant changes one component:
#   nocaps   --cnn-head    capsule layers replaced by ordinary convolutions
#   norecon  --no-recon    reconstruction loss weight 0
#   nozonal  --zero-zonal  zonal-mask input channel zeroed
# One GPU per fold, the three variants concurrently on that GPU.
set -u
cd /workspace/minisegcaps/src
CV=/workspace/minisegcaps/data/picai_cache_cv
RAM=/dev/shm/picai_cache_cv
L=/workspace/minisegcaps/logs
CK=/workspace/minisegcaps/checkpoints_ablations
mkdir -p $CK $L
echo "=== PREPROCESS START $(date -u +%FT%TZ)"
[ -f $CV/all_manifest.csv ] || python3 preprocess_picai_cv.py --out-root $CV > $L/preprocess_picai_cv.log 2>&1
[ -d $CV/fold4/valid ] || python3 build_cv_folds.py --cv-root $CV > $L/build_cv_folds.log 2>&1
echo "=== PREPROCESS DONE $(date -u +%FT%TZ)"
mkdir -p $RAM; for k in 0 1 2 3 4; do [ -d $RAM/fold$k ] || cp -r $CV/fold$k $RAM/fold$k; done
echo "=== STAGED $(date -u +%FT%TZ)"
run () {  # $1 variant tag, $2 fold, $3 train-only flag, $4 eval flag (may be empty)
  local m=$1 k=$2 tf=$3 ef=$4
  export CUDA_VISIBLE_DEVICES=$k
  python3 train.py --data-root $RAM/fold$k --balanced --epochs 300 --batch-size 256 --num-workers 3 \
    --seg-first-cascade $tf --checkpoint-dir $CK/$m/fold$k > $L/train_abl_${m}_fold$k.log 2>&1
  echo "=== $m fold$k TRAIN DONE $(date -u +%FT%TZ)"
  python3 evaluate.py --data-root $RAM/fold$k --checkpoint $CK/$m/fold$k/best.pt --split valid \
    --seg-first-cascade $ef --dump-slices $L/slices_abl_${m}_fold$k.csv > $L/evaluate_abl_${m}_fold$k.log 2>&1
  echo "=== $m fold$k EVAL DONE $(date -u +%FT%TZ)"
}
for k in 0 1 2 3 4; do
  run nocaps  $k --cnn-head   --cnn-head &
  run norecon $k --no-recon   "" &
  run nozonal $k --zero-zonal --zero-zonal &
done
wait
echo "ALL_ABLATIONS_DONE $(date -u +%FT%TZ)"
