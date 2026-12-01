#!/bin/bash
# Supplementary Table S2: retrain BOTH models on the leakage-free prostate
# bounding-box crop (preprocess_picai_cv_bbox.py: zonal-mask bbox + 15% margin,
# resized to 100x100). Same folds (seed 42), same 300-epoch recipe as B v1 and
# the baseline. One GPU per fold, both models on that GPU concurrently.
# Eval writes per-slice CSVs for the patient-level analysis.
set -u
cd /workspace/minisegcaps/src
CV=/workspace/minisegcaps/data/picai_cache_cv_bbox
RAM=/dev/shm/picai_cache_cv_bbox
L=/workspace/minisegcaps/logs
CK=/workspace/minisegcaps/checkpoints_bbox
mkdir -p $CK $L
echo "=== BBOX PREPROCESS START $(date -u +%FT%TZ)"
[ -f $CV/all_manifest.csv ] || python3 preprocess_picai_cv_bbox.py --out-root $CV > $L/preprocess_picai_cv_bbox.log 2>&1
[ -d $CV/fold4/valid ] || python3 build_cv_folds.py --cv-root $CV > $L/build_cv_folds_bbox.log 2>&1
echo "=== BBOX PREPROCESS DONE $(date -u +%FT%TZ)"
mkdir -p $RAM; for k in 0 1 2 3 4; do [ -d $RAM/fold$k ] || cp -r $CV/fold$k $RAM/fold$k; done
echo "=== STAGED $(date -u +%FT%TZ)"
run () {  # $1 model tag, $2 fold, extra flags...
  local m=$1 k=$2; shift 2
  export CUDA_VISIBLE_DEVICES=$k
  python3 train.py --data-root $RAM/fold$k --balanced --epochs 300 --batch-size 256 --num-workers 7 "$@" \
    --checkpoint-dir $CK/$m/fold$k > $L/train_bbox_${m}_fold$k.log 2>&1
  echo "=== $m fold$k TRAIN DONE $(date -u +%FT%TZ)"
  python3 evaluate.py --data-root $RAM/fold$k --checkpoint $CK/$m/fold$k/best.pt --split valid "$@" \
    --dump-slices $L/slices_bbox_${m}_fold$k.csv > $L/evaluate_bbox_${m}_fold$k.log 2>&1
  echo "=== $m fold$k EVAL DONE $(date -u +%FT%TZ)"
}
for k in 0 1 2 3 4; do
  run bv1 $k --seg-first-cascade &
  run baseline $k &
done
wait
echo "ALL_BBOX_DONE $(date -u +%FT%TZ)"
