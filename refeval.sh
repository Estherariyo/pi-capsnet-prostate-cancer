#!/bin/bash
# Re-score the existing baseline and B v1 checkpoints on the rebuilt corrected
# cache with --dump-slices (per-slice CSV), for patient-level AUROC, McNemar,
# exact specificity with the 17 counted as FN, and lesion-positive Dice.
# Runs one fold per GPU in parallel. Inference only; no training.
set -u
M=/workspace/minisegcaps/logs/REFEVAL_DONE.marker
[ -f $M ] && { echo "refeval already done"; exit 0; }
cd /workspace/minisegcaps/src
L=/workspace/minisegcaps/logs; C=/workspace/minisegcaps/ckpt_ref; R=/dev/shm/picai_cache_cv
for m in baseline bv1; do for k in 0 1 2 3 4; do
  while [ ! -s $C/$m/fold$k/best.pt ]; do sleep 30; done; done; done
sleep 60   # let any in-flight scp finish writing
for k in 0 1 2 3 4; do
  ( export CUDA_VISIBLE_DEVICES=$k
    python3 evaluate.py --data-root $R/fold$k --checkpoint $C/baseline/fold$k/best.pt --split valid \
      --dump-slices $L/slices_cv_baseline_fold$k.csv > $L/evaluate_ref_baseline_fold$k.log 2>&1
    python3 evaluate.py --data-root $R/fold$k --checkpoint $C/bv1/fold$k/best.pt --split valid \
      --seg-first-cascade --dump-slices $L/slices_cv_segfirst_bv1_fold$k.csv > $L/evaluate_ref_bv1_fold$k.log 2>&1
    echo "refeval fold$k done $(date -u +%FT%TZ)" ) &
done
wait
echo "REFEVAL_DONE $(date -u +%FT%TZ)"; touch $M
