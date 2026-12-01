#!/bin/bash
# GPU-count-aware variant of master_cv.sh. Runs the 5 folds' train+eval+
# Grad-CAM CONCURRENTLY in batches of NUM_GPUS, one per physical GPU
# (CUDA_VISIBLE_DEVICES pinning), instead of master_cv.sh's fully-sequential
# for-loop -- wall-clock becomes ceil(5/NUM_GPUS) fold-times instead of five
# stacked, since the folds are fully independent within a batch.
#
# NUM_GPUS defaults to nvidia-smi's reported count, or override explicitly
# (e.g. `NUM_GPUS=4 bash master_cv_parallel.sh`) if fewer GPUs were
# provisioned than the pod's own device count suggests. With NUM_GPUS=4 this
# runs folds 0-3 together, then fold 4 alone once a GPU frees up -- roughly
# 2x the wall-clock of a 5-GPU run (~2 fold-times instead of ~1), not 5x,
# since only one extra round is needed.
NUM_GPUS="${NUM_GPUS:-$(nvidia-smi -L 2>/dev/null | wc -l)}"
if [ -z "$NUM_GPUS" ] || [ "$NUM_GPUS" -lt 1 ]; then
  NUM_GPUS=1
fi
#
# RAM-CACHE OPTIMIZATION: the preprocessed cache is ~5-6GB total; this pod's
# 940GB RAM makes it trivially RAM-resident. Stages each fold's train/valid
# dir into a tmpfs mount before training starts, going a step further than
# local-NVMe -- removes disk/network read latency from the training loop
# entirely instead of just avoiding the network-filesystem contention that
# caused the prior run's fold-to-fold variance (5h26m to 13h23m under
# otherwise-identical settings). Falls back to the on-disk cache if tmpfs
# can't be mounted (e.g. no CAP_SYS_ADMIN in a restricted container).
#
# --num-workers 12 (vs. 8 in master_cv.sh): 80 vCPU / 5 concurrent fold
# processes = 16 cores each, so 8 left half of each fold's CPU allocation
# idle. Worth using -- dataset.py's random_affine augmentation calls
# scipy.ndimage.zoom for the scale augmentation, real per-sample CPU work,
# not just I/O wait.
#
# Preprocessing/fold-building is a one-time, shared, CPU-bound step -- runs
# once up front, sequentially, before any GPU work starts.
set -euo pipefail
cd /workspace/minisegcaps/src

CV_ROOT=/workspace/minisegcaps/data/picai_cache_cv
RAMDISK=/dev/shm/picai_cache_cv
CKPT_ROOT=/workspace/minisegcaps/checkpoints_cv
LOG_ROOT=/workspace/minisegcaps/logs
GRADCAM_ROOT=/workspace/minisegcaps/gradcam_cv
mkdir -p "$CKPT_ROOT" "$LOG_ROOT" "$GRADCAM_ROOT"

echo "=== PREPROCESS START $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
if [ ! -f "${CV_ROOT}/all_manifest.csv" ]; then
  python3 preprocess_picai_cv.py --out-root "$CV_ROOT" > "${LOG_ROOT}/preprocess_picai_cv.log" 2>&1
else
  echo "all_manifest.csv already exists, skipping preprocess"
fi
if [ ! -d "${CV_ROOT}/fold4/valid" ]; then
  python3 build_cv_folds.py --cv-root "$CV_ROOT" > "${LOG_ROOT}/build_cv_folds.log" 2>&1
else
  echo "fold dirs already exist, skipping build_cv_folds"
fi
echo "=== PREPROCESS DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

echo "=== RAMDISK STAGE START $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
# /dev/shm is already a tmpfs on this pod (confirmed 439G) -- use it directly,
# no mount privilege needed. Falls back to the on-disk cache only if /dev/shm
# is missing or unwritable (e.g. a different, more restricted container).
if ! mkdir -p "$RAMDISK" 2>/dev/null; then
  echo "WARNING: could not use /dev/shm -- falling back to the on-disk cache, no RAM speedup"
  RAMDISK="$CV_ROOT"
fi

if [ "$RAMDISK" != "$CV_ROOT" ]; then
  mkdir -p "$RAMDISK"
  for k in 0 1 2 3 4; do
    if [ ! -d "${RAMDISK}/fold${k}" ]; then
      echo "staging fold${k} into tmpfs..."
      cp -r "${CV_ROOT}/fold${k}" "${RAMDISK}/fold${k}"
    fi
  done
fi
echo "=== RAMDISK STAGE DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

run_fold () {
  local k=$1
  local gpu=$2
  export CUDA_VISIBLE_DEVICES=$gpu
  echo "=== FOLD $k (GPU $gpu) TRAIN START $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  python3 train.py \
    --data-root "${RAMDISK}/fold${k}" \
    --balanced --epochs 300 --batch-size 256 --num-workers 12 \
    --checkpoint-dir "${CKPT_ROOT}/fold${k}" \
    > "${LOG_ROOT}/train_cv_fold${k}.log" 2>&1
  echo "=== FOLD $k TRAIN DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

  python3 evaluate.py \
    --data-root "${RAMDISK}/fold${k}" \
    --checkpoint "${CKPT_ROOT}/fold${k}/best.pt" \
    --split valid \
    > "${LOG_ROOT}/evaluate_cv_fold${k}.log" 2>&1
  echo "=== FOLD $k EVAL DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

  python3 run_gradcam_validation.py \
    --data-root "${RAMDISK}/fold${k}/valid" \
    --checkpoint "${CKPT_ROOT}/fold${k}/best.pt" \
    --out-dir "${GRADCAM_ROOT}/fold${k}" \
    --n-examples -1 \
    > "${LOG_ROOT}/gradcam_cv_fold${k}.log" 2>&1
  echo "=== FOLD $k GRADCAM DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
}

echo "NUM_GPUS=$NUM_GPUS -- batching 5 folds into rounds of $NUM_GPUS"
folds=(0 1 2 3 4)
batch_num=0
for ((i=0; i<${#folds[@]}; i+=NUM_GPUS)); do
  batch_num=$((batch_num + 1))
  batch=("${folds[@]:i:NUM_GPUS}")
  echo "=== BATCH $batch_num: folds ${batch[*]} START $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  gpu=0
  for k in "${batch[@]}"; do
    run_fold "$k" "$gpu" &
    gpu=$((gpu + 1))
  done
  wait
  echo "=== BATCH $batch_num DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
done

echo "ALL_FOLDS_PARALLEL_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
