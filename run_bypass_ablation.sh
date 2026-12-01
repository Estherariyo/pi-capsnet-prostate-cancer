#!/bin/bash
# Stochastic-gate-bypass ablation: three sequential 5-fold runs at
# p = 0.3 (primary, run first for early signal), then 0.15, then 0.5.
# Each run is a full train+eval(+dual-pass)+Grad-CAM cycle via
# master_cv_parallel_segfirst_bypass.sh; a failure in one run stops the
# ablation rather than silently continuing on bad state.
set -euo pipefail
cd /workspace/minisegcaps/src
for P in 0.3 0.15 0.5; do
  echo "=== ABLATION RUN P=$P START $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  bash master_cv_parallel_segfirst_bypass.sh "$P"
  echo "=== ABLATION RUN P=$P DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
done
echo "BYPASS_ABLATION_ALL_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
