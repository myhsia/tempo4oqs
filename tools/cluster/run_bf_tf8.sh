#!/usr/bin/env bash
# Validate the linear-coupling scenarios B-F on [0,8] at dt=0.025.
set -euo pipefail
cd /tmp
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for p in B-no_bias C-fast_bath D-slow_bath E-lowT F-highT; do
  out="$HOME/oqs-data/tempo/${p}_dt025_tf8"
  mkdir -p "$out"
  "$HOME/oqs-bin/tempo/tempo" -prefix "$p" \
    -config-dir "$HOME/oqs-bin/config" \
    -dt 0.025 -tf 8 -nproc 4 \
    -outdir "$out"
done
