#!/usr/bin/env bash
# Medium-grid A-base_line run (dt=0.025, [0,8], full history) for convergence.
set -euo pipefail
cd /tmp
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$HOME/oqs-data/tempo/A-base_line_dt025_tf8"
"$HOME/oqs-bin/tempo/tempo" -prefix A-base_line \
  -config-dir "$HOME/oqs-bin/config" \
  -dt 0.025 -tf 8 \
  -outdir "$HOME/oqs-data/tempo/A-base_line_dt025_tf8"
