#!/usr/bin/env bash
# Fine long-time A-base_line production run (dt=0.025, [0,32], full history).
set -euo pipefail
cd /tmp
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$HOME/oqs-data/tempo/A-base_line_dt025_tf32"
"$HOME/oqs-bin/tempo/tempo" -prefix A-base_line \
  -config-dir "$HOME/oqs-bin/config" \
  -dt 0.025 -tf 32 -nproc 4 \
  -outdir "$HOME/oqs-data/tempo/A-base_line_dt025_tf32"
