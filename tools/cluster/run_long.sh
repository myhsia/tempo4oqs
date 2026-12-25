#!/usr/bin/env bash
# Long-time A_base_line production run (dt=0.05, [0,32], full history).
set -euo pipefail
cd /tmp
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$HOME/oqs-data/tempo/A_base_line_dt05_tf32"
"$HOME/oqs-bin/tempo/tempo" -prefix A-base_line \
  -config-dir "$HOME/oqs-bin/config" \
  -dt 0.05 -tf 32 \
  -outdir "$HOME/oqs-data/tempo/A_base_line_dt05_tf32"
