#!/usr/bin/env bash
# Fine-grid A-base_line run (dt=0.0125, [0,2], full history).
set -euo pipefail
cd /tmp
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$HOME/oqs-data/tempo/A-base_line_dt0125_tf2"
"$HOME/oqs-bin/tempo/tempo" -prefix A-base_line \
  -config-dir "$HOME/oqs-bin/config" \
  -dt 0.0125 -tf 2 \
  -outdir "$HOME/oqs-data/tempo/A-base_line_dt0125_tf2"
