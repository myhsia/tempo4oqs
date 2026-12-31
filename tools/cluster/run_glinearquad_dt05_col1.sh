#!/usr/bin/env bash
set -euo pipefail
work="$(mktemp -d /tmp/tempo-glq05c1-XXXXXX)"
trap 'rm -rf "$work"' EXIT
cp -r "$HOME/oqs-bin/tempo" "$work/tempo"
cp -r "$HOME/oqs-bin/config" "$work/config"
cd "$work"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out="$HOME/oqs-data/tempo_g4/dt05/columns"; mkdir -p "$out"
"$work/tempo/tempo" -prefix G-linear_quad -config-dir "$work/config" -case qhm -dt 0.05 -tf 36 -memory 48 -chi-max 32 -column 1 -column-out "$out/col1.npz" > "$out/col1.log" 2>&1
