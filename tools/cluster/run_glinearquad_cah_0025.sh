#!/usr/bin/env bash
set -euo pipefail
work="$(mktemp -d /tmp/tempo-glq-cah_0025-XXXXXX)"
trap 'rm -rf "$work"' EXIT
cp -r "$HOME/oqs-bin/tempo" "$work/tempo"
cp -r "$HOME/oqs-bin/config" "$work/config"
cd "$work"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out="$HOME/oqs-data/tempo_g5/cah_0025/columns"; mkdir -p "$out"
pids=()
for k in 0 1 2 3; do
  ("$work/tempo/tempo" -prefix G-linear_quad -config-dir "$work/config" -case cah -dt 0.025 -tf 36 -memory 96 -chi-max 32 -column "$k" -column-out "$out/col${k}.npz" > "$out/col${k}.log" 2>&1) &
  pids+=("$!")
done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done; exit "$rc"
