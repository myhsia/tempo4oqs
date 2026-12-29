#!/usr/bin/env bash
# C-fast_bath and E-lowT dt=0.05 full-window rerun with chi_max=48.
set -euo pipefail
work="$(mktemp -d /tmp/tempo-ce48-XXXXXX)"
trap 'rm -rf "$work"' EXIT
cp -r "$HOME/oqs-bin/tempo" "$work/tempo"
cp -r "$HOME/oqs-bin/config" "$work/config"
cd "$work"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pids=()
for name in C-fast_bath E-lowT; do
  out="$HOME/oqs-data/tempo/production/${name}/dt05_chi48/columns"
  mkdir -p "$out"
  for k in 0 1 2 3; do
    (
      "$work/tempo/tempo" -prefix "$name" -config-dir "$work/config" \
        -dt 0.05 -tf 48 -chi-max 48 -column "$k" \
        -column-out "$out/col${k}.npz" > "$out/col${k}.log" 2>&1
    ) &
    pids+=("$!")
  done
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit "$rc"
