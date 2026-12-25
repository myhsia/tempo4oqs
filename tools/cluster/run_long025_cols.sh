#!/usr/bin/env bash
# Robust per-column fine long-time A-base_line run (dt=0.025, [0,32]).
# Stages the frozen binary to node-local /tmp (avoid NFS mmap SIGBUS) and
# writes one persistent colK.npz per column so a failed column can be rerun.
set -euo pipefail
work="$(mktemp -d /tmp/tempo-long025-XXXXXX)"
trap 'rm -rf "$work"' EXIT
cp -r "$HOME/oqs-bin/tempo" "$work/tempo"
cp -r "$HOME/oqs-bin/config" "$work/config"
out="$HOME/oqs-data/tempo/A-base_line_dt025_tf32"
mkdir -p "$out/columns"
cd "$work"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pids=()
for k in 0 1 2 3; do
  "$work/tempo/tempo" -prefix A_base_line \
    -config-dir "$work/config" \
    -dt 0.025 -tf 32 -column "$k" \
    -column-out "$out/columns/col${k}.npz" \
    > "$out/columns/col${k}.log" 2>&1 &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do
  wait "$pid" || rc=1
done
exit "$rc"
