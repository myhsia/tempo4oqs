#!/usr/bin/env bash
# Full-window A-base_line production columns at dt=0.05 and dt=0.025.
set -euo pipefail
work="$(mktemp -d /tmp/tempo-prodA-XXXXXX)"
trap 'rm -rf "$work"' EXIT
cp -r "$HOME/oqs-bin/tempo" "$work/tempo"
cp -r "$HOME/oqs-bin/config" "$work/config"
cd "$work"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pids=()
for spec in dt05:0.05 dt025:0.025; do
  tag="${spec%%:*}"; dt="${spec##*:}"
  out="$HOME/oqs-data/tempo/production_v2/A-base_line/${tag}/columns"
  mkdir -p "$out"
  for k in 0 1 2 3; do
    (
      "$work/tempo/tempo" -prefix A-base_line -config-dir "$work/config" \
        -dt "$dt" -tf 32 -column "$k" \
        -column-out "$out/col${k}.npz" > "$out/col${k}.log" 2>&1
    ) &
    pids+=("$!")
  done
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit "$rc"
