#!/usr/bin/env bash
# Audit: CHM dt=0.0125 columns for A-base_line (tf=32) and C-fast_bath (tf=48).
set -euo pipefail
work="$(mktemp -d /tmp/tempo-audit-chm-XXXXXX)"
trap 'rm -rf "$work"' EXIT
cp -r "$HOME/oqs-bin/tempo" "$work/tempo"
cp -r "$HOME/oqs-bin/config" "$work/config"
cd "$work"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pids=()
for spec in A-base_line:32 C-fast_bath:48; do
  name="${spec%%:*}"; tf="${spec##*:}"
  out="$HOME/oqs-data/tempo_audit/chm_dt0125/$name/columns"
  mkdir -p "$out"
  for k in 0 1 2 3; do
    (
      "$work/tempo/tempo" -prefix "$name" -config-dir "$work/config" \
        -case chm -dt 0.0125 -tf "$tf" -column "$k" \
        -column-out "$out/col${k}.npz" > "$out/col${k}.log" 2>&1
    ) &
    pids+=("$!")
  done
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit "$rc"
