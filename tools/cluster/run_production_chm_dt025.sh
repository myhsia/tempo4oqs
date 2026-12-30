#!/usr/bin/env bash
# Full-window A-F classical-bath (chm) columns at dt=0.025.
set -euo pipefail
work="$(mktemp -d /tmp/tempo-chm025-XXXXXX)"
trap 'rm -rf "$work"' EXIT
cp -r "$HOME/oqs-bin/tempo" "$work/tempo"
cp -r "$HOME/oqs-bin/config" "$work/config"
cd "$work"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pids=()
for spec in A-base_line:32 B-no_bias:32 C-fast_bath:48 D-slow_bath:32 E-lowT:48 F-highT:16; do
  name="${spec%%:*}"; tf="${spec##*:}"
  out="$HOME/oqs-data/tempo/production_v2/${name}/dt025_chm/columns"
  mkdir -p "$out"
  (
    childpids=()
    for k in 0 1 2 3; do
      "$work/tempo/tempo" -prefix "$name" -config-dir "$work/config" \
        -case chm -dt 0.025 -tf "$tf" -column "$k" \
        -column-out "$out/col${k}.npz" > "$out/col${k}.log" 2>&1 &
      childpids+=("$!")
    done
    rc=0
    for p in "${childpids[@]}"; do wait "$p" || rc=1; done
    exit "$rc"
  ) &
  pids+=("$!")
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit "$rc"
