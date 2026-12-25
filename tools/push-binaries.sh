#!/usr/bin/env bash
# Push the published linux-x64 tempo bundle and configs to the HPC cluster.
#
#   bash tools/push-binaries.sh tempo [git-ref]
#
# Fetches the linux-x64 asset if ./dist does not hold it, uploads it with
# source/config, extracts it in ~/oqs-bin/tempo-bin, runs --version and the
# numeric verifier.  Manual only; it spends one OATH code and is never run by CI.
set -euo pipefail
driver="${1:-tempo}"
[ "$driver" = "tempo" ] || { echo "usage: push-binaries.sh tempo [git-ref]" >&2; exit 2; }
ref="${2:-HEAD}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
asset="$driver-linux-x64"
if [ ! -f "dist/$asset.tar.gz" ]; then
  bash tools/fetch-binaries.sh "$driver" -p linux-x64 "$ref"
fi
sha="$(git rev-parse "$ref")"
echo "== $asset @ ${sha:0:7}"

remote_dir="~/oqs-bin/tempo"
oathpass "bash -lc \"mkdir -p $remote_dir && rm -rf $remote_dir/config\"" > /dev/null
oathpass scp "dist/$asset.tar.gz" ":oqs-bin/tempo-bin.tar.gz" > /dev/null
oathpass scp -r source/config ":$remote_dir/config" > /dev/null
oathpass scp tools/verify_binary.py ":oqs-bin/verify_binary.py" > /dev/null
echo "   uploaded (bundle, configs, verifier)"

remote="cd ~/oqs-bin && rm -rf tempo && \
for i in 1 2 3; do tar -xzf tempo-bin.tar.gz && break; echo extract-retry; sleep 5; done; \
test -x ./tempo/tempo && ./tempo/tempo --version | head -1 && \
python3 ~/oqs-bin/verify_binary.py tempo ~/oqs-bin/tempo/tempo"
oathpass "bash -lc \"$remote\""
oathpass close
echo "== $driver on the cluster: ~/oqs-bin/tempo/tempo (configs in $remote_dir/config)"
