#!/usr/bin/env bash
# Build the frozen tempo binary, verify it, and pack the release assets.
#
#   bash tools/build_binary.sh tempo
#
# The interpreter is ${PYTHON:-python}; CI passes the manylinux container's
# python-build-standalone interpreter.  Outputs land in ./dist:
#   tempo/tempo, tempo-<os>-<arch>.tar.gz, .sha256 and .json manifest.
set -euo pipefail

driver="${1:-tempo}"
[ "$driver" = "tempo" ] || { echo "usage: build_binary.sh tempo" >&2; exit 2; }
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
python="${PYTHON:-python}"

case "$(uname -s)" in
  Darwin) os=macos ;;
  Linux)  os=linux ;;
  *) echo "unsupported OS: $(uname -s)" >&2; exit 1 ;;
esac
case "$(uname -m)" in
  arm64|aarch64) arch=arm64 ;;
  x86_64|amd64)  arch=x64 ;;
  *) echo "unsupported architecture: $(uname -m)" >&2; exit 1 ;;
esac
platform="$os-$arch"

build="${TMPDIR:-/tmp}/oqs-build-$driver"
rm -rf "$build" "dist/$driver"
mkdir -p "$build" dist
sha="${OQS_SHA:-$(git -C "$root" rev-parse HEAD 2>/dev/null || echo unknown)}"

excluded="qutip matplotlib PIL lxml tkinter IPython pytest"
excludes=()
for _mod in $excluded; do excludes+=(--exclude-module "$_mod"); done

"$python" - "$build/_buildinfo.json" "$driver" "$sha" "$platform" "$excluded" <<'PY'
import json, platform, subprocess, sys
path, name, sha, plat, excluded = sys.argv[1:6]
freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                        capture_output=True, text=True, check=False)
date = subprocess.run(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"],
                      capture_output=True, text=True, check=False)
with open(path, "w") as f:
    json.dump({"name": name, "sha": sha,
               "built": date.stdout.strip() or "unknown",
               "python": platform.python_version(), "platform": plat,
               "excluded": excluded.split(),
               "packages": sorted(freeze.stdout.split())},
              f, indent=2, sort_keys=True)
PY

entry="$build/tempo_main.py"
cp "$root/source/tempo.py" "$entry"

"$python" -m PyInstaller --noconfirm --clean --onedir --name "$driver" \
  --paths "$root/source/library" \
  --add-data "$build/_buildinfo.json:." \
  "${excludes[@]}" \
  --distpath "$root/dist" --workpath "$build/work" --specpath "$build" \
  "$entry"

echo "== version"
"dist/$driver/$driver" --version | tee "$build/version.txt"
if [ -n "${OQS_SHA:-}" ] && ! grep -q "sha=$OQS_SHA" "$build/version.txt"; then
  echo "build identity mismatch: expected sha=$OQS_SHA" >&2
  exit 1
fi
echo "== verify"
"$python" tools/verify_binary.py "$driver" "dist/$driver/$driver" \
  | tee "$build/verify.txt"

tar -czf "dist/$driver-$platform.tar.gz" -C dist "$driver"
cp "$build/_buildinfo.json" "dist/$driver-$platform.json"
if command -v shasum > /dev/null 2>&1; then
  ( cd dist && shasum -a 256 "$driver-$platform.tar.gz" \
      > "$driver-$platform.tar.gz.sha256" )
else
  ( cd dist && sha256sum "$driver-$platform.tar.gz" \
      > "$driver-$platform.tar.gz.sha256" )
fi
ls -lh "dist/$driver-$platform.tar.gz"
