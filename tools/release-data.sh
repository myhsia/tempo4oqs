#!/usr/bin/env bash
# Package the A-F production scenario data into a public data-* release.
#
#   bash tools/release-data.sh --plan     # validate and print what would be packed
#   bash tools/release-data.sh --pack     # build dist/<tag>/ (zips, SHA256SUMS)
#   bash tools/release-data.sh --release  # build and publish the GitHub release
#   ... [--tag data-YYYYMMDD]
#
# Only the six linear-coupling production scenarios A-base_line ... F-highT
# are packed; G-linear_quad stays excluded until the quadratic-coupling TEMPO
# influence functional exists.  Run --release only on explicit confirmation.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mode="plan"
tag=""
tag_given=false
while [ $# -gt 0 ]; do
  case "$1" in
    --plan)    mode="plan"; shift ;;
    --pack)    mode="pack"; shift ;;
    --release) mode="release"; shift ;;
    --tag)     tag="${2:?--tag needs a name}"; tag_given=true; shift 2 ;;
    -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

scenarios=(A-base_line B-no_bias C-fast_bath D-slow_bath E-lowT F-highT)
out="$root/source/output"
data="$out/data"

repo=""
url="$(git -C "$root" remote get-url origin 2>/dev/null || true)"
if [[ "$url" =~ github\.com[:/]([^/]+/[^/.]+)(\.git)?$ ]]; then
  repo="${BASH_REMATCH[1]}"
fi
[ -n "$repo" ] || { echo "cannot determine repository from origin" >&2; exit 1; }

if [ -r "$HOME/.config/opencode/proxy" ] && [ -z "${NO_PROXY_API:-}" ]; then
  proxy="$(cat "$HOME/.config/opencode/proxy")"
  export https_proxy="$proxy" http_proxy="$proxy"
fi

is_canonical() {
  case "$1" in
    corrmat_tempo.npz|kernel_tempo.npz|kernel_chm_tempo.npz|\
    kernel_qah_tempo.npz|kernel_cah_tempo.npz|\
    kernel_qahstar_tempo.npz|kernel_cahstar_tempo.npz|\
    kernel_compare.json|kernel_compare.txt|quartic_compare.json|\
    kernel_scan.json|kernel_scan.md|\
    tcl_tempo.npz|tcl_chm_tempo.npz|tcl_qah_tempo.npz|tcl_cah_tempo.npz|\
    tcl_qahstar_tempo.npz|tcl_cahstar_tempo.npz)
      return 0 ;;
  esac
  return 1
}

missing=()
declare -a file_lists=()
for s in "${scenarios[@]}"; do
  if [ ! -d "$data/$s" ]; then
    missing+=("$s")
    file_lists+=("")
    continue
  fi
  files=()
  while IFS= read -r f; do
    [ -e "$f" ] || continue
    if is_canonical "$(basename "$f")"; then files+=("$f"); fi
  done < <(find -L "$data/$s" -maxdepth 1 -type f 2>/dev/null | sort)
  if [ ${#files[@]} -eq 0 ]; then
    missing+=("$s (no canonical files)")
  fi
  file_lists+=("$(printf '%s\n' "${files[@]}")")
done
if [ ${#missing[@]} -gt 0 ]; then
  echo "missing production scenarios/data: ${missing[*]}" >&2
  exit 1
fi

if [ -z "$tag" ]; then
  tag="data-$(date +%Y%m%d)"
fi
if [ "$mode" != "plan" ]; then
  if gh release view "$tag" -R "$repo" >/dev/null 2>&1; then
    if $tag_given; then
      echo "release $tag already exists in $repo" >&2; exit 1
    fi
    base="$tag"; n=2
    while gh release view "$tag" -R "$repo" >/dev/null 2>&1; do
      tag="$base-$n"; n=$((n + 1))
    done
  fi
fi

echo "== data release $tag ($repo)"
total=0
for i in "${!scenarios[@]}"; do
  s="${scenarios[$i]}"
  count=0
  if [ -n "${file_lists[$i]}" ]; then
    count="$(printf '%s\n' "${file_lists[$i]}" | grep -c . || true)"
  fi
  bytes=0
  if [ -n "${file_lists[$i]}" ]; then
    while IFS= read -r f; do
      [ -n "$f" ] || continue
      sz="$(wc -c < "$f" | tr -d ' ')"
      bytes=$((bytes + sz))
    done <<< "${file_lists[$i]}"
  fi
  total=$((total + bytes))
  printf '   %-16s %2d files  %6.1f MB\n' "$s" "$count" \
    "$(awk -v b="$bytes" 'BEGIN{print b/1048576}')"
done
printf '   total %.1f MB source data\n' "$(awk -v b="$total" 'BEGIN{print b/1048576}')"
if [ "$mode" = "plan" ]; then exit 0; fi

stage="$root/dist/$tag"
rm -rf "$stage"
mkdir -p "$stage"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
for i in "${!scenarios[@]}"; do
  s="${scenarios[$i]}"
  mkdir -p "$tmp/$s"
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    cp -L "$f" "$tmp/$s/"
  done <<< "${file_lists[$i]}"
  ( cd "$tmp" && zip -q -r -X "$stage/$s.zip" "$s" )
done
if command -v shasum >/dev/null 2>&1; then
  ( cd "$stage"; : > SHA256SUMS; for f in *.zip; do
      [ -f "$f" ] && shasum -a 256 "$f" >> SHA256SUMS; done )
else
  ( cd "$stage"; : > SHA256SUMS; for f in *.zip; do
      [ -f "$f" ] && sha256sum "$f" >> SHA256SUMS; done )
fi
echo "== packed into $stage"
ls -lh "$stage"
if [ "$mode" = "pack" ]; then exit 0; fi

sha="$(git -C "$root" rev-parse HEAD)"
notes="A-F TEMPO production data for \`$sha\`. G-linear_quad is excluded (quadratic coupling pending)."
gh release create "$tag" -R "$repo" --target "$sha" --title "data $tag" --notes "$notes"
gh release upload "$tag" -R "$repo" "$stage"/* --clobber
gh release view "$tag" -R "$repo" --json url,assets --jq '.url, (.assets[].name)' || true
