#!/bin/sh
# Builds Veltr from its source code on this Mac and installs it, without waiting for a release.
#
#   curl -fsSL https://raw.githubusercontent.com/eetwasherealongtimeago-wq/Veltr/HEAD/scripts/build-install.sh | sh
#
# No Xcode, administrator password or Apple account needed. Into ~/Library/Caches/Veltr/build it
# downloads the source (the default branch unless --ref is given) and uv from its GitHub releases
# (checked against the published SHA-256), which provides Python 3.12 if this Mac has none. It installs
# Veltr's Python packages and PyInstaller, builds Veltr.app for this Mac and installs it with
# install.sh, which signs it ad hoc, puts it in ~/Applications and runs its start-up check. The web
# UI is rebuilt when Node.js 20 or later is installed; otherwise the build committed with the source
# is used. Allow 5 to 15 minutes and about 3 GB of free space; the build folder is deleted afterwards
# (uv and Python are kept for next time).
#
# Options (after `sh -s --` when piping):
#   --ref <branch, tag or commit>   build that instead of the default branch
#   --keep                          keep the build folder
# Run it from a checkout (sh scripts/build-install.sh) to build that checkout instead.
set -eu

main() {
  REPO="${VELTR_REPO:-eetwasherealongtimeago-wq/Veltr}"
  REF="${VELTR_REF:-HEAD}"
  WORK="${VELTR_BUILD_DIR:-$HOME/Library/Caches/Veltr/build}"
  KEEP=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --ref) REF="$2"; shift 2 ;;
      --keep) KEEP=1; shift ;;
      -h|--help) sed -n '2,20p' "$0" 2>/dev/null || true; exit 0 ;;
      *) fail "unknown option $1" ;;
    esac
  done

  [ "$(uname -s)" = "Darwin" ] || fail "this script is for macOS. On Windows, use build-install.ps1."
  case "$(uname -m)" in
    arm64) UV_ARCH=aarch64 ;;
    x86_64) if [ "$(sysctl -in hw.optional.arm64 2>/dev/null || echo 0)" = "1" ]; then UV_ARCH=aarch64; else UV_ARCH=x86_64; fi ;;
    *) fail "unsupported processor $(uname -m)" ;;
  esac
  [ "$(sw_vers -productVersion | awk -F. '{ printf "%d", ($1 * 100) + $2 }')" -ge 1203 ] || fail "Veltr needs macOS 12.3 or later."
  mkdir -p "$WORK"

  # Source: this checkout when run from one, otherwise a fresh download.
  SRC=""
  DOWNLOADED=""
  if [ -n "${VELTR_SOURCE:-}" ]; then
    SRC="$VELTR_SOURCE"
  else
    case "$0" in
      build-install.sh | */build-install.sh)
        d="$(cd "$(dirname "$0")/.." && pwd)"
        if grep -q '^name = "veltr"' "$d/pyproject.toml" 2>/dev/null; then SRC="$d"; fi ;;
    esac
  fi
  if [ -z "$SRC" ]; then
    SRC="$WORK/src"
    DOWNLOADED=1
    say "Downloading the Veltr source ($REF)…"
    rm -rf "$SRC" && mkdir -p "$SRC"
    curl -fL --progress-bar "https://github.com/$REPO/archive/$REF.tar.gz" -o "$WORK/source.tar.gz" || fail "couldn't download the source for $REF from github.com/$REPO"
    tar -xzf "$WORK/source.tar.gz" -C "$SRC" --strip-components 1 || fail "couldn't unpack the source"
    rm -f "$WORK/source.tar.gz"
  fi
  say "Building from $SRC"

  # uv: installs Python and the packages, only for building.
  UV="$WORK/uv/uv"
  if [ ! -x "$UV" ]; then
    say "Downloading uv, used only to build Veltr…"
    name="uv-$UV_ARCH-apple-darwin.tar.gz"
    base="https://github.com/astral-sh/uv/releases/latest/download"
    curl -fL --progress-bar "$base/$name" -o "$WORK/$name" || fail "couldn't download $name"
    curl -fsSL "$base/$name.sha256" -o "$WORK/$name.sha256" || fail "couldn't download the checksum of $name"
    [ "$(shasum -a 256 "$WORK/$name" | awk '{ print $1 }')" = "$(awk '{ print $1; exit }' "$WORK/$name.sha256")" ] \
      || { rm -f "$WORK/$name"; fail "uv checksum mismatch. Nothing was installed; run this again."; }
    rm -rf "$WORK/uv" && mkdir -p "$WORK/uv"
    tar -xzf "$WORK/$name" -C "$WORK/uv" --strip-components 1 || fail "couldn't unpack uv"
    rm -f "$WORK/$name" "$WORK/$name.sha256"
  fi
  export UV_PYTHON_INSTALL_DIR="$WORK/python" UV_CACHE_DIR="$WORK/uv-cache"
  # uv's own Python and wheels for macOS 12.3, the oldest version Veltr.app supports
  export UV_PYTHON_PREFERENCE=only-managed MACOSX_DEPLOYMENT_TARGET=12.3
  VENV="$WORK/venv"
  say "Preparing Python 3.12 and Veltr's packages…"
  rm -rf "$VENV"
  "$UV" venv --quiet --python 3.12 "$VENV" </dev/null || fail "couldn't set up Python 3.12 (see above)"
  (cd "$SRC" && "$UV" pip install --quiet --python "$VENV/bin/python" --python-platform "$UV_ARCH-apple-darwin" ".[all]" pyinstaller certifi </dev/null) || fail "installing the Python packages failed (see above)"

  # Node.js 20 or later rebuilds the web UI; without it, the committed build is used.
  FRONT="--skip-frontend"
  if command -v npm >/dev/null 2>&1 && [ "$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0)" -ge 20 ]; then FRONT=""; fi

  say "Building…"
  (cd "$SRC" && "$VENV/bin/python" packaging/build.py $FRONT </dev/null) || fail "the build failed (see above)"
  zip="$(find "$SRC/dist" -maxdepth 1 -name 'Veltr-*-mac-*.zip' 2>/dev/null | head -n 1)"
  [ -n "$zip" ] || fail "the build made no zip in $SRC/dist"

  say "Installing…"
  VELTR_ZIP="$zip" sh "$SRC/install.sh" </dev/null || fail "install.sh failed (see above)"

  if [ -z "$KEEP" ]; then
    rm -rf "$VENV" "$UV_CACHE_DIR"
    if [ -n "$DOWNLOADED" ]; then rm -rf "$SRC"; else rm -rf "$SRC/build/pyinstaller"; fi
  fi
}

say() { printf '%s\n' "$*"; }
fail() { printf 'Veltr build failed: %s\n' "$*" >&2; exit 1; }

# Everything runs inside main so that, when piped into sh, the whole script is read before any of it runs.
main "$@"
