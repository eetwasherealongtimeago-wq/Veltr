#!/bin/sh
# Veltr installer for macOS.
#
#   curl -fsSL https://github.com/eetwasherealongtimeago-wq/Veltr/releases/latest/download/install.sh | sh
#
# What it does, and why no security setting is changed:
#   1. Downloads the Veltr build for this Mac (Apple Silicon or Intel) from the
#      project's GitHub releases with curl, plus the release's SHA256SUMS.txt.
#   2. Checks the download against that checksum and stops if it differs.
#   3. Unpacks it with ditto and signs it ad hoc on this Mac (codesign -s -).
#      Apple Silicon needs a signature to run any app; an ad-hoc one needs no
#      Apple Developer account. Files fetched by curl are not quarantined, so
#      Gatekeeper has nothing to block: no "Open Anyway", no spctl changes,
#      and Gatekeeper stays on for everything else.
#   4. Installs to ~/Applications/Veltr.app (no administrator password) and keeps
#      the previous copy until the new one has passed its start-up check.
# Settings and logs live in ~/Library/Application Support/Veltr, caches in ~/Library/Caches/Veltr;
# they are kept unless you uninstall with --purge. Projects are never touched.
#
# Options (after `sh -s --` when piping):  --version 1.2.3   --beta   --uninstall [--purge]
set -eu

REPO="${VELTR_REPO:-eetwasherealongtimeago-wq/Veltr}"
DEST_DIR="${VELTR_INSTALL_DIR:-$HOME/Applications}"
APP="$DEST_DIR/Veltr.app"
VERSION=""
CHANNEL="stable"
UNINSTALL=""
PURGE=""
DATA_DIR="$HOME/Library/Application Support/Veltr"
CACHE_DIR="$HOME/Library/Caches/Veltr"

say() { printf '%s\n' "$*"; }
fail() { printf 'Veltr install failed: %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --version) VERSION="${2#v}"; shift 2 ;;
    --beta) CHANNEL="beta"; shift ;;
    --uninstall) UNINSTALL=1; shift ;;
    --purge) PURGE=1; shift ;;
    -h|--help) sed -n '2,23p' "$0" 2>/dev/null || true; exit 0 ;;
    *) fail "unknown option $1" ;;
  esac
done

[ "$(uname -s)" = "Darwin" ] || fail "this script is for macOS. On Windows, use install.ps1."

if [ -n "$UNINSTALL" ]; then
  if pgrep -f "$APP/Contents/MacOS/" >/dev/null 2>&1; then fail "Veltr is running. Quit it, then run this again."; fi
  if [ -d "$APP" ]; then rm -rf "$APP"; say "Removed $APP."; else say "Veltr is not installed in $DEST_DIR."; fi
  rm -rf "$DATA_DIR/previous"
  if [ -n "$PURGE" ]; then
    rm -rf "$DATA_DIR" "$CACHE_DIR"; say "Deleted Veltr's settings, caches and logs."
  else
    say "Settings and logs in $DATA_DIR were kept. Add --purge to delete them too."
  fi
  say "Your projects were not touched."
  exit 0
fi
case "$(uname -m)" in
  arm64) ARCH="arm64" ;;
  x86_64)
    # An Intel shell under Rosetta on Apple Silicon still gets the native build.
    if [ "$(sysctl -in hw.optional.arm64 2>/dev/null || echo 0)" = "1" ]; then ARCH="arm64"; else ARCH="x64"; fi ;;
  *) fail "unsupported processor $(uname -m)" ;;
esac
OSV="$(sw_vers -productVersion)"
# macOS 12.3 or later (the oldest version every part of Veltr.app is built for)
[ "$(printf '%s\n' "$OSV" | awk -F. '{ printf "%d", ($1 * 100) + $2 }')" -ge 1203 ] || fail "Veltr needs macOS 12.3 or later (this Mac has $OSV). Software Update offers it free on every Mac that runs macOS 12."

TMP="$(mktemp -d "${TMPDIR:-/tmp}/veltr-install.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT INT TERM

if [ -n "${VELTR_ZIP:-}" ]; then
  # Local build (used by CI and build-install.sh): install this zip, checksum given by VELTR_ZIP_SHA256 if any.
  ZIP="$VELTR_ZIP"
  EXPECTED="${VELTR_ZIP_SHA256:-}"
  VERSION="${VERSION:-local}"
else
  API="https://api.github.com/repos/$REPO/releases"
  if [ -n "$VERSION" ]; then
    URL="$API/tags/v$VERSION"
  elif [ "$CHANNEL" = "beta" ]; then
    URL="$API?per_page=1"
  else
    URL="$API/latest"
  fi
  say "Finding the Veltr release…"
  curl -fsSL -H 'Accept: application/vnd.github+json' "$URL" -o "$TMP/release.json" || fail "couldn't find a release on github.com/$REPO"
  TAG="$(sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$TMP/release.json" | head -n 1)"
  [ -n "$TAG" ] || fail "no release found"
  VERSION="${TAG#v}"
  NAME="Veltr-$VERSION-mac-$ARCH.zip"
  BASE="https://github.com/$REPO/releases/download/$TAG"
  say "Downloading Veltr $VERSION for $( [ "$ARCH" = arm64 ] && echo 'Apple Silicon' || echo 'Intel' )…"
  curl -fL --progress-bar "$BASE/$NAME" -o "$TMP/$NAME" || fail "this release has no $NAME"
  curl -fsSL "$BASE/SHA256SUMS.txt" -o "$TMP/SHA256SUMS.txt" || fail "this release has no SHA256SUMS.txt, so it can't be verified"
  EXPECTED="$(awk -v n="$NAME" '$2 == n || $2 == "*"n { print $1 }' "$TMP/SHA256SUMS.txt")"
  [ -n "$EXPECTED" ] || fail "SHA256SUMS.txt has no entry for $NAME"
  ZIP="$TMP/$NAME"
fi

if [ -n "$EXPECTED" ]; then
  ACTUAL="$(shasum -a 256 "$ZIP" | awk '{ print $1 }')"
  [ "$ACTUAL" = "$EXPECTED" ] || fail "checksum mismatch (expected $EXPECTED, got $ACTUAL). Nothing was installed."
  say "Checksum verified."
fi

ditto -x -k "$ZIP" "$TMP/unpacked" || fail "couldn't unpack the download"
NEW="$(find "$TMP/unpacked" -maxdepth 1 -name '*.app' | head -n 1)"
[ -n "$NEW" ] || fail "the download contains no app"
# Strip any quarantine flag on this one app only (curl adds none; this covers a copied zip).
xattr -dr com.apple.quarantine "$NEW" 2>/dev/null || true
codesign --force --deep --sign - "$NEW" >/dev/null 2>&1 || fail "couldn't sign the app ad hoc"
codesign --verify --deep --strict "$NEW" || fail "the app's signature didn't verify"
[ "$VERSION" = local ] && VERSION=$(/usr/libexec/PlistBuddy -c "Print :CFBundleShortVersionString" "$NEW/Contents/Info.plist" 2>/dev/null || echo local)

mkdir -p "$DEST_DIR"
if pgrep -f "$APP/Contents/MacOS/" >/dev/null 2>&1; then
  say "Quitting the running copy of Veltr…"
  osascript -e 'tell application id "app.veltr.workstation" to quit' >/dev/null 2>&1 || true
  i=0; while pgrep -f "$APP/Contents/MacOS/" >/dev/null 2>&1 && [ $i -lt 30 ]; do sleep 1; i=$((i+1)); done
  pkill -f "$APP/Contents/MacOS/" 2>/dev/null || true
fi
if [ -d "$APP" ]; then
  rm -rf "$APP.previous"
  mv "$APP" "$APP.previous"
fi
if ! mv "$NEW" "$APP"; then
  [ -d "$APP.previous" ] && mv "$APP.previous" "$APP"
  fail "couldn't place Veltr in $DEST_DIR"
fi

# Make sure the installed copy starts before discarding the old one.
say "Checking that Veltr starts…"
if "$APP/Contents/MacOS/veltr-cli" --self-test >"$TMP/selftest.json" 2>"$TMP/selftest.err"; then
  rm -rf "$APP.previous"
else
  if [ -d "$APP.previous" ]; then
    rm -rf "$APP"; mv "$APP.previous" "$APP"
    fail "Veltr $VERSION didn't pass its start-up check, so the copy you had was put back. Details: $(cat "$TMP/selftest.json" "$TMP/selftest.err" 2>/dev/null | tr -d '\n' | cut -c1-600)"
  fi
  say "Warning: Veltr's start-up check reported a problem:"; cat "$TMP/selftest.json" "$TMP/selftest.err" 2>/dev/null || true
fi

say ""
say "Veltr $VERSION is installed in $APP"
say "Open it from Launchpad or Spotlight, or run: open \"$APP\""
say "To update later, use Settings, Updates inside Veltr, or run this command again."
[ -n "${VELTR_NO_OPEN:-}" ] || open "$APP"
