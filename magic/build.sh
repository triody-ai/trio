#!/bin/sh
# Build cesium-magic.app: the shell, the kernel beside it, an icon, signed.
#
#   magic/build.sh                 build/cesium-magic.app
#   magic/build.sh --node PATH     put this Node in the app, so the Mac it runs on needs none
#                                  (a standalone build, as nodejs.org ships; Homebrew's is not one)
#
# Without --node the app uses the Node on the Mac (22.18 or later).  It is signed with the first
# "Apple Development" identity in the keychain when there is one, so that what macOS was asked to
# allow stays allowed from one build to the next; otherwise ad hoc, and macOS asks again each build.
set -eu
cd "$(dirname "$0")"

NODE=""
[ "${1:-}" = "--node" ] && NODE="$2"

APP=build/cesium-magic.app
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources/kernel"

echo "shell"
(cd shell && swift build -c release 2>&1 | tail -1)
cp shell/.build/release/cesium-magic "$APP/Contents/MacOS/"

echo "kernel"
cp -R kernel/src kernel/plugins kernel/package.json kernel/package-lock.json "$APP/Contents/Resources/kernel/"
(cd "$APP/Contents/Resources/kernel" && npm ci --omit=dev --silent)
[ -n "$NODE" ] && cp "$NODE" "$APP/Contents/Resources/node"

echo "icon"
ICONS=$(mktemp -d)
"$APP/Contents/MacOS/cesium-magic" --snapshot "$ICONS"
mkdir "$ICONS/AppIcon.iconset"
for size in 16 32 128 256 512; do
  sips -z $size $size "$ICONS/icon.png" --out "$ICONS/AppIcon.iconset/icon_${size}x${size}.png" >/dev/null
  sips -z $((size * 2)) $((size * 2)) "$ICONS/icon.png" --out "$ICONS/AppIcon.iconset/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns "$ICONS/AppIcon.iconset" -o "$APP/Contents/Resources/AppIcon.icns"
rm -rf "$ICONS"

cp shell/Info.plist "$APP/Contents/Info.plist"

IDENTITY=$(security find-identity -v -p codesigning | sed -n 's/.*"\(Apple Development[^"]*\)".*/\1/p' | head -1)
codesign --force --deep --sign "${IDENTITY:--}" "$APP" 2>&1 | grep -v "replacing existing signature" || true
echo "$APP, signed ${IDENTITY:+as }${IDENTITY:-ad hoc}"
