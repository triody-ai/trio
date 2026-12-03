#!/bin/bash
# taco as a Mac app in a disk image: island/build/taco-<version>.dmg, and island/build/taco.app.
#
#   island/scripts/dmg.sh
#       Signed with this Mac's Developer ID when it has one, and ad hoc when it has none.  An ad hoc
#       image opens on the Mac that made it; another Mac's Gatekeeper asks its owner to allow it by
#       hand (System Settings, Privacy & Security, Open Anyway).
#   SIGN="Developer ID Application: …" NOTARY=<notarytool keychain profile> island/scripts/dmg.sh
#       Signed and notarized: what a stranger's Mac opens without a word.
#
# The version is the repository's (core/Cargo.toml).  Nothing here is a picture kept in the
# repository: the icon and the image's background are drawn by taco itself (`taco icon`).
set -euo pipefail
cd "$(dirname "$0")/.."

version=$(sed -n 's/^version = "\(.*\)"/\1/p' ../core/Cargo.toml | head -1)
[ -n "$version" ] || { echo "dmg: no version in core/Cargo.toml" >&2; exit 1; }
build=build
app=$build/taco.app
image=$build/taco-$version.dmg
rm -rf "$build"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"

# For both kinds of Mac.
swift build -c release --arch arm64 --arch x86_64
bin=$(swift build -c release --arch arm64 --arch x86_64 --show-bin-path)
cp "$bin/taco" "$bin/taco-hook" "$app/Contents/MacOS/"
sed "s/@VERSION@/$version/g" App/Info.plist > "$app/Contents/Info.plist"
"$bin/taco" icon "$build/pictures"
iconutil -c icns -o "$app/Contents/Resources/AppIcon.icns" "$build/pictures/AppIcon.iconset"

# An Apple Development identity is never the default: it writes its owner's address into every copy.
sign=${SIGN:-$(security find-identity -v -p codesigning | sed -n 's/.*"\(Developer ID Application[^"]*\)".*/\1/p' | head -1)}
sign=${sign:--}
stamp=--timestamp
[ "$sign" = - ] && stamp=--timestamp=none
codesign --force --options runtime $stamp -s "$sign" "$app/Contents/MacOS/taco-hook"
codesign --force --options runtime $stamp --entitlements App/taco.entitlements -s "$sign" "$app"
codesign --verify --strict "$app"

# The image: taco, the Applications folder to drag it to, and an arrow from one to the other.
stage=$build/stage
mkdir -p "$stage/.background"
cp -R "$app" "$stage/"
ln -s /Applications "$stage/Applications"
tiffutil -cathidpicheck "$build/pictures/disk.png" "$build/pictures/disk@2x.png" -out "$stage/.background/disk.tiff" 2>/dev/null
[ ! -e /Volumes/taco ] || { echo "dmg: /Volumes/taco is in the way: eject it" >&2; exit 1; }
hdiutil create -quiet -volname taco -srcfolder "$stage" -fs HFS+ -format UDRW -ov "$build/rw.dmg"
device=$(hdiutil attach -readwrite -noverify -noautoopen "$build/rw.dmg" 2>/dev/null | awk 'NR==1 {print $1}')
# The Finder lays the window out, when it lets itself be asked; an image it did not lay out is
# still an image, with its two icons where the Finder puts them.
osascript <<'LAYOUT' >/dev/null 2>&1 || echo "dmg: the Finder did not lay the window out (it wants leave to be automated)" >&2
with timeout of 30 seconds
	tell application "Finder"
		tell disk "taco"
			open
			set current view of container window to icon view
			set toolbar visible of container window to false
			set statusbar visible of container window to false
			set the bounds of container window to {200, 120, 800, 528}
			set opts to the icon view options of container window
			set arrangement of opts to not arranged
			set icon size of opts to 112
			set text size of opts to 12
			set background picture of opts to file ".background:disk.tiff"
			set position of item "taco.app" of container window to {160, 172}
			set position of item "Applications" of container window to {440, 172}
			update without registering applications
			delay 1
			close
		end tell
	end tell
end timeout
LAYOUT
rm -rf /Volumes/taco/.fseventsd
sync
hdiutil detach -quiet "$device"
hdiutil convert -quiet "$build/rw.dmg" -format UDZO -imagekey zlib-level=9 -o "$image"
rm -rf "$build/rw.dmg" "$stage"

if [ "$sign" != - ]; then
    codesign --force $stamp -s "$sign" "$image"
fi
if [ -n "${NOTARY:-}" ]; then
    xcrun notarytool submit "$image" --keychain-profile "$NOTARY" --wait
    xcrun stapler staple "$image"
fi

echo "$image  ($(du -h "$image" | cut -f1), signed: $([ "$sign" = - ] && echo "ad hoc" || echo "$sign"), notarized: $([ -n "${NOTARY:-}" ] && echo yes || echo no))"
