#!/bin/bash
# Makes a disk image:  packaging/macos.sh <build dir> <models dir> <output.dmg>
set -euo pipefail
build=$1 models=$2 out=$3 here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
app="$work/dmg/RotoForge.app"
mkdir "$work/dmg"
cp -R "$build/rotoforge.app" "$app"
res="$app/Contents/Resources"
mkdir -p "$res/models" "$work/icon.iconset"
for s in 16 32 128 256 512; do sips -z $s $s "$here/icon.png" --out "$work/icon.iconset/icon_${s}x$s.png" >/dev/null; done
iconutil -c icns "$work/icon.iconset" -o "$res/icon.icns"
cp -R "$models"/. "$res/models/"
cp "$here/THIRD-PARTY.md" "$res/"
ort=$(dirname "$(find "$build/_deps" -path '*osx-arm64*' -name libonnxruntime.1.dylib | head -1)")
"$(brew --prefix qt)/bin/macdeployqt" "$app" -verbose=1 -libpath="$(brew --prefix)/lib" -libpath="$ort"
# Anything that still points at Homebrew would be missing on other computers.
bad=0
while read -r f; do
    if otool -L "$f" 2>/dev/null | tail -n +2 | grep -E "/opt/homebrew|/usr/local|$build"; then echo "^ in $f"; bad=1; fi
done < <(find "$app" -type f \( -name '*.dylib' -o -perm -100 \))
[ $bad = 0 ]
codesign --force --deep --sign - "$app"  # no developer certificate: this only makes the changed files loadable
codesign --verify --deep "$app"
ln -s /Applications "$work/dmg/Applications"
hdiutil create -volname RotoForge -srcfolder "$work/dmg" -format UDZO -ov "$out"
