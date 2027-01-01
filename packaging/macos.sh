#!/bin/bash
# Makes a disk image:  packaging/macos.sh <build dir> <models dir> <output.dmg>
set -euo pipefail
build=$1 models=$2 out=$3 here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
app="$work/dmg/RotoForge.app"
mkdir -p "$work/dmg" "$(dirname "$out")"
cp -R "$build/rotoforge.app" "$app"
res="$app/Contents/Resources"
mkdir -p "$res/models" "$work/icon.iconset"
for s in 16 32 128 256 512; do sips -z $s $s "$here/icon.png" --out "$work/icon.iconset/icon_${s}x$s.png" >/dev/null; done
iconutil -c icns "$work/icon.iconset" -o "$res/icon.icns"
cp -R "$models"/. "$res/models/"
cp "$here/THIRD-PARTY.md" "$res/"
ort=$(dirname "$(find "$build/_deps" -path '*osx-arm64*' -name libonnxruntime.1.dylib | head -1)")
[ "$ort" != . ] || { echo "ONNX Runtime for Apple silicon is not in $build/_deps" >&2; exit 1; }
"$(brew --prefix qt)/bin/macdeployqt" "$app" -verbose=1 -libpath="$(brew --prefix)/lib" -libpath="$ort"
# Homebrew's Qt brings every plugin it has; these two need Qt modules that the app does not use.
rm -f "$app"/Contents/PlugIns/imageformats/libqpdf.dylib "$app"/Contents/PlugIns/platforminputcontexts/libqtvirtualkeyboardplugin.dylib
# Anything that still points at Homebrew would be missing on other computers. A library's own name does not count.
bad=0
while read -r f; do
    own=$(otool -D "$f" 2>/dev/null | tail -n +2)
    while read -r need _; do
        [ "$need" = "$own" ] && continue
        case $need in
            /opt/homebrew/* | /usr/local/* | "$build"/*) echo "$f needs $need"; bad=1 ;;
            @rpath/* | @executable_path/* | @loader_path/*) [ -n "$(find "$app" -name "$(basename "$need")" | head -1)" ] || { echo "$f needs $need, which is not in the app"; bad=1; } ;;
        esac
    done < <(otool -L "$f" 2>/dev/null | tail -n +2)
done < <(find "$app" -type f \( -name '*.dylib' -o -perm -100 \))
[ $bad = 0 ]
codesign --force --deep --sign - "$app"  # no developer certificate: this only makes the changed files loadable
codesign --verify --deep "$app"
ln -s /Applications "$work/dmg/Applications"
hdiutil create -volname RotoForge -srcfolder "$work/dmg" -format UDZO -ov "$out"
