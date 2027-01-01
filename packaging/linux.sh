#!/bin/bash
# Makes one AppImage:  packaging/linux.sh <build dir> <models dir> <output file>
set -euo pipefail
build=$(realpath "$1") models=$(realpath "$2") out=$(realpath -m "$3") here=$(dirname "$(realpath "$0")")
work=$(mktemp -d)
mkdir -p "$(dirname "$out")"
trap 'rm -rf "$work"' EXIT
cd "$work"
get() {  # the checksum pins the exact tool
    curl -sSfL --retry 3 -o "$1" "https://github.com/$2" && echo "$3  $1" | sha256sum -c --quiet && chmod +x "$1"
}
get linuxdeploy-x86_64.AppImage linuxdeploy/linuxdeploy/releases/download/1-alpha-20251107-1/linuxdeploy-x86_64.AppImage c20cd71e3a4e3b80c3483cef793cda3f4e990aca14014d23c544ca3ce1270b4d
get linuxdeploy-plugin-qt-x86_64.AppImage linuxdeploy/linuxdeploy-plugin-qt/releases/download/1-alpha-20250213-1/linuxdeploy-plugin-qt-x86_64.AppImage 15106be885c1c48a021198e7e1e9a48ce9d02a86dd0a1848f00bdbf3c1c92724
export APPIMAGE_EXTRACT_AND_RUN=1 QMAKE=${QMAKE:-$(command -v qmake6)} NO_STRIP=1
export EXTRA_PLATFORM_PLUGINS="libqwayland-generic.so;libqwayland-egl.so" EXTRA_QT_MODULES="waylandcompositor"
mkdir -p AppDir/usr/models AppDir/usr/lib
# linuxdeploy leaves this to the system, but not every system has it. It only forwards calls to the system's OpenGL.
cp -L "$(ldconfig -p | awk '/libOpenGL.so.0 .*x86-64/ {print $NF; exit}')" AppDir/usr/lib/
cp -r "$models"/. AppDir/usr/models/
cp "$here/THIRD-PARTY.md" AppDir/usr/
cp "$here/icon.png" rotoforge.png
LDAI_OUTPUT="$out" ./linuxdeploy-x86_64.AppImage --appdir AppDir -e "$build/rotoforge" -d "$here/rotoforge.desktop" -i rotoforge.png --plugin qt --output appimage
