#!/bin/bash
# Prints the text of a release:  packaging/release-notes.sh <tag> <owner/name>
# It is the version's section of CHANGELOG.md, then how to install. The app shows only what comes before "## Install".
set -euo pipefail
v=${1#v} url=https://github.com/$2/releases/download/$1/RotoForge-${1#v}
new=$(awk -v h="## $v" '{ sub(/\r$/, "") } /^## / { on = ($0 == h); next } on' "$(dirname "$0")/../CHANGELOG.md")
[ -n "${new//[[:space:]]/}" ] || { echo "CHANGELOG.md has no text under \"## $v\"" >&2; exit 1; }
cat <<EOF
$new

## Install

| System | Download | First start |
|---|---|---|
| Windows 10 or 11, 64-bit | [Setup program]($url-windows-x64-setup.exe) | Run it. If Windows shows "Windows protected your PC", choose **More info**, then **Run anyway**. |
| macOS 15 or newer, Apple silicon | [Disk image]($url-macos-arm64.dmg) | Drag RotoForge to Applications and open it. macOS blocks it once: go to **System Settings, Privacy & Security** and choose **Open Anyway**. |
| Linux, 64-bit, as new as Ubuntu 24.04 | [AppImage]($url-linux-x86_64.AppImage) | Run \`chmod +x RotoForge-*.AppImage\`, then \`./RotoForge-*.AppImage\`. |

The warnings appear because the packages are not signed with a paid developer certificate. Download RotoForge only from this page. Everything the app needs is included, the AI model too.

Already installed? Choose **Help, Check for updates** in the app.

RotoForge is free software under the GPL, version 3 or later. The source code of this version is attached below.
EOF
