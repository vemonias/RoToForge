# Makes a setup program:  packaging\windows.ps1 <build dir> <models dir> <output folder> <version>
# Run it from a Visual Studio prompt, with Qt, OpenCV and FFmpeg on PATH.
param($Build, $Models, $Out, $Version)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$stage = Join-Path $Build 'package'
Remove-Item -Recurse -Force $stage -ErrorAction Ignore
New-Item -ItemType Directory $stage, (Join-Path $stage 'models') | Out-Null
Copy-Item (Join-Path $Build 'rotoforge.exe'), (Join-Path $Build '*.dll') $stage
Copy-Item -Recurse (Join-Path $Models '*') (Join-Path $stage 'models')
Copy-Item (Join-Path $PSScriptRoot 'THIRD-PARTY.md') $stage
foreach ($f in 'LICENSE.txt', 'ThirdPartyNotices.txt') { Copy-Item (Join-Path $Build "_deps\directml-src\$f") (Join-Path $stage "DirectML-$f") }
windeployqt --release --no-translations --no-compiler-runtime (Join-Path $stage 'rotoforge.exe')
# Qt brings its own smaller FFmpeg under the same file names. The app needs the full one, so copy that over it.
cmake "-DSTAGE=$stage" -P (Join-Path $PSScriptRoot 'windows-dlls.cmake')
Copy-Item (Join-Path $env:VCToolsRedistDir 'x64\Microsoft.VC143.CRT\*.dll') $stage
$iscc = 'C:\Program Files (x86)\Inno Setup 6\ISCC.exe'
if (-not (Test-Path $iscc)) { choco install innosetup -y --no-progress }
& $iscc /Qp "/DStage=$((Resolve-Path $stage).Path)" "/DVersion=$Version" "/O$Out" (Join-Path $PSScriptRoot 'windows.iss')
