# Software inside the RotoForge packages

| Part | License | Source |
|---|---|---|
| Qt 6 | LGPL 3 | https://code.qt.io |
| FFmpeg, built with GPL parts | GPL 2 or later, GPL 3 | https://ffmpeg.org |
| x264, x265 (video encoders used by FFmpeg) | GPL 2 or later | https://www.videolan.org, https://bitbucket.org/multicoreware/x265_git |
| OpenCV | Apache 2.0 | https://github.com/opencv/opencv |
| ONNX Runtime | MIT | https://github.com/microsoft/onnxruntime |
| DirectML (Windows only) | Microsoft software license, in `DirectML-LICENSE.txt`; not open source | https://www.nuget.org/packages/Microsoft.AI.DirectML |
| SAM 2.1 tiny model, converted to ONNX | Apache 2.0, Copyright Meta Platforms, Inc. and affiliates | https://github.com/facebookresearch/sam2 |

The Windows app can also download ONNX Runtime for CUDA and the NVIDIA libraries cuBLAS and cuDNN. They are not in the package: they come from nuget.org and pypi.org when the user asks for them, under the licenses of Microsoft (MIT) and NVIDIA (not open source).

These parts bring smaller libraries of their own, unchanged from Ubuntu (Linux), Homebrew (macOS) and conda-forge (Windows). Those projects publish the source and license of each.
