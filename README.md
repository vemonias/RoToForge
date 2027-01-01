# RotoForge

A desktop rotoscoping application with two workflows over one set of masks:

- **Simple** (AI Magic Mask): click an object, and it is segmented and tracked through the clip.
- **Advanced**: Bezier splines, keyframes, mask operations, groups, and planar, point and shape tracking.

Switching between them (Tab) never changes your work. AI objects and splines live in the same layer list and combine with each other, and an AI mask can be converted to splines.

## Install

The installers hold everything the app needs, the AI model included.

| System | File | First start |
|---|---|---|
| Windows 10 or 11, 64-bit | `RotoForge-…-windows-x64-setup.exe` | Run it. If Windows shows "Windows protected your PC", choose **More info**, then **Run anyway**. Start RotoForge from the Start menu. |
| macOS 15 or newer, Apple silicon | `RotoForge-…-macos-arm64.dmg` | Drag RotoForge to Applications and open it. macOS blocks it once: go to **System Settings, Privacy & Security** and choose **Open Anyway**. |
| Linux, 64-bit, as new as Ubuntu 24.04 | `RotoForge-…-linux-x86_64.AppImage` | `chmod +x RotoForge-*.AppImage`, then `./RotoForge-*.AppImage` |

The warnings appear because the packages are not signed with a paid developer certificate.

**To make them:** run the "Build and test" workflow by hand (Actions, Build and test, Run workflow) and download the `installer-…` files at the bottom of the finished run. Pushing a tag such as `v0.1.0` also puts them in a draft release, or in the release you made for that tag on GitHub, whose text it replaces; first set the same version in `CMakeLists.txt` and write what is new in `CHANGELOG.md`. The release shows that text with install steps below it. Each installer is tried on a clean machine with `rotoforge --self-test result.txt`.

**Updates:** the installed app asks GitHub once a day whether a newer release is published, and installs it when you choose **Update now**. Help, Check for updates does the same by hand; Preferences, General turns the daily look off. Nothing about you or your work is sent. Drafts and pre-releases are not offered. **The repository must be public for this to work.** If the code stays private, publish the releases in a separate public repository and build with `-DROTO_UPDATE_REPO=owner/name`. The download is compared with the checksum GitHub publishes; without signing certificates, whoever can publish releases in that repository decides what users install.

`packaging/THIRD-PARTY.md` lists the software inside. FFmpeg is included with its GPL parts (x264 and x265), which puts conditions on anyone who passes the packages on: the GPL then applies to the whole app, source code included.

## Build

Needs a C++20 compiler, CMake 3.24+, Qt 6.4+, FFmpeg 6+ and OpenCV 4.6+ or 5. CMake downloads ONNX Runtime.

**Ubuntu 24.04**

```bash
sudo apt install build-essential cmake ninja-build pkg-config qt6-base-dev qt6-svg-dev libopencv-dev libavformat-dev libavcodec-dev libavutil-dev libswscale-dev libswresample-dev qt6-multimedia-dev
```
```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build
```
```bash
./build/rotoforge
```

**macOS**

```bash
brew install ninja pkgconf qt ffmpeg@7 opencv
```
```bash
PKG_CONFIG_PATH="$(brew --prefix ffmpeg@7)/lib/pkgconfig" cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build
```

**Windows**: needs Visual Studio 2022, Qt (MSVC build), OpenCV 4, and a shared FFmpeg 7 with pkg-config files. The `windows` job in `.github/workflows/build.yml` lists every step.

ONNX Runtime comes in several builds. Choose with `-DROTO_ORT_FLAVOR=`:

| Flavor | Runs the AI on |
|---|---|
| `cpu` (default) | CPU; also CoreML on macOS |
| `cuda` | NVIDIA through CUDA or TensorRT |
| `directml` | Any DirectX 12 GPU on Windows (NVIDIA, AMD, Intel). The Windows installer uses this one; the Linux installer is `cpu` |

For AMD on Linux, point `-DONNXRUNTIME_ROOT=` at a MIGraphX build of ONNX Runtime.

## Add an AI model

SAM 2.1 does the object recognition. The installers contain the fast `tiny` model at 512. Larger ones are in the app: **Preferences, AI, Get more models**. They come from the release `models` of this repository, which the "AI models" workflow makes when you run it by hand; like updates, that needs a public repository.

For your own build, or a size that is not offered, export a model yourself; Python is not needed afterwards.

```bash
pip install -r tools/requirements.txt
```
```bash
python tools/export_sam2.py --size tiny
```

If Hugging Face is blocked on your network, download Meta's own checkpoint (`https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt`) and add `--checkpoint sam2.1_hiera_tiny.pt`. The small configuration file still comes from huggingface.co.

This writes `models/sam2.1-tiny/` and checks the exported network against the original. Sizes are `tiny`, `small`, `base-plus` and `large`. `--resolution 512` makes a faster, less detailed model; **use it if you have no GPU**. The app looks in `models` next to the program, in the folder it is started from, in its data folder, and in the folder set in Preferences.

Without a model, the app uses a built-in "classic" engine: colour segmentation plus optical flow. It is fast and handles distinct objects, but it does not know what an object is, so expect more corrections.

## Use

1. Drop a video or image sequence on the window.
2. Click the object. Alt+click removes an area. Brush, box and paint tools give more control.
3. Press **T** to track both ways. You can keep editing while it runs.
4. Press **N** to jump to the next frame the app finds suspicious (red marks in the timeline), or go to any frame that looks wrong, and correct it. Nearby frames update outwards from the correction and stop once the result no longer changes.
5. Export with **Ctrl+E**.

| Key | | Key | |
|---|---|---|---|
| Space | Play or pause | T, Ctrl+T, Shift+T | Track both ways, forward, backward |
| Left, Right | Step one frame (Shift: 10) | Alt+Left, Alt+Right | Track one frame |
| , and . | Previous, next keyframe | K, Shift+K | Set, remove keyframe |
| I, Shift+O | In point, out point | Shift+1 to Shift+6 | View mode |
| [ and ] | Brush size | X | Keep or remove |
| Q B R P G | Simple: click, brush, box, paint, pan | V P R E W U G | Advanced: select, pen, rectangle, ellipse, transform, tracker, pan |
| N, Shift+N | Next, previous frame to check | Ctrl+Shift+T | Update waiting frames |

**M** turns sound on or off. All shortcuts, tool keys included, can be changed in Preferences. Ctrl+click on an edge adds a point. Return ends an open spline. To soften only part of an edge, select points and set **Point feather** in the Inspector.

### Finding mistakes

- **Mask check** runs by itself after tracking. It marks frames where the mask flickers, changes size or place suddenly, disappears inside the picture, or where SAM 2 is unsure. It is a hint, not a verdict: a mask can be wrong in ways it does not see.
- **Track, Get a second opinion** compares the selected object with the other engine: SAM 2 masks with the classic engine, or classic masks with SAM 2 if you have a model. It also marks frames where the classic engine is the one that is wrong, for example when something passes in front of the object. These marks are not saved with the project.

### When the footage changes

Right-click a clip and choose **Check for a new render** if the file was overwritten, or **Relink or replace media** for another file of the same size. The app compares every frame that has a mask with the picture that mask was made from, and tracks only the changed ones again. Undo brings the old masks back. A project whose file changed while it was closed marks those frames when you open it; **Track, Update waiting frames** then tracks them.

Masks made before this feature existed hold no picture to compare. Heavily compressed renders (above about CRF 28 in H.264) can make unchanged frames look changed, and a change too faint or small to show in a 40 x 40 copy of the frame is missed.

## How it works

C++20 and Qt 6, so there is one native process and no Python at run time.

| Folder | Role |
|---|---|
| `src/media` | FFmpeg decoding (hardware when available), frame cache and read-ahead, encoding |
| `src/ai` | AI engine thread, and the backends behind one interface: `Sam2` (ONNX Runtime) and `Classic` |
| `src/track` | Planar, point and optical-flow shape tracking |
| `src/mask` | Spline geometry, and rendering layers to a matte |
| `src/project` | Document with undo, project files, autosave and recovery |
| `src/export` | Export pipeline |
| `src/ui` | `App` (controller), OpenGL viewer, timeline, panels |

- Decoding, AI, motion tracking, matte rendering and export each have their own threads. The UI thread only draws.
- The SAM 2 image encoder is the expensive step. Its output is cached in memory and on disk, so corrections and repeated tracks reuse it.
- Mattes are cached by a hash of what produced them, so an edit recomputes only the frames it affects.
- To add another model, implement `SegmentationBackend` in `src/ai/Backend.h`.

## Test

```bash
ctest --test-dir build --output-on-failure
```

The UI tests need a display with OpenGL; `xvfb-run` works. `cmake --build build --target bench` builds a benchmark: `bench clip.mp4 <x> <y>`.

## Measured performance

On a 4-core cloud CPU with **no GPU**; OpenGL was software-rendered too. 1080p H.264 unless noted.

| | |
|---|---|
| Playback with mask overlay | 25 of 25 frames/s |
| Longest UI pause while tracking | 54 ms |
| Decode | about 110 frames/s |
| Classic engine tracking | 10 to 30 frames/s, faster for small objects |
| SAM 2.1 tiny, 512 | 2.5 frames/s (IoU 0.984 on the synthetic test clip, 320 x 192) |
| SAM 2.1 small, 512 | 2.5 frames/s (IoU 0.991) |
| SAM 2.1 large, 512 | 0.7 frames/s (IoU 0.949) |
| SAM 2.1 tiny, 1024 | 0.3 to 0.4 frames/s (IoU 0.995 on the same clip) |
| Edge refinement of one matte | 2 to 20 ms, faster for small objects |
| Export ProRes 4444 with alpha, H.264 | 9 and 40 frames/s (one small object) |
| Export PNG, OpenEXR sequence | 15 and 4 frames/s |
| Save, open a project with 20,000 masks | 2.2 s, 0.6 s |

## Status

Every push is built and tested on Linux, Windows and macOS (`.github/workflows/build.yml`). Those machines have no real GPU or sound card.

Not tested yet, for lack of the hardware:

- AI on a GPU: CUDA, TensorRT, DirectML, CoreML and MIGraphX. The build runs SAM 2 through DirectML, but on a software GPU.
- Video decoding and encoding on a GPU. If the GPU rejects a clip, the app continues on the CPU.
- The speed of mattes rendered with OpenCL (Preferences, Performance; off by default). The result matches the CPU's on a software OpenCL device.
- Sound on Windows and macOS. On Linux it stayed within about 30 ms of the picture on a virtual sound device.

Known limits:

- OpenCL covers AI object mattes and blurs. Spline shapes, point feather and growing or shrinking an edge run on the CPU.
- Several objects are tracked as one batch only with models exported by the current `tools/export_sam2.py`. Export older ones again. On a CPU this is barely faster.
- SAM 2.1 base-plus can select too little from a single click plus a removal click; on the test clip its first selection scored 0.83. A box or a second click fixed it (0.97 to 0.99).

## License

RotoForge is free software under the GNU General Public License, version 3 or any later version; see `LICENSE.md`. The installers also contain software by others, listed in `packaging/THIRD-PARTY.md`.
