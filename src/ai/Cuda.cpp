// The Windows app is built with the DirectML version of ONNX Runtime. The CUDA version is another
// onnxruntime.dll, which the user can download. A process can use only one, so it is chosen at the start:
// the app loads the library at its first use, and Windows then takes the one that is loaded already.
#include "ai/Backend.h"
#ifdef ROTO_DIRECTML
#include <QDir>
#include <windows.h>
#endif

namespace roto {
#ifdef ROTO_DIRECTML
static bool g_cuda = false;
bool useCuda(const QString& dir) {
    if (g_cuda || GetModuleHandleW(L"onnxruntime.dll")) return g_cuda;
    SetDllDirectoryW(QDir::toNativeSeparators(dir).toStdWString().c_str());  // cuDNN looks for its parts by name only
    g_cuda = LoadLibraryW(QDir::toNativeSeparators(dir + "/onnxruntime.dll").toStdWString().c_str());
    if (!g_cuda) SetDllDirectoryW(nullptr);
    return g_cuda;
}
bool usingCuda() { return g_cuda; }
#else
bool useCuda(const QString&) { return false; }
bool usingCuda() { return false; }
#endif
}  // namespace roto
