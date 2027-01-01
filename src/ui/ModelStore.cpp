#include "ui/ModelStore.h"
#include <QDir>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QRegularExpression>
#include <QStorageInfo>
#include <algorithm>

namespace roto {
ModelStore::ModelStore(const QUrl& url, const QString& folder, QObject* parent) : QObject(parent), m_url(url), m_folder(folder) {
    connect(&m_get, &Download::failed, this, &ModelStore::failed);
    connect(&m_get, &Download::progress, this, [this](qint64 done, qint64) { emit progress(m_done + done, m_current.size); });
    connect(&m_get, &Download::saved, this, [this](QString path) {
        const File& f = m_current.files[m_file];
        if (f.unpack.isEmpty()) return fileDone();
#if defined(Q_OS_WIN)
        const QString tar = qEnvironmentVariable("SystemRoot") + "/System32/tar.exe";  // opens zip files too
#elif defined(Q_OS_MACOS)
        const QString tar = "/usr/bin/tar";
#else
        const QString tar = "bsdtar";
#endif
        m_unpack.start(tar, QStringList{"-xf", path, "-C", partial(), "--strip-components", QString::number(f.strip)} + f.unpack);
    });
    connect(&m_unpack, &QProcess::finished, this, [this](int code, QProcess::ExitStatus status) {
        const QString name = m_current.files[m_file].name;
        if (code || status != QProcess::NormalExit) return emit failed("Could not unpack " + name + ": " + QString::fromLocal8Bit(m_unpack.readAllStandardError()).trimmed());
        QFile::remove(partial() + "/" + name);
        fileDone();
    });
    connect(&m_unpack, &QProcess::errorOccurred, this, [this](QProcess::ProcessError e) { if (e == QProcess::FailedToStart) emit failed("Could not unpack the download: " + m_unpack.errorString()); });
    connect(&m_get, &Download::fetched, this, [this](const QByteArray& text) {
        static const QRegularExpression pattern("^(sam2[a-z0-9.-]*)--([a-z_]+\\.(?:onnx|json))$");
        m_models.clear();
        for (const QJsonValue a : QJsonDocument::fromJson(text).object()["assets"].toArray()) {
            const auto m = pattern.match(a["name"].toString());
            const QString id = m.captured(1), digest = a["digest"].toString();
            if (!m.hasMatch() || !digest.startsWith("sha256:")) continue;
            auto it = std::find_if(m_models.begin(), m_models.end(), [&](auto& x) { return x.id == id; });
            if (it == m_models.end()) {
                QStringList words = id.split('-', Qt::SkipEmptyParts);
                for (auto& w : words) w[0] = w[0].toUpper();
                it = m_models.insert(m_models.end(), Model{id, words.join(' ').replace("Sam2", "SAM 2"), 0, {}});
            }
            it->files.push_back({m.captured(2), digest.mid(7).toLower(), QUrl(a["browser_download_url"].toString()), qint64(a["size"].toDouble())});
            it->size += it->files.last().size;
        }
        // Skip one whose upload is not finished.
        m_models.removeIf([](const Model& m) { return m.files.size() != 6 || std::none_of(m.files.begin(), m.files.end(), [](auto& f) { return f.name == "model.json"; }); });
        std::sort(m_models.begin(), m_models.end(), [](auto& a, auto& b) { return a.size < b.size; });
        if (m_models.isEmpty()) return emit failed("No models have been published yet.");
        emit listed();
    });
}
QUrl ModelStore::defaultUrl() { return QUrl("https://api.github.com/repos/" ROTO_UPDATE_REPO "/releases/tags/models"); }
ModelStore::ModelStore(const QVector<Model>& fixed, const QString& folder, QObject* parent) : ModelStore(QUrl(), folder, parent) { m_models = fixed; }
ModelStore::Model ModelStore::cuda() {
    const QString pypi = "https://files.pythonhosted.org/packages/", native = "runtimes/win-x64/native/onnxruntime";
    return {"cuda13", "NVIDIA CUDA 13", 946390940, {
        {"onnxruntime.zip", "485c1af4e5719d7336c2f1cdf6d3342a3fcec88d3bad9621e33a283fff77c4c7",
         QUrl("https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.windows/1.32.0/microsoft.ml.onnxruntime.gpu.windows.1.32.0.nupkg"), 155209053,
         {native + ".dll", native + "_providers_shared.dll", native + "_providers_cuda.dll"}, 3},
        {"cublas.zip", "d588500dea1bbb55139862456cfb9d869c984ffd408a28f04351a47f19eec3b0",
         QUrl(pypi + "a9/c8/1cffcc871945b15f841dc38b0667cc9c47581e355765f6a334e5718bdf5f/nvidia_cublas-13.11.0.59-py3-none-win_amd64.whl"), 382714188,
         {"nvidia/cu13/bin/x86_64/cublas*.dll"}, 4},
        {"cudnn.zip", "62d58751d449331dd064c94935a8c89b39c8812b27c10b793e1c457f7a87b0c5",
         QUrl(pypi + "72/1f/be49a32a69014d8fb1d11542928deb9bb23c187c8164a3b4d091d33986a4/nvidia_cudnn_cu13-9.29.0.40-py3-none-win_amd64.whl"), 408467699,
         {"nvidia/cudnn/bin/*.dll"}, 3}}};
}
void ModelStore::fileDone() {
    m_done += m_current.files[m_file++].size;
    next();
}
void ModelStore::list() {
    if (m_url.isEmpty()) return emit listed();
    m_get.fetch(m_url, "No models have been published yet.");
}
bool ModelStore::isInstalled(const Model& m) const { return QFileInfo(pathOf(m)).isDir(); }
void ModelStore::cancel() {
    m_get.cancel();
    if (m_unpack.state() != QProcess::NotRunning) {
        const QSignalBlocker quiet(m_unpack);
        m_unpack.kill();
        m_unpack.waitForFinished();
    }
    QDir(partial()).removeRecursively();
}
void ModelStore::remove(const Model& m) {
    const QString old = partial() + "-old";  // moved first, so that it is never there in part
    QDir(old).removeRecursively();
    if (!QDir().rename(pathOf(m), old)) return emit failed(m.name + " is in use. Choose another one, restart RotoForge, and remove it then.");
    QDir(old).removeRecursively();
}
void ModelStore::install(const Model& m) {
    cancel();
    m_current = m;
    m_file = 0;
    m_done = 0;
    if (!QDir().mkpath(partial()) || !QDir().mkpath(m_folder)) return emit failed("Could not create a folder in " + QFileInfo(m_folder).path());
    if (QStorageInfo(partial()).bytesAvailable() < m.size * (m.files.first().unpack.isEmpty() ? 1 : 2) + (100 << 20)) return emit failed("There is not enough free disk space for this model.");
    next();
}
void ModelStore::next() {
    if (m_file < m_current.files.size()) {
        const File& f = m_current.files[m_file];
        return m_get.save(f.url, partial() + "/" + f.name, f.sha256);
    }
    // The model appears complete or not at all, and an older copy stays until then.
    const QString old = partial() + "-old";
    QDir(old).removeRecursively();
    const bool had = QDir().rename(pathOf(m_current), old);
    if (!QDir().rename(partial(), pathOf(m_current))) {
        if (had) QDir().rename(old, pathOf(m_current));
        return emit failed("Could not move the model to " + pathOf(m_current));
    }
    QDir(old).removeRecursively();
    emit installed(pathOf(m_current));
}
}  // namespace roto
