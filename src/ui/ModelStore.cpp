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
    connect(&m_get, &Download::saved, this, [this] {
        m_done += m_current.files[m_file++].size;
        next();
    });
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
void ModelStore::list() { m_get.fetch(m_url, "No models have been published yet."); }
bool ModelStore::isInstalled(const Model& m) const { return QFile::exists(pathOf(m) + "/model.json"); }
void ModelStore::cancel() {
    m_get.cancel();
    QDir(partial()).removeRecursively();
}
void ModelStore::remove(const Model& m) { QDir(pathOf(m)).removeRecursively(); }
void ModelStore::install(const Model& m) {
    cancel();
    m_current = m;
    m_file = 0;
    m_done = 0;
    if (!QDir().mkpath(partial()) || !QDir().mkpath(m_folder)) return emit failed("Could not create a folder in " + QFileInfo(m_folder).path());
    if (QStorageInfo(partial()).bytesAvailable() < m.size + (100 << 20)) return emit failed("There is not enough free disk space for this model.");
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
