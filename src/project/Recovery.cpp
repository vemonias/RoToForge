#include "project/Recovery.h"
#include <QDateTime>
#include <QDir>
#include <QFileInfo>
#include "project/ProjectFile.h"

namespace roto {
Recovery::Recovery(Document& doc, const QString& dir, QObject* p) : QObject(p), m_doc(doc), m_dir(dir) {
    QDir().mkpath(dir);
    m_base = dir + "/" + QUuid::createUuid().toString(QUuid::WithoutBraces);
    m_lock = std::make_unique<QLockFile>(m_base + ".lock");
    m_lock->setStaleLockTime(0);
    m_lock->tryLock(0);
    connect(&m_timer, &QTimer::timeout, this, &Recovery::saveNow);
}
Recovery::~Recovery() {
    clear();
    m_lock->unlock();
}
void Recovery::clear() {
    waitForSave();
    for (const char* e : {".rotoforge", ".txt"}) QFile::remove(m_base + e);
}
void Recovery::waitForSave() { if (m_job.valid()) m_job.wait(); }
void Recovery::setInterval(int s) { s > 0 ? m_timer.start(s * 1000) : m_timer.stop(); }

QVector<Recovery::Orphan> Recovery::orphans() const {
    QVector<Orphan> r;
    for (auto& i : QDir(m_dir).entryInfoList({"*.rotoforge"}, QDir::Files, QDir::Time)) {
        const QString base = i.path() + "/" + i.completeBaseName();
        if (base == m_base) continue;
        QLockFile l(base + ".lock");
        l.setStaleLockTime(0);
        if (!l.tryLock(0)) continue;  // another running instance
        l.unlock();
        QFile t(base + ".txt");
        QString orig;
        if (t.open(QIODevice::ReadOnly)) orig = QString::fromUtf8(t.readAll());
        r.push_back({i.filePath(), orig, i.lastModified().toString("yyyy-MM-dd HH:mm")});
    }
    return r;
}
void Recovery::discard(const Orphan& o) {
    QFile::remove(o.file);
    QFile::remove(QString(o.file).replace(".rotoforge", ".txt"));
    QFile::remove(QString(o.file).replace(".rotoforge", ".lock"));
}
void Recovery::saveNow() {
    if (!m_doc.isModified() || m_doc.changeCount() == m_savedChange || m_doc.inGesture()) return;
    if (m_job.valid() && m_job.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
    m_savedChange = m_doc.changeCount();
    m_job = std::async(std::launch::async, [this, p = m_doc.project(), base = m_base, orig = m_doc.path()] {
        QString err;
        const bool ok = ProjectFile::save(p, base + ".rotoforge", &err);
        if (!ok) m_savedChange = 0;  // try again at the next autosave
        QFile t(base + ".txt");
        if (t.open(QIODevice::WriteOnly)) t.write(orig.toUtf8());
        emit saved(ok, err);
    });
}
}  // namespace roto
