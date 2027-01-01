// Autosave and crash recovery. Each running instance writes to its own recovery file, guarded by a
// lock; a recovery file whose lock is free belongs to an instance that did not exit cleanly.
#pragma once
#include <QLockFile>
#include <QTimer>
#include <atomic>
#include <future>
#include "project/Document.h"

namespace roto {
class Recovery : public QObject {
    Q_OBJECT
public:
    Recovery(Document& doc, const QString& dir, QObject* parent = nullptr);
    ~Recovery() override;  // clean exit: removes this instance's recovery file
    struct Orphan { QString file, originalPath, when; };
    QVector<Orphan> orphans() const;
    static void discard(const Orphan& o);
    void setInterval(int seconds);
    void saveNow();  // in the background, if anything changed
    void waitForSave();
    bool isCurrent() const { return m_savedChange == m_doc.changeCount(); }  // the last save worked and nothing changed since
    void clear();  // the work is safe elsewhere: removes this instance's recovery file
signals:
    void saved(bool ok, QString error);

private:
    Document& m_doc;
    QString m_dir, m_base;
    std::unique_ptr<QLockFile> m_lock;
    QTimer m_timer;
    std::atomic<quint64> m_savedChange{0};
    std::future<void> m_job;
};
}  // namespace roto
