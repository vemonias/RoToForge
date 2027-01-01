// One file from the web, checked against its SHA-256. Until it is complete and correct it has the ending ".part".
#pragma once
#include <QNetworkAccessManager>
#include <QPointer>
#include <QUrl>

class QNetworkReply;

namespace roto {
class Download : public QObject {
    Q_OBJECT
public:
    using QObject::QObject;
    // The text of a GitHub API address; `missing` is the error when nothing is published there.
    void fetch(const QUrl& url, const QString& missing);
    void save(const QUrl& url, const QString& path, const QString& sha256);
    void cancel();
signals:
    void fetched(QByteArray text);
    void progress(qint64 done, qint64 total);
    void saved(QString path);
    void failed(QString why);
private:
    QNetworkReply* get(const QUrl& url);
    QNetworkAccessManager m_net;
    QPointer<QNetworkReply> m_reply;
};
}  // namespace roto
