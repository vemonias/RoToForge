// Finds a newer release of the app, downloads it, and puts it in place of the installed one.
#pragma once
#include <QNetworkAccessManager>
#include <QPointer>
#include <QUrl>

class QNetworkReply;

namespace roto {
class Updater : public QObject {
    Q_OBJECT
public:
    struct Release {
        QString version, notes;
        QUrl page;      // where a person can download it
        QUrl download;  // the package for this system; empty if the release has none
        QString file, sha256;
    };
    // url: GitHub's "latest release" address. folder: for downloads; what an earlier update left there is removed.
    Updater(const QUrl& url, const QString& currentVersion, const QString& folder, QObject* parent = nullptr);
    static QUrl defaultUrl();
    static QString packageSuffix();  // how this system's package file name ends
    // The installed package this program runs from, or empty if it was built by hand and cannot be replaced.
    static QString installedPackage();
    // Call it last, when everything is saved and closed. Returns what went wrong, or nothing.
    static QString install(const QString& file, bool restart);

    void check();
    void download();
    void cancel();
    const Release& release() const { return m_release; }

signals:
    void found();
    void upToDate();
    void progress(qint64 done, qint64 total);
    void ready(QString file);
    void failed(QString why);

private:
    QNetworkReply* get(const QUrl& url);
    QUrl m_url;
    QString m_current, m_folder;
    Release m_release;
    QNetworkAccessManager m_net;
    QPointer<QNetworkReply> m_reply;
};
}  // namespace roto
