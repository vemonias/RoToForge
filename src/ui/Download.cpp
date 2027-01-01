#include "ui/Download.h"
#include <QCryptographicHash>
#include <QFile>
#include <QNetworkReply>
#include <filesystem>
#include <memory>

namespace roto {
QNetworkReply* Download::get(const QUrl& url) {
    cancel();
    QNetworkRequest r(url);
    r.setHeader(QNetworkRequest::UserAgentHeader, "RotoForge");
    r.setTransferTimeout(30000);  // without any data
    return m_reply = m_net.get(r);
}
void Download::cancel() {
    if (!m_reply) return;
    m_reply->disconnect(this);
    m_reply->abort();
    m_reply->deleteLater();
    m_reply = nullptr;
}
void Download::fetch(const QUrl& url, const QString& missing) {
    auto* r = get(url);
    connect(r, &QNetworkReply::finished, this, [this, r, missing] {
        r->deleteLater();
        if (r->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt() == 404) return emit failed(missing);
        if (r->error()) return emit failed("Could not reach the server: " + r->errorString());
        emit fetched(r->readAll());
    });
}
void Download::save(const QUrl& url, const QString& path, const QString& sha256) {
    struct Job {
        QFile file;
        QCryptographicHash hash{QCryptographicHash::Sha256};
        ~Job() { if (file.isOpen()) file.remove(); }  // not finished
    };
    auto* r = get(url);
    auto job = std::make_shared<Job>();
    job->file.setFileName(path + ".part");
    auto stop = [this, job](const QString& why) {
        cancel();
        emit failed(why + job->file.errorString());
        return false;
    };
    if (!job->file.open(QIODevice::WriteOnly)) {
        stop("Could not store the download: ");
        return;
    }
    auto take = [r, job, stop] {
        const QByteArray b = r->readAll();
        job->hash.addData(b);
        return job->file.write(b) == b.size() || stop("Could not store the download: ");
    };
    connect(r, &QNetworkReply::readyRead, this, take);
    connect(r, &QNetworkReply::downloadProgress, this, &Download::progress);
    connect(r, &QNetworkReply::finished, this, [this, r, job, take, stop, path, sha256] {
        r->deleteLater();
        if (r->error()) return emit failed("The download stopped: " + r->errorString());
        if (!take()) return;
        if (!job->file.flush()) return void(stop("Could not store the download: "));
        if (job->hash.result().toHex() != sha256.toLatin1()) return emit failed("The download was damaged. Please try again.");
        job->file.close();
        std::error_code e;  // unlike QFile, this replaces an older file in one step
        std::filesystem::rename(job->file.fileName().toStdU16String(), path.toStdU16String(), e);
        if (e) {
            job->file.remove();
            return emit failed("Could not store the download: " + QString::fromStdString(e.message()));
        }
        emit saved(path);
    });
}
}  // namespace roto
