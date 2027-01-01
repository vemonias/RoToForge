// Answers GET requests with fixed contents, for tests.
#pragma once
#include <QHash>
#include <QTcpServer>
#include <QTcpSocket>

struct HttpServer : QTcpServer {
    QHash<QByteArray, QByteArray> pages;  // by path; anything else is a 404
    HttpServer() {
        listen(QHostAddress::LocalHost);
        connect(this, &QTcpServer::newConnection, this, [this] {
            auto* s = nextPendingConnection();
            connect(s, &QTcpSocket::readyRead, s, [this, s] {
                const auto line = s->readAll().split(' ');
                if (line.size() < 2 || line[0] != "GET") return;
                const auto p = pages.constFind(line[1]);
                const QByteArray body = p == pages.constEnd() ? QByteArray() : *p;
                s->write(QByteArray("HTTP/1.1 ") + (p == pages.constEnd() ? "404 Not Found" : "200 OK") + "\r\nConnection: close\r\nContent-Length: " + QByteArray::number(body.size()) + "\r\n\r\n" + body);
                s->disconnectFromHost();
            });
        });
    }
    QString url(const QString& path) const { return QString("http://127.0.0.1:%1%2").arg(serverPort()).arg(path); }
    // A release as GitHub describes it, with one package for this system.
    void release(const QString& version, const QByteArray& package, const QByteArray& sha256, const QString& suffix);
};
inline void HttpServer::release(const QString& version, const QByteArray& package, const QByteArray& sha256, const QString& suffix) {
    pages["/package"] = package;
    pages["/latest"] = QString(R"({"tag_name":"v%1","body":"- Faster **export**\r\n\r\n## Install\r\n\r\nDownload","html_url":"%2","assets":[{"name":"other.zip","digest":"sha256:00","browser_download_url":"%2"},
        {"name":"RotoForge-%1%3","digest":"sha256:%4","browser_download_url":"%2"}]})").arg(version, url("/package"), suffix, QString::fromLatin1(sha256)).toUtf8();
}
