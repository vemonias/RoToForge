#include "ui/Updater.h"
#include <QCoreApplication>
#include <QCryptographicHash>
#include <QDateTime>
#include <QDir>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QNetworkReply>
#include <QProcess>
#include <QTemporaryDir>
#include <QVersionNumber>
#include <filesystem>
#include <memory>

namespace roto {

Updater::Updater(const QUrl& url, const QString& currentVersion, const QString& folder, QObject* parent)
    : QObject(parent), m_url(url), m_current(currentVersion), m_folder(folder) {
    const auto old = QDateTime::currentDateTime().addSecs(-3600);  // another window may be downloading right now
    for (auto& f : QDir(m_folder).entryInfoList(QDir::Files))
        if (f.lastModified() < old) QFile::remove(f.filePath());
}
QUrl Updater::defaultUrl() { return QUrl("https://api.github.com/repos/" ROTO_UPDATE_REPO "/releases/latest"); }
QString Updater::packageSuffix() {
#if defined(Q_OS_WIN)
    return "-windows-x64-setup.exe";
#elif defined(Q_OS_MACOS)
    return "-macos-arm64.dmg";
#else
    return "-linux-x86_64.AppImage";
#endif
}
QString Updater::installedPackage() {
    const QString exe = QCoreApplication::applicationDirPath();
#if defined(Q_OS_WIN)
    return QFile::exists(exe + "/unins000.exe") ? exe : QString();
#elif defined(Q_OS_MACOS)
    return QFile::exists(exe + "/../Resources/THIRD-PARTY.md") ? QDir::cleanPath(exe + "/../..") : QString();
#else
    const QString image = qEnvironmentVariable("APPIMAGE");  // may be inherited from another program
    return QFile::exists(exe + "/../THIRD-PARTY.md") && QFile::exists(image) ? image : QString();
#endif
}

QNetworkReply* Updater::get(const QUrl& url) {
    QNetworkRequest r(url);
    r.setHeader(QNetworkRequest::UserAgentHeader, "RotoForge");
    r.setTransferTimeout(30000);  // without any data
    return m_reply = m_net.get(r);
}
void Updater::cancel() {
    if (!m_reply) return;
    m_reply->disconnect(this);
    m_reply->abort();
    m_reply->deleteLater();
    m_reply = nullptr;
}

void Updater::check() {
    cancel();
    auto* r = get(m_url);
    connect(r, &QNetworkReply::finished, this, [this, r] {
        r->deleteLater();
        if (r->attribute(QNetworkRequest::HttpStatusCodeAttribute).toInt() == 404) return emit failed("No release has been published yet.");
        if (r->error()) return emit failed("Could not look for updates: " + r->errorString());
        const QJsonObject o = QJsonDocument::fromJson(r->readAll()).object();
        QString tag = o["tag_name"].toString();
        if (tag.startsWith('v')) tag.remove(0, 1);
        const auto latest = QVersionNumber::fromString(tag);
        if (latest.isNull()) return emit failed("Could not look for updates: the answer was not understood.");
        if (latest <= QVersionNumber::fromString(m_current)) return emit upToDate();
        m_release = {tag, o["body"].toString(), QUrl(o["html_url"].toString()), {}, {}, {}};
        for (const QJsonValue a : o["assets"].toArray()) {
            const QString digest = a["digest"].toString();
            if (!a["name"].toString().endsWith(packageSuffix()) || !digest.startsWith("sha256:")) continue;
            m_release.file = QFileInfo(a["name"].toString()).fileName();
            m_release.download = QUrl(a["browser_download_url"].toString());
            m_release.sha256 = digest.mid(7).toLower();
        }
        emit found();
    });
}

void Updater::download() {
    cancel();
    QDir().mkpath(m_folder);
    struct Job {
        QFile file;
        QCryptographicHash hash{QCryptographicHash::Sha256};
        ~Job() { if (file.isOpen()) file.remove(); }  // not finished
    };
    auto job = std::make_shared<Job>();
    job->file.setFileName(m_folder + "/" + m_release.file);
    if (!job->file.open(QIODevice::WriteOnly)) return emit failed("Could not store the update: " + job->file.errorString());
    auto* r = get(m_release.download);
    auto take = [this, r, job] {
        const QByteArray b = r->readAll();
        job->hash.addData(b);
        if (job->file.write(b) == b.size()) return true;
        cancel();
        emit failed("Could not store the update: " + job->file.errorString());
        return false;
    };
    connect(r, &QNetworkReply::readyRead, this, take);
    connect(r, &QNetworkReply::downloadProgress, this, &Updater::progress);
    connect(r, &QNetworkReply::finished, this, [this, r, job, take] {
        r->deleteLater();
        if (r->error()) return emit failed("The download stopped: " + r->errorString());
        if (!take()) return;
        if (!job->file.flush()) return emit failed("Could not store the update: " + job->file.errorString());
        if (job->hash.result().toHex() != m_release.sha256.toLatin1()) return emit failed("The download was damaged. Please try again.");
        job->file.close();
        emit ready(job->file.fileName());
    });
}

QString Updater::install(const QString& file, bool restart) {
    const QString target = installedPackage();
    const QString kept = QString("\n\nThe new version is here, to install by hand:\n%1").arg(QDir::toNativeSeparators(file));
    if (target.isEmpty()) return "This copy of RotoForge was not installed from a package." + kept;
    [[maybe_unused]] auto path = [](const QString& s) { return std::filesystem::path(s.toStdU16String()); };
    [[maybe_unused]] std::error_code e;
#if defined(Q_OS_WIN)
    // The setup program remembers the folder and options of the installation before it, and waits for this program to end.
    QStringList args{"/SILENT", "/NORESTART"};
    if (restart) args << "/RELAUNCH=1";
    if (!QProcess::startDetached(file, args)) return "The setup program did not start." + kept;
#elif defined(Q_OS_MACOS)
    auto run = [](const QString& program, const QStringList& args) { return QProcess::execute(program, args) == 0; };
    const QString fresh = target + ".new", old = target + ".old";
    QTemporaryDir mount;
    for (auto& d : {fresh, old}) QDir(d).removeRecursively();
    if (!run("/usr/bin/hdiutil", {"attach", "-quiet", "-nobrowse", "-readonly", "-mountpoint", mount.path(), file})) return "The disk image could not be opened." + kept;
    const bool copied = run("/usr/bin/ditto", {mount.path() + "/RotoForge.app", fresh}) && run("/usr/bin/codesign", {"--verify", "--deep", fresh});
    run("/usr/bin/hdiutil", {"detach", "-quiet", "-force", mount.path()});
    if (!copied) {
        QDir(fresh).removeRecursively();
        return "The new version could not be copied to " + QFileInfo(target).path() + "." + kept;
    }
    std::filesystem::rename(path(target), path(old), e);
    if (!e) {
        std::filesystem::rename(path(fresh), path(target), e);
        if (e) {
            std::error_code ignored;
            std::filesystem::rename(path(old), path(target), ignored);
        }
    }
    QDir(e ? fresh : old).removeRecursively();
    if (e) return "The app could not be replaced: " + QString::fromStdString(e.message()) + "." + kept;
    if (restart) QProcess::startDetached("/usr/bin/open", {"-n", target});
#else
    const QString fresh = target + ".new";  // next to the old one, so that the last step cannot fail halfway
    QFile::remove(fresh);
    const auto executable = QFile::ReadOwner | QFile::WriteOwner | QFile::ExeOwner | QFile::ReadGroup | QFile::ExeGroup | QFile::ReadOther | QFile::ExeOther;
    if (!QFile::copy(file, fresh) || !QFile::setPermissions(fresh, executable)) {
        QFile::remove(fresh);
        return "The new version could not be copied to " + QFileInfo(target).path() + "." + kept;
    }
    std::filesystem::rename(path(fresh), path(target), e);
    if (e) return "The app could not be replaced: " + QString::fromStdString(e.message()) + "." + kept;
    if (restart) QProcess::startDetached(target, {});
#endif
    return {};
}
}  // namespace roto
