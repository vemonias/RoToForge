#include <QApplication>
#include <QCommandLineParser>
#include <QDir>
#include <QEventLoop>
#include <QLibrary>
#include <QMessageBox>
#include <QSslSocket>
#include <QStandardPaths>
#include <QSurfaceFormat>
#include <QTemporaryDir>
#include <QTimer>
#include "media/VideoWriter.h"
#include "ui/MainWindow.h"
#include "ui/Theme.h"
#include "ui/ModelStore.h"
#include "ui/Updater.h"
#include "ui/Viewer.h"

// Tries every library a finished package must contain, and writes what it found to a file.
static int selfTest(const QString& report, const QString& dir, const QString& updateUrl, bool cuda) {
    QFile out(report);
    if (!out.open(QIODevice::WriteOnly)) return 2;
    bool ok = true;
    auto check = [&](const char* what, auto f) {
        QString r;
        try {
            r = f();
        } catch (const std::exception& e) {
            r = QString("FAILED: ") + e.what();
            ok = false;
        }
        out.write(QString("%1: %2\n").arg(what, r).toUtf8());
        out.flush();  // so that it is there even if the next check crashes
    };
    if (cuda)  // first, because it decides which ONNX Runtime the rest uses
        check("CUDA", [&] {
            const auto pack = roto::ModelStore::cuda();
            roto::ModelStore store({pack}, dir + "/cuda");
            QEventLoop wait;
            QString error;
            QObject::connect(&store, &roto::ModelStore::installed, &wait, &QEventLoop::quit);
            QObject::connect(&store, &roto::ModelStore::failed, &wait, [&](QString e) { error = e; wait.quit(); });
            QTimer::singleShot(0, &store, [&] { store.install(pack); });
            wait.exec();
            if (!error.isEmpty()) throw std::runtime_error(error.toStdString());
            if (!roto::useCuda(store.pathOf(pack))) throw std::runtime_error("ONNX Runtime did not load");
            roto::App core(dir);
            auto o = core.aiOptions(false);
            o.provider = "CUDA";
            const auto b = roto::createBackend(o);
            // Only now: the CUDA part can be loaded only after ONNX Runtime has prepared for it.
            const auto files = QDir(store.pathOf(pack)).entryList({"*.dll"}, QDir::Files);
            for (auto& f : files)
                if (!QLibrary(store.pathOf(pack) + "/" + f).load()) throw std::runtime_error("did not load: " + f.toStdString());
            return QString("%1 libraries loaded; the AI runs on %2. %3").arg(files.size()).arg(b->device(), b->problem().simplified());
        });
    check("OpenGL 3.3", [] { return roto::Viewer::openGlWorks() ? "yes" : throw std::runtime_error("not available"); });
    check("AI engine", [&] {
        roto::App core(dir);
        const auto o = core.aiOptions(false);
        if (o.modelDir.isEmpty()) throw std::runtime_error("no model found");
        const auto b = roto::createBackend(o);
        return b->name() + " on " + b->device();
    });
    check("Secure connections", [] { return QSslSocket::supportsSsl() ? "yes" : throw std::runtime_error("not available"); });
    if (!updateUrl.isEmpty())
        check("Update", [&] {
            roto::Updater u(QUrl(updateUrl), ROTO_VERSION, QDir::tempPath() + "/rotoforge-update");
            QEventLoop wait;
            QString file, error;
            QObject::connect(&u, &roto::Updater::found, &u, &roto::Updater::download);
            QObject::connect(&u, &roto::Updater::upToDate, &wait, [&] { error = "nothing newer found"; wait.quit(); });
            QObject::connect(&u, &roto::Updater::failed, &wait, [&](QString e) { error = e; wait.quit(); });
            QObject::connect(&u, &roto::Updater::ready, &wait, [&](QString f) { file = f; wait.quit(); });
            u.check();
            wait.exec();
            if (error.isEmpty()) error = roto::Updater::install(file, false);
            if (!error.isEmpty()) throw std::runtime_error(error.toStdString());
            return QString("%1 installed").arg(u.release().version);
        });
    for (const char* id : {"prores4444", "h264", "png"})
        check(id, [&] {
            const auto* f = roto::findFormat(id);
            if (!f) throw std::runtime_error("no encoder");
            roto::WriterConfig c;
            c.path = dir + "/test." + f->extension;
            c.formatId = id;
            c.width = c.height = 64;
            c.bitDepth = f->bitDepths.first();
            roto::VideoWriter w(c);
            for (int i = 0; i < 3; ++i) w.write(cv::Mat(64, 64, c.bitDepth > 8 ? CV_16UC4 : CV_8UC4, cv::Scalar::all(c.bitDepth > 8 ? 40000 : 150)));
            w.finish();
            roto::MediaInfo m;
            m.path = f->isSequence ? roto::VideoWriter::sequencePath(c.path, f->extension, 1) : c.path;
            roto::VideoReader r(m, false);
            r.read(r.info().frameCount - 1);
            return QString("%1 frames written and read back").arg(r.info().frameCount);
        });
    return ok ? 0 : 1;
}

int main(int argc, char** argv) {
    QSurfaceFormat f;
    f.setVersion(3, 3);
    f.setProfile(QSurfaceFormat::CoreProfile);
    f.setSwapInterval(1);
    QSurfaceFormat::setDefaultFormat(f);
    QApplication app(argc, argv);
    QApplication::setApplicationName("RotoForge");
    QApplication::setApplicationVersion(ROTO_VERSION);
    QApplication::setWindowIcon(QIcon(":/icon.png"));
    QCommandLineParser p;
    p.setApplicationDescription("AI and spline rotoscoping");
    p.addHelpOption();
    p.addVersionOption();
    p.addOption({"data-dir", "Folder for settings, caches, models and recovery files.", "folder"});
    p.addOption({"self-test", "Check that every part of the installed app works, write the result to a file, and quit.", "file"});
    QCommandLineOption testUpdate("test-update", "With --self-test: also update from this address.", "url");
    testUpdate.setFlags(QCommandLineOption::HiddenFromHelp);
    p.addOption(testUpdate);
    QCommandLineOption testCuda("test-cuda", "With --self-test: also download and load CUDA.");
    testCuda.setFlags(QCommandLineOption::HiddenFromHelp);
    p.addOption(testCuda);
    p.addPositionalArgument("files", "A project, or media to import.", "[files...]");
    p.process(app);
    if (p.isSet("self-test")) {
        QTemporaryDir t;
        return selfTest(p.value("self-test"), t.path(), p.value("test-update"), p.isSet("test-cuda"));
    }
    roto::theme::apply(app);
    if (!roto::Viewer::openGlWorks()) {
        QMessageBox::critical(nullptr, "RotoForge", "RotoForge needs OpenGL 3.3, which this display does not offer. Updating the graphics driver usually fixes this.");
        return 1;
    }
    const QString dir = p.isSet("data-dir") ? p.value("data-dir") : QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation);
    QDir().mkpath(dir);
    int code;
    QString update;
    {
        roto::App core(QDir(dir).absolutePath());
        roto::MaskRenderer::setUseOpenCL(core.settings.value("openCL", false).toBool());
        roto::Updater updater(roto::Updater::defaultUrl(), ROTO_VERSION, QDir(dir).absoluteFilePath("update"));
        roto::MainWindow w(core);
        w.show();
        QTimer::singleShot(0, &w, [&] {
            if (!w.offerRecovery() && !p.positionalArguments().isEmpty()) w.importFiles(p.positionalArguments());
            w.setUpdater(&updater);
        });
        code = app.exec();
        update = w.update;
    }  // everything is saved and closed here
    if (!update.isEmpty())
        if (const QString e = roto::Updater::install(update, true); !e.isEmpty()) QMessageBox::warning(nullptr, "Update", e);
    return code;
}
