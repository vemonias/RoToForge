#include <QApplication>
#include <QCommandLineParser>
#include <QDir>
#include <QStandardPaths>
#include <QSurfaceFormat>
#include <QTimer>
#include "ui/MainWindow.h"
#include "ui/Theme.h"

int main(int argc, char** argv) {
    QSurfaceFormat f;
    f.setVersion(3, 3);
    f.setProfile(QSurfaceFormat::CoreProfile);
    f.setSwapInterval(1);
    QSurfaceFormat::setDefaultFormat(f);
    QApplication app(argc, argv);
    QApplication::setApplicationName("RotoForge");
    QApplication::setApplicationVersion("0.1.0");
    QCommandLineParser p;
    p.setApplicationDescription("AI and spline rotoscoping");
    p.addHelpOption();
    p.addVersionOption();
    p.addOption({"data-dir", "Folder for settings, caches, models and recovery files.", "folder"});
    p.addPositionalArgument("files", "A project, or media to import.", "[files...]");
    p.process(app);
    roto::theme::apply(app);
    const QString dir = p.isSet("data-dir") ? p.value("data-dir") : QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation);
    QDir().mkpath(dir);
    roto::App core(QDir(dir).absolutePath());
    roto::MaskRenderer::setUseOpenCL(core.settings.value("openCL", false).toBool());
    roto::MainWindow w(core);
    w.show();
    QTimer::singleShot(0, &w, [&] {
        w.offerRecovery();
        if (!p.positionalArguments().isEmpty()) w.importFiles(p.positionalArguments());
    });
    return app.exec();
}
