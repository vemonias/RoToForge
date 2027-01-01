// Measures the editor on a real clip:  bench <clip> [click x] [click y] [frame] [model dir]
#include <QApplication>
#include <QElapsedTimer>
#include <QTemporaryDir>
#include <QTimer>
#include <cstdio>
#include <opencv2/imgproc.hpp>
#include "ui/MainWindow.h"
#include "ui/Theme.h"
#include "ui/Viewer.h"
using namespace roto;

// Longest time the UI thread went without handling events.
struct Stall {
    QElapsedTimer t;
    QTimer timer;
    double worst = 0;
    Stall() {
        t.start();
        QObject::connect(&timer, &QTimer::timeout, [this] { worst = std::max(worst, t.nsecsElapsed() / 1e6); t.start(); });
        timer.start(1);
    }
};
template <class F> static bool waitFor(F f, int ms) {
    QElapsedTimer t;
    t.start();
    while (!f() && t.elapsed() < ms) QApplication::processEvents(QEventLoop::WaitForMoreEvents, 20);
    return f();
}
int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    QSurfaceFormat fmt;
    fmt.setVersion(3, 3);
    fmt.setProfile(QSurfaceFormat::CoreProfile);
    QSurfaceFormat::setDefaultFormat(fmt);
    QApplication qapp(argc, argv);
    theme::apply(qapp);
    if (argc < 2) return std::puts("usage: bench <clip> [x y frame model-dir]"), 1;
    QTemporaryDir dir;
    App app(dir.path());
    app.settings.setValue("model", argc > 5 ? QString(argv[5]) : "classic");
    if (argc > 5) app.settings.setValue("modelFolder", QFileInfo(argv[5]).absolutePath());
    app.applyAiSettings();
    MainWindow w(app);
    w.resize(1600, 1000);
    w.show();
    w.importFiles({QString::fromLocal8Bit(argv[1])});
    if (!app.doc.clip()) return 1;
    const MediaInfo mi = app.doc.clip()->media;
    const int last = std::min(mi.frameCount - 1, 119), at = argc > 4 ? atoi(argv[4]) : last / 2;
    app.doc.setClipRange(0, last);
    std::printf("%d x %d, %d frames used, preview 1/%d\n", mi.width, mi.height, last + 1, app.effectiveDiv());
    QElapsedTimer t;
    {
        VideoReader r(mi, false);
        t.start();
        for (int f = 0; f <= last; ++f) r.read(f);
        std::printf("decode to RGBA, full size    %6.1f frames/s\n", (last + 1) * 1000.0 / t.elapsed());
    }
    app.setFrame(at);
    waitFor([&] { return app.shownFrame() == at && !app.ai.backendName().isEmpty(); }, 20000);
    app.addObject();
    const QPointF p(argc > 3 ? atof(argv[2]) : mi.width / 2.0, argc > 3 ? atof(argv[3]) : mi.height / 2.0);
    for (int i = 0; i < 2; ++i) {  // the second click finds the frame's features cached
        t.start();
        app.editPrompts("Click", [&](FramePrompts& x) { x.points.push_back({p + QPointF(6 * i, 0), true}); });
        const quint64 want = app.selectedLayer()->promptsHash();
        bool got = false;
        auto c = QObject::connect(&app.ai, &AiEngine::maskReady, &app, [&](QString, QString, int f, MaskPtr, quint64 h) { got |= f == at && h == want; });
        waitFor([&] { return got; }, 60000);
        QObject::disconnect(c);
        std::printf("click to mask, %s       %6.0f ms\n", i ? "second" : "first ", double(t.elapsed()));
    }
    {
        Stall s;
        t.start();
        app.trackObjects(true, true);
        waitFor([&] { return !app.aiTracking(); }, 300000);
        std::printf("tracking, %-18s %6.1f frames/s (%d of %d masks), longest UI stall %.0f ms\n", qPrintable(app.ai.device()), last * 1000.0 / t.elapsed(), int(app.selectedLayer()->masks.size()), last + 1, s.worst);
    }
    for (int div : {1, 2}) {
        const QSize sz(mi.width / div, mi.height / div);
        VideoReader r(mi, false);
        cv::Mat img = r.read(at);
        if (div > 1) cv::resize(img, img, {sz.width(), sz.height()}, 0, 0, cv::INTER_AREA);
        t.start();
        for (int i = 0; i < 10; ++i) MaskRenderer::render(app.doc.clip()->layers, at, sz, 1.0 / div, [&] { return img; }, true);
        std::printf("refined matte, 1/%d size       %6.1f ms\n", div, t.elapsed() / 10.0);
    }
    for (int pass = 0; pass < 2; ++pass) {
        app.setFrame(0);
        waitFor([&] { return app.shownFrame() == 0; }, 5000);
        Stall s;
        int shown = 0;
        auto c = QObject::connect(&app, &App::presented, [&] { ++shown; });
        app.togglePlay();
        t.start();
        waitFor([&] { return t.elapsed() > 4000; }, 5000);
        app.pause();
        QObject::disconnect(c);
        std::printf("playback with overlay, pass %d %6.1f of %.4g frames/s, longest UI stall %.0f ms\n", pass + 1, shown / 4.0, mi.fps(), s.worst);
    }
    for (const char* id : {"prores4444", "h264"}) {
        ExportSettings e;
        e.formatId = id;
        e.content = findFormat(id)->alpha ? ExportContent::Foreground : ExportContent::Composite;
        e.bitDepth = findFormat(id)->bitDepths.first();
        e.path = dir.filePath(QString("o.") + findFormat(id)->extension);
        e.last = last;
        bool done = false;
        auto c = QObject::connect(&app.exporter, &Exporter::finished, &app, [&](bool ok, QString m) { done = true; if (!ok) std::printf("%s\n", qPrintable(m)); });
        t.start();
        app.exporter.start(*app.doc.clip(), e, false);
        waitFor([&] { return done; }, 300000);
        QObject::disconnect(c);
        std::printf("export %-22s %6.1f frames/s\n", id, (last + 1) * 1000.0 / t.elapsed());
    }
    app.doc.setSaved({});
    return 0;
}
