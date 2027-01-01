// Drives the real main window with mouse and keyboard events.
#include <QComboBox>
#include <QDockWidget>
#include <QDoubleSpinBox>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QPushButton>
#include <QSignalSpy>
#include "TestClip.h"
#include "mask/Shape.h"
#include "project/ProjectFile.h"
#include "ui/Dialogs.h"
#include "ui/MainWindow.h"
#include "ui/Theme.h"
#include "ui/Timeline.h"
#include "ui/Viewer.h"
using namespace roto;
using namespace testclip;

class TestUi : public QObject {
    Q_OBJECT
    QTemporaryDir dir;
    std::unique_ptr<App> app;
    std::unique_ptr<MainWindow> win;
    Viewer* v = nullptr;
    QString clip;

    QPoint at(QPointF image) const { return v->toWidget(image).toPoint(); }
    void click(QPointF p, Qt::KeyboardModifiers m = {}) { QTest::mouseClick(v, Qt::LeftButton, m, at(p)); }
    void drag(QPointF a, QPointF b, Qt::KeyboardModifiers m = {}) {
        QTest::mousePress(v, Qt::LeftButton, m, at(a));
        for (int i = 1; i <= 8; ++i) QTest::mouseMove(v, at(a + (b - a) * i / 8.0));
        QTest::mouseRelease(v, Qt::LeftButton, m, at(b));
    }
    QAction* act(const char* id) { return win->findChild<QAction*>(id); }
    const Layer* layer() { return app->selectedLayer(); }
    double iou(const cv::Mat& field, int f) {
        cv::Mat a = field > 127, b = truth(f) > 127;
        return double(cv::countNonZero(a & b)) / std::max(1, cv::countNonZero(a | b));
    }

    double iouAlpha(const cv::Mat& alpha, int f) {
        cv::Mat m;
        alpha.convertTo(m, CV_8U, 255);
        return iou(m, f);
    }

    // The same footage rendered again, with the disc higher up in four frames or in all of them.
    static cv::Mat raised(int f) {
        cv::Mat m = frame(f), out;
        cv::warpAffine(m, out, cv::Matx23d(1, 0, 0, 0, 1, -14), m.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT);
        return out;
    }
    static cv::Mat partlyRaised(int f) { return f >= 10 && f <= 13 ? raised(f) : frame(f); }
    double iouRaised(const cv::Mat& field, int f) {
        cv::Mat t, big;
        cv::warpAffine(truth(f), t, cv::Matx23d(1, 0, 0, 0, 1, -14), {W, H});
        cv::resize(field, big, {W, H});
        return testclip::iou(big, t);
    }
    void trackDisc() {
        click(centre(0));
        QTRY_VERIFY(layer() && layer()->masks.contains(0));
        act("track")->trigger();
        QTRY_COMPARE_WITH_TIMEOUT(layer()->masks.size(), N, 30000);
        QTRY_VERIFY(!app->aiTracking());
    }

private slots:
    void initTestCase() {
        if (!Viewer::openGlWorks() && qEnvironmentVariableIsSet("ROTO_REQUIRE_GL")) {
            QOpenGLContext c;
            const bool ok = c.create();
            QFAIL(qPrintable(QString("No OpenGL 3.3: created %1, version %2.%3, platform %4").arg(ok)
                                 .arg(c.format().majorVersion()).arg(c.format().minorVersion()).arg(qApp->platformName())));
        }
        if (!Viewer::openGlWorks()) QSKIP("These tests need a display with OpenGL 3.3, for example xvfb-run");
        theme::apply(*qApp);
        clip = write(dir.filePath("clip.mov"), "qtrle");
    }
    void init() {
        QDir(dir.filePath("data")).removeRecursively();
        QDir().mkpath(dir.filePath("data"));
        {
            QSettings s(dir.filePath("data/settings.ini"), QSettings::IniFormat);
        }
        app = std::make_unique<App>(dir.filePath("data"));
        app->settings.setValue("model", "classic");
        app->applyAiSettings();
        win = std::make_unique<MainWindow>(*app);
        v = win->viewer();
        win->resize(1400, 900);
        win->show();
        QVERIFY(QTest::qWaitForWindowExposed(win.get()));
        QApplication::setActiveWindow(win.get());  // test displays have no window manager to do it
        win->importFiles({clip});
        QVERIFY(app->doc.clip());
        QTRY_COMPARE(app->shownFrame(), 0);
        v->fit();
    }
    void cleanup() {
        app->cancelTracking();
        app->doc.setSaved(app->doc.path());
        win.reset();
        app.reset();
    }

    void simpleWorkflow() {
        QVERIFY(app->mode() == Mode::Simple && app->tool() == Tool::Click);
        click(centre(0));
        QTRY_VERIFY(layer() && layer()->masks.contains(0));
        QVERIFY2(iou(layer()->masks[0]->field, 0) > 0.95, qPrintable(QString::number(iou(layer()->masks[0]->field, 0))));
        act("track")->trigger();
        QTRY_COMPARE_WITH_TIMEOUT(layer()->masks.size(), N, 30000);
        for (int f = 0; f < N; ++f) QVERIFY(iou(layer()->masks[f]->field, f) > 0.93);

        // A second subject has its own mask.
        QTRY_VERIFY(!app->aiTracking());
        app->pause();
        app->setFrame(0);
        QTRY_COMPARE(app->shownFrame(), 0);
        act("newObject")->trigger();
        click({280, 160});
        QTRY_VERIFY(layer()->masks.contains(0));
        int objects = 0;
        for (auto& l : app->doc.clip()->layers) objects += l.kind == LayerKind::Object;
        QCOMPARE(objects, 2);
        QCOMPARE(app->doc.clip()->layers[0].masks.size(), N);
    }
    void correctionUpdatesNeighbours() {
        click(centre(0));
        QTRY_VERIFY(layer() && layer()->masks.contains(0));
        act("track")->trigger();
        QTRY_COMPARE_WITH_TIMEOUT(layer()->masks.size(), N, 30000);
        QTRY_VERIFY(!app->aiTracking());
        app->setFrame(10);
        QTRY_COMPARE(app->shownFrame(), 10);
        const auto before = layer()->masks;
        app->setTool(Tool::Paint);
        app->brushRadius = 8;
        // Erase the right edge of the disc by hand; neighbours have to follow.
        const QPointF c = centre(10);
        drag(c + QPointF(R - 6, -14), c + QPointF(R - 6, 14), Qt::AltModifier);
        QTRY_VERIFY(layer()->masks[10] != before[10]);
        QTRY_VERIFY_WITH_TIMEOUT(layer()->stale.isEmpty() && !app->aiTracking() && layer()->masks[11] != before[11] && layer()->masks[9] != before[9], 30000);
        QCOMPARE(layer()->masks.size(), N);
    }
    void convergedCorrectionLeavesNothingWaiting() {
        click(centre(0));
        QTRY_VERIFY(layer() && layer()->masks.contains(0));
        act("track")->trigger();
        QTRY_COMPARE_WITH_TIMEOUT(layer()->masks.size(), N, 30000);
        QTRY_VERIFY(!app->aiTracking());
        app->setFrame(2);
        QTRY_COMPARE(app->shownFrame(), 2);
        click(centre(2));  // changes next to nothing, so the update stops early
        QTRY_VERIFY(!layer()->stale.isEmpty());
        QTRY_VERIFY_WITH_TIMEOUT(!app->aiTracking(), 20000);
        QVERIFY(layer()->stale.isEmpty());

        app->doc.edit("Lock", [](Clip& c) { c.layers[0].locked = true; });
        const int generation = layer()->trackGeneration;
        act("track")->trigger();
        QVERIFY(!app->aiTracking());
        QCOMPARE(layer()->trackGeneration, generation);
    }
    void suspiciousFramesAreMarked() {
        trackDisc();
        QTest::qWait(600);  // the check runs shortly after tracking
        QCOMPARE(app->suspects(layer()->id).keys(), QList<int>());
        cv::Mat wrong = cv::Mat::zeros(layer()->masks[12]->field.size(), CV_8U);
        wrong(cv::Rect(0, 0, wrong.cols / 2, wrong.rows)) = 255;
        app->doc.applyBackground(app->doc.clip()->id, layer()->id, 12, [&](Layer& l) { l.masks[12] = makeMask(wrong); });
        QTRY_COMPARE(app->suspects(layer()->id).keys(), QList<int>{12});
        app->setFrame(3);
        QTest::keyClick(win.get(), Qt::Key_N);
        QCOMPARE(app->frame(), 12);
        QTest::keyClick(win.get(), Qt::Key_N);  // nothing further on
        QCOMPARE(app->frame(), 12);
        app->setFrame(20);
        QTest::keyClick(win.get(), Qt::Key_N, Qt::ShiftModifier);
        QCOMPARE(app->frame(), 12);
    }
    void newRenderUpdatesOnlyChangedFrames() {
        trackDisc();
        const auto before = layer()->masks;
        const QString id = app->doc.clip()->id;
        app->replaceMedia(id, VideoReader(write(dir.filePath("v2.mov"), "qtrle", N, 8, partlyRaised), false).info());
        QVERIFY(app->comparing());
        QTRY_VERIFY_WITH_TIMEOUT(!app->comparing() && !app->aiTracking() && layer()->stale.isEmpty(), 30000);
        for (int f = 0; f < N; ++f) {
            if (f < 10 || f > 13) QCOMPARE(layer()->masks[f], before[f]);
            else QVERIFY2(layer()->masks[f] != before[f] && iouRaised(layer()->masks[f]->field, f) > 0.85, qPrintable(QString("%1: %2").arg(f).arg(iouRaised(layer()->masks[f]->field, f))));
        }
        app->doc.undo().undo();
        QCOMPARE(layer()->masks[11], before[11]);
        QCOMPARE(layer()->stale, (QSet<int>{10, 11, 12, 13}));  // still waiting
        act("updateWaiting")->trigger();
        QTRY_VERIFY_WITH_TIMEOUT(!app->aiTracking() && layer()->stale.isEmpty(), 30000);

        // Every frame differs: it starts again from the user's own click.
        const auto second = layer()->masks;
        app->replaceMedia(id, VideoReader(write(dir.filePath("v3.mov"), "qtrle", N, 8, raised), false).info());
        QTRY_VERIFY_WITH_TIMEOUT(!app->comparing() && !app->aiTracking() && layer()->stale.isEmpty(), 30000);
        for (int f = 0; f < N; ++f) {
            QCOMPARE(layer()->masks[f] == second[f], f >= 10 && f <= 13);  // those were raised already
            QVERIFY(iouRaised(layer()->masks[f]->field, f) > 0.85);
        }
    }
    void overwrittenFileIsNoticedOnOpen() {
        const QString mov = write(dir.filePath("render.mov"), "qtrle"), p = dir.filePath("render.rotoforge");
        win->importFiles({mov});
        QTRY_COMPARE(app->shownFrame(), 0);
        trackDisc();
        QString e;
        QVERIFY2(app->saveProject(p, &e), qPrintable(e));
        app->newProject();
        write(mov, "qtrle", N, 8, partlyRaised);
        QFile f(mov);  // a later time, even on disks that store whole seconds
        QVERIFY(f.open(QIODevice::ReadWrite) && f.setFileTime(QDateTime::currentDateTime().addSecs(5), QFileDevice::FileModificationTime));
        f.close();
        QVERIFY2(app->openProject(p, &e), qPrintable(e));
        app->cancelTracking();  // stopping the comparison must not lose the news
        QVERIFY(app->saveProject(p, &e) && app->openProject(p, &e));
        QTRY_VERIFY(!app->comparing());
        app->select(app->doc.clip()->layers[0].id);
        QCOMPARE(layer()->stale, (QSet<int>{10, 11, 12, 13}));  // marked, but not touched until asked
        QVERIFY(!app->aiTracking());
        QVERIFY(app->saveProject(p, &e) && app->openProject(p, &e));
        QVERIFY(!app->comparing());  // once is enough
        QCOMPARE(app->doc.clip()->layers[0].stale.size(), 4);
    }
    void secondOpinionFindsDisagreement_data() {
        QTest::addColumn<bool>("sam");
        QTest::newRow("classic asks sam2") << false;
        QTest::newRow("sam2 asks classic") << true;
    }
    void secondOpinionFindsDisagreement() {
        QFETCH(bool, sam);
        const QString model = qEnvironmentVariable("ROTO_TEST_MODEL");
        QSignalSpy said(app.get(), &App::message);
        if (model.isEmpty()) {
            if (sam || !findModels(app->modelRoots()).isEmpty()) QSKIP("No SAM 2 model; set ROTO_TEST_MODEL");
            trackDisc();
            said.clear();
            act("secondOpinion")->trigger();
            QVERIFY(said.size() == 1 && said[0][1].toBool() && !app->comparing());  // explains what is missing
            return;
        }
        app->settings.setValue("modelFolder", QFileInfo(model).path());
        app->settings.setValue("model", sam ? model : "classic");
        app->applyAiSettings();
        QTRY_VERIFY_WITH_TIMEOUT(app->ai.backendName().startsWith("SAM") == sam, 60000);
        app->doc.setClipRange(0, 9);
        click(centre(0));
        QTRY_VERIFY_WITH_TIMEOUT(layer() && layer()->masks.contains(0), 30000);
        act("track")->trigger();
        QTRY_VERIFY_WITH_TIMEOUT(layer()->masks.size() == 10 && !app->aiTracking(), 60000);
        // Frames 4 to 6 lose half of the disc.
        app->doc.applyBackground(app->doc.clip()->id, layer()->id, -1, [&](Layer& l) {
            for (int f = 4; f <= 6; ++f) {
                cv::Mat m = l.masks[f]->field.clone();
                m.rowRange(0, int(m.rows * centre(f).y() / H)) = 0;
                l.masks[f] = makeMask(m);
            }
        });
        said.clear();
        act("secondOpinion")->trigger();
        QVERIFY(app->comparing());
        QTRY_VERIFY_WITH_TIMEOUT(!app->comparing(), 60000);
        QTRY_VERIFY(app->suspects(layer()->id).value(5).contains("second engine"));
        QVERIFY(!app->suspects(layer()->id).contains(2));
        QVERIFY(!app->suspects(layer()->id).contains(8) && !app->suspects(layer()->id).contains(9));  // good again
    }
    void splineEditing() {
        QTest::mouseClick(win->findChildren<QPushButton*>("modeButton").last(), Qt::LeftButton);
        QCOMPARE(app->mode(), Mode::Advanced);
        app->setTool(Tool::Pen);
        for (QPointF p : {QPointF(100, 50), QPointF(200, 50), QPointF(200, 140), QPointF(100, 140)}) click(p);
        QVERIFY(v->penActive());
        click({100, 50});  // closes
        QVERIFY(!v->penActive());
        QVERIFY(layer() && layer()->kind == LayerKind::Spline && layer()->spline.closed);
        QCOMPARE(layer()->spline.points.size(), 4);

        // Move one point at a later frame: two keyframes, and the middle interpolates.
        app->setFrame(10);
        QTRY_COMPARE(app->shownFrame(), 10);
        app->setTool(Tool::Select);
        click({100, 50});
        drag({100, 50}, {60, 30});
        auto pts = layer()->spline.at(5);
        QVERIFY(std::abs(pts[0].p.x() - 80) < 1.5 && std::abs(pts[0].p.y() - 40) < 1.5);
        QVERIFY(std::abs(pts[2].p.x() - 200) < 0.5);

        // Ctrl+click an edge inserts a point; Delete removes the selected one.
        act("undo")->trigger();
        pts = layer()->spline.at(10);
        QVERIFY(std::abs(pts[0].p.x() - 100) < 1);
        act("redo")->trigger();
        QVERIFY(std::abs(layer()->spline.at(10)[0].p.x() - 60) < 1.5);
        click({200, 95}, Qt::ControlModifier);
        QCOMPARE(layer()->spline.points.size(), 5);
        act("delete")->trigger();
        QCOMPARE(layer()->spline.points.size(), 4);

        // Feather on one point leaves the others alone.
        click({200, 50});
        QCOMPARE(app->selectedPoints.size(), 1);
        app->setPointFeather(20);
        int soft = 0;
        for (auto& p : layer()->spline.at(app->frame())) soft += p.feather == 20;
        QCOMPARE(soft, 1);
        act("undo")->trigger();
        for (auto& p : layer()->spline.at(app->frame())) QCOMPARE(p.feather, 0.0);

        // Switching modes keeps everything.
        act("mode")->trigger();
        QCOMPARE(app->mode(), Mode::Simple);
        act("mode")->trigger();
        QCOMPARE(app->doc.clip()->layers.size(), 1);
        QCOMPARE(app->doc.clip()->layers[0].spline.points.size(), 4);
    }
    void penCurvesAndShapes() {
        app->setMode(Mode::Advanced);
        app->setTool(Tool::Ellipse);
        drag(centre(0) - QPointF(R, R), centre(0) + QPointF(R, R));
        QVERIFY(layer());
        QVERIFY(iouAlpha(MaskRenderer::renderLayer(app->doc.clip()->layers, *layer(), 0, {W, H}, 1, {}), 0) > 0.95);
        app->setTool(Tool::Pen);
        drag({200, 60}, {220, 60});
        drag({260, 120}, {260, 140});
        QTest::keyClick(win.get(), Qt::Key_Return);
        QVERIFY(!v->penActive());
        QVERIFY(!layer()->spline.closed);
        QCOMPARE(layer()->spline.points.size(), 2);
    }
    void planarTrackFollows() {
        app->setMode(Mode::Advanced);
        app->setTool(Tool::Ellipse);
        drag(centre(0) - QPointF(R, R), centre(0) + QPointF(R, R));
        act("trackForward")->trigger();
        QTRY_VERIFY_WITH_TIMEOUT(layer()->track.lastKey() == N - 1, 20000);
        QTRY_VERIFY(!app->tracker.isRunning());
        const double o = iouAlpha(MaskRenderer::renderLayer(app->doc.clip()->layers, *layer(), N - 1, {W, H}, 1, {}), N - 1);
        QVERIFY2(o > 0.93, qPrintable(QString::number(o)));
    }
    void trackBothWays() {
        app->setMode(Mode::Advanced);
        app->setFrame(12);
        QTRY_COMPARE(app->shownFrame(), 12);
        app->setTool(Tool::Ellipse);
        drag(centre(12) - QPointF(R, R), centre(12) + QPointF(R, R));
        act("track")->trigger();
        QTRY_COMPARE_WITH_TIMEOUT(layer()->track.size(), N, 20000);
        for (int f : {0, N - 1}) QVERIFY(iouAlpha(MaskRenderer::renderLayer(app->doc.clip()->layers, *layer(), f, {W, H}, 1, {}), f) > 0.93);
        act("undo")->trigger();  // one step removes the whole track
        QVERIFY(layer()->track.isEmpty());
    }
    void cancelledTrackLeavesNothing_data() {
        QTest::addColumn<bool>("undo");
        QTest::newRow("undo") << true;
        QTest::newRow("clear") << false;
    }
    void cancelledTrackLeavesNothing() {
        QFETCH(bool, undo);
        app->addSpline(shape::ellipse({60, 66, 60, 60}, 0), "Ellipse");
        int shown = -1;  // length of the progress bar; 0 hides it
        connect(app.get(), &App::progress, this, [&](QString, int, int total, QString) { shown = total; });
        app->trackMotion(TrackMethod::Planar, PlanarModel::Translation, N - 1);
        QTest::qSleep(300);  // no events are handled here, so results pile up in the queue at any speed
        if (undo) act("undo")->trigger(); else app->clearTrack();
        QTRY_VERIFY(!app->tracker.isRunning());
        QTest::qWait(50);
        QVERIFY(layer()->track.isEmpty());
        QCOMPARE(shown, 0);
        app->setFrame(0);  // tracking had moved on
        app->trackMotion(TrackMethod::Planar, PlanarModel::Translation, N - 1);  // and a new track still works
        QTRY_COMPARE_WITH_TIMEOUT(layer()->track.size(), N, 20000);
    }
    void escapeDuringDragKeepsUndo() {
        app->setMode(Mode::Advanced);
        app->setTool(Tool::Select);
        app->addSpline(shape::rectangle({60, 60, 80, 60}, 0), "Rectangle");
        app->doc.setSaved(app->doc.path());
        QTest::mousePress(v, Qt::LeftButton, {}, at({60, 60}));
        for (int i = 1; i < 9; ++i) QTest::mouseMove(v, at(QPointF(60 - i * 3, 60)));
        act("stop")->trigger();
        QTest::mouseRelease(v, Qt::LeftButton, {}, at({36, 60}));
        QVERIFY(!app->doc.inGesture());
        QVERIFY(app->doc.isModified());
        act("undo")->trigger();
        QCOMPARE(layer()->spline.at(0)[0].p, QPointF(60, 60));
    }
    void exportNeverOverwritesSource_data() {
        QTest::addColumn<QString>("name");
        QTest::addColumn<bool>("refused");
        QTest::newRow("pattern") << "shot_####.png" << true;
        QTest::newRow("new name") << "matte_####.png" << false;
    }
    void exportNeverOverwritesSource() {
        QFETCH(QString, name);
        QFETCH(bool, refused);
        QDir().mkpath(dir.filePath("plate"));
        write(dir.filePath("plate/shot_####.png"), "png", 3);
        win->importFiles({dir.filePath("plate/shot_0001.png")});
        QCOMPARE(app->doc.project().clips.size(), 2);
        app->doc.setActiveClip(app->doc.project().clips[0].id);  // the images belong to another clip
        ExportDialog d(*app);
        for (auto* b : d.findChildren<QComboBox*>())
            if (const int i = b->findData("png"); i >= 0) b->setCurrentIndex(i);
        d.findChild<QLineEdit*>({}, Qt::FindDirectChildrenOnly)->setText(dir.filePath("plate/" + name));
        QString said;
        QTimer::singleShot(200, this, [&] {
            if (auto* m = qobject_cast<QMessageBox*>(QApplication::activeModalWidget())) said = m->text(), m->reject();
        });
        static_cast<QDialog&>(d).accept();
        QCOMPARE(d.result() == QDialog::Rejected, refused);
        QCOMPARE(said.contains("overwrite the source"), refused);
    }
    void idleMeansIdle() {
        QTest::qWait(500);
        QSignalSpy shown(app.get(), &App::presented), decoded(&app->frames, &FrameServer::frameReady);
        QTest::qWait(500);
        QCOMPARE(shown.size(), 0);
        QCOMPARE(decoded.size(), 0);
    }
    void playbackAndTimeline() {
        act("play")->trigger();
        QVERIFY(app->playing());
        QTRY_VERIFY(app->shownFrame() > 5);
        act("play")->trigger();
        QVERIFY(!app->playing());
        act("last")->trigger();
        QCOMPARE(app->frame(), N - 1);
        act("first")->trigger();
        QCOMPARE(app->frame(), 0);
    }
    void returnConfirmsTyping() {  // Return is also a shortcut
        app->setMode(Mode::Advanced);
        app->addSpline(shape::rectangle({50, 40, 100, 80}, 0), "Shape");
        QDoubleSpinBox* feather = nullptr;
        for (auto* s : win->findChildren<QDoubleSpinBox*>())
            for (auto* l : s->parentWidget()->findChildren<QLabel*>())
                if (l->text() == "Feather") feather = s;
        QVERIFY(feather);
        feather->setFocus();
        feather->selectAll();
        QTest::keyClicks(feather, "40");
        QCOMPARE(layer()->feather, 0.0);
        QTest::keyClick(feather, Qt::Key_Return);
        QCOMPARE(layer()->feather, 40.0);
    }
    void frameChangeWhileMatteRenders() {  // a still shape shares one matte between frames
        app->setMode(Mode::Advanced);
        for (int i = 0; i < 20; ++i) {
            QTRY_VERIFY(app->frames.has(i, app->effectiveDiv()) && app->frames.has((i + 7) % N, app->effectiveDiv()));
            app->setFrame(i);
            app->addSpline(shape::rectangle({10.0 + i, 10, 200, 150}, i), "Shape");
            app->setFrame((i + 7) % N);
            QTRY_COMPARE_WITH_TIMEOUT(app->shownFrame(), (i + 7) % N, 2000);
        }
    }
    void soundSettingIsKept() {
        QVERIFY(app->sound());
        act("sound")->trigger();
        QVERIFY(!app->sound());
        QCOMPARE(app->settings.value("sound").toBool(), false);
        act("play")->trigger();  // plays whether or not this machine has a sound device
        act("sound")->trigger();
        QTRY_VERIFY(app->frame() > 2);
        act("play")->trigger();
        QVERIFY(app->sound() && !app->playing());
    }
    void saveReopenAndExport() {
        click(centre(0));
        QTRY_VERIFY(layer() && layer()->masks.contains(0));
        act("track")->trigger();
        QTRY_COMPARE_WITH_TIMEOUT(layer()->masks.size(), N, 30000);
        QString e;
        const QString p = dir.filePath("p.rotoforge");
        app->recovery->saveNow();
        app->recovery->waitForSave();
        QVERIFY(app->recovery->isCurrent());
        QVERIFY2(app->saveProject(p, &e), qPrintable(e));
        QVERIFY(!app->doc.isModified());
        QVERIFY(QDir(dir.filePath("data/recovery")).entryList({"*.rotoforge"}).isEmpty());  // it would be older than the save
        app->newProject();
        QVERIFY(!app->doc.clip());
        QVERIFY2(app->openProject(p, &e), qPrintable(e));
        QCOMPARE(app->doc.clip()->layers[0].masks.size(), N);

        ExportSettings s;
        s.path = dir.filePath("out.mov");
        s.formatId = "prores4444";
        s.first = 0;
        s.last = N - 1;
        QSignalSpy done(&app->exporter, &Exporter::finished);
        app->exporter.start(*app->doc.clip(), s, false);
        QTRY_COMPARE_WITH_TIMEOUT(done.size(), 1, 30000);
        QVERIFY2(done[0][0].toBool(), qPrintable(done[0][1].toString()));
        VideoReader r(s.path, false);
        QCOMPARE(r.info().frameCount, N);
        QVERIFY(r.info().hasAlpha);
    }
    void toolKeysAndWorkspace() {
        QTest::keyClick(win.get(), Qt::Key_B);
        QCOMPARE(app->tool(), Tool::Brush);
        QTest::keyClick(win.get(), Qt::Key_X);
        QVERIFY(app->negative);
        QTest::keyClick(win.get(), Qt::Key_X);
        // The same key means another tool in the other mode, and keys can be changed.
        QTest::keyClick(win.get(), Qt::Key_R);
        QCOMPARE(app->tool(), Tool::Box);
        app->setMode(Mode::Advanced);
        QTest::keyClick(win.get(), Qt::Key_R);
        QCOMPARE(app->tool(), Tool::Rect);
        act("toolAdvanced_ellipse")->setShortcut(QKeySequence("J"));
        QTest::keyClick(win.get(), Qt::Key_J);
        QCOMPARE(app->tool(), Tool::Ellipse);
        QVERIFY(act("toolAdvanced_ellipse")->toolTip().contains("(J)"));
        app->setMode(Mode::Simple);
        auto* d = win->findChild<QDockWidget*>("Timeline");
        d->hide();
        act("reset")->trigger();
        QVERIFY(d->isVisible());
        // No two commands share a shortcut, in either mode.
        for (Mode m : {Mode::Simple, Mode::Advanced}) {
            app->setMode(m);
            QHash<QString, QString> used;
            for (auto* a : win->findChildren<QAction*>()) {
                const QString k = a->shortcut().toString();
                if (k.isEmpty() || (a->property("mode").isValid() && !a->isEnabled())) continue;
                QVERIFY2(!used.contains(k), qPrintable(k + ": " + used.value(k) + " / " + a->text()));
                used[k] = a->text();
            }
        }
    }
};
int main(int argc, char** argv) {
    QSurfaceFormat f;
    f.setVersion(3, 3);
    f.setProfile(QSurfaceFormat::CoreProfile);
    QSurfaceFormat::setDefaultFormat(f);
    QApplication app(argc, argv);
    TestUi t;
    return QTest::qExec(&t, argc, argv);
}
#include "test_ui.moc"
