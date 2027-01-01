// Runs the real engines on footage with known ground truth. The SAM 2 cases need an exported model:
// set ROTO_TEST_MODEL to its folder (or keep one in models/). They are skipped otherwise.
#include "TestClip.h"
#include <QDir>
#include "ai/AiEngine.h"
#include "mask/Render.h"
#include "track/Tracker.h"
#include "mask/Shape.h"
using namespace roto;
using namespace testclip;

static cv::Mat upscaled(const MaskPtr& m) {
    cv::Mat r;
    cv::resize(m->field, r, {W, H}, 0, 0, cv::INTER_LINEAR);
    return r;
}

class TestAi : public QObject {
    Q_OBJECT
    QTemporaryDir t;
    MediaInfo media;
    QString model;
    QString provider = qEnvironmentVariable("ROTO_TEST_PROVIDER", "Auto");  // what SAM 2 must run on
    Layer object(int frame) {
        Layer l;
        l.kind = LayerKind::Object;
        l.name = "Disc";
        l.prompts[frame].points = {{centre(frame), true}, {{20, 20}, false}};
        return l;
    }
    struct Collected {
        QMap<int, MaskPtr> masks;
        QString error;
        bool done = false, cancelled = false;
    };
    void collect(AiEngine& e, Collected& c) {
        connect(&e, &AiEngine::maskReady, this, [&c](QString, QString, int f, MaskPtr m) { c.masks[f] = m; });
        connect(&e, &AiEngine::segmentFailed, this, [&c](QString s) { c.error = s; });
        connect(&e, &AiEngine::trackFinished, this, [&c](quint64, QString s, bool x) { c.error = s; c.done = true; c.cancelled = x; });
    }
private slots:
    void initTestCase() {
        media = VideoReader(write(t.filePath("clip.mov"), "pngmov")).info();
        model = qEnvironmentVariable("ROTO_TEST_MODEL");
        if (model.isEmpty())
            for (auto& m : findModels({QString(ROTO_SOURCE_DIR) + "/models"}))
                if (!m.dir.contains("random")) { model = m.dir; break; }
    }
    void strokesBecomePoints() {
        FramePrompts p;
        p.strokes = {{{{0, 0}, {100, 0}}, 10, true, false}, {{{0, 0}, {9, 9}}, 10, true, true}};
        const auto q = promptPoints(p, 4);
        QCOMPARE(q.size(), 4);
        QCOMPARE(q[0].pos, QPointF(12.5, 0));
    }

    void segmentAndTrack_data() {
        QTest::addColumn<bool>("sam");
        QTest::addColumn<double>("minIou");
        QTest::newRow("classic") << false << 0.85;
        QTest::newRow("sam2") << true << 0.90;
    }
    void segmentAndTrack() {
        QFETCH(bool, sam);
        QFETCH(double, minIou);
        if (sam && model.isEmpty()) QSKIP("No SAM 2 model; run tools/export_sam2.py");
        FrameCache cache(256 << 20);
        AiEngine e(cache);
        AiOptions o;
        o.provider = provider;
        if (sam) o.modelDir = model, o.cacheDir = t.filePath("cache");
        QSignalSpy loaded(&e, &AiEngine::modelChanged);
        e.setOptions(o);
        QTRY_VERIFY_WITH_TIMEOUT(!loaded.isEmpty() && (loaded.last()[0].toString().startsWith("SAM") == sam), 60000);
        if (sam && provider != "Auto") QCOMPARE(e.device(), provider);
        Collected c;
        collect(e, c);
        Layer l = object(12);
        e.segment("c", media, l, 12);
        QTRY_VERIFY_WITH_TIMEOUT(c.masks.contains(12) || !c.error.isEmpty(), 60000);
        QVERIFY2(c.error.isEmpty(), qPrintable(c.error));
        QVERIFY2(iou(upscaled(c.masks[12]), truth(12)) > minIou, qPrintable(QString("selection IoU %1").arg(iou(upscaled(c.masks[12]), truth(12)))));
        l.masks = c.masks;

        TrackRequest r;
        r.clipId = "c"; r.media = media; r.layers = {l};
        r.start = 12;
        r.first = sam ? 8 : 0;
        r.last = sam ? 18 : N - 1;
        QElapsedTimer clock;
        clock.start();
        e.track(r);
        const int limit = provider == "Auto" ? 180000 : 600000;  // a software GPU is very slow
        QTRY_VERIFY_WITH_TIMEOUT(c.done, limit);
        QVERIFY2(c.error.isEmpty(), qPrintable(c.error));
        double worst = 1, sum = 0;
        for (int f = r.first; f <= r.last; ++f) {
            QVERIFY(c.masks.contains(f));
            const double v = iou(upscaled(c.masks[f]), truth(f));
            QVERIFY(!c.masks[f]->picture.isEmpty());
            QVERIFY2(c.masks[f]->confidence > 0.75f, qPrintable(QString::number(c.masks[f]->confidence)));
            worst = std::min(worst, v);
            sum += v;
        }
        const int n = r.last - r.first;
        qInfo("%s on %s: mean IoU %.3f, worst %.3f, %.2f frames/s", qPrintable(e.backendName()), qPrintable(e.device()), sum / (n + 1), worst, n * 1000.0 / clock.elapsed());
        QVERIFY2(worst > minIou, qPrintable(QString("worst IoU %1").arg(worst)));
    }
    void severalObjectsMatchOneByOne() {
        const QString any = qEnvironmentVariable("ROTO_TEST_MODEL_ANY", model);
        if (any.isEmpty()) QSKIP("No model folder");
        AiOptions o;
        o.modelDir = any;
        o.provider = provider;
        auto b = createBackend(o);
        VideoReader rd(media);
        auto load = [&](int f) { AiFrame a; a.index = f; a.source = media.path; a.fullSize = media.size(); a.frameCount = N; a.rgba = rd.read(f); return a; };
        // Three objects selected on one frame, and one that was also corrected earlier.
        std::vector<FramePrompts> p(4);
        p[0].points = {{centre(5), true}};
        p[1].box = QRectF(10, 10, 60, 50);
        p[2].points = {{{250, 150}, true}, {centre(5), false}};
        p[3].points = {{{30, 150}, true}};
        auto start = [&] {
            std::vector<std::unique_ptr<ObjectState>> s;
            for (size_t i = 0; i < p.size(); ++i) {
                s.push_back(b->newObject());
                if (i == 3) b->segment(load(3), *s[i], p[i]);
                b->begin(load(5), *s[i], b->segment(load(5), *s[i], p[i]), true);
            }
            return s;
        };
        auto together = start(), alone = start();
        std::vector<ObjectState*> ptrs;
        for (auto& x : together) ptrs.push_back(x.get());
        qint64 msTogether = 0, msAlone = 0;
        for (int f : {6, 7, 8}) {
            const AiFrame a = load(f);
            QElapsedTimer t;
            b->track(a, *start()[0], 1);  // so that encoding the frame counts for neither
            t.start();
            const auto many = b->trackMany(a, ptrs, 1);
            msTogether += t.restart();
            QCOMPARE(many.size(), p.size());
            for (size_t i = 0; i < p.size(); ++i) {
                const cv::Mat one = b->track(a, *alone[i], 1);
                QVERIFY2(cv::norm(many[i], one, cv::NORM_INF) <= 2, qPrintable(QString("object %1, frame %2").arg(i).arg(f)));
            }
            msAlone += t.elapsed();
        }
        qInfo("4 objects, 3 frames: %lld ms together, %lld ms one by one", msTogether, msAlone);
    }
    void samNetworkPlumbing() {
        // With any model, random weights included: every path runs and shapes agree.
        const QString any = qEnvironmentVariable("ROTO_TEST_MODEL_ANY", model);
        if (any.isEmpty()) QSKIP("No model folder");
        AiOptions o;
        o.modelDir = any;
        o.provider = provider;
        o.cacheDir = t.filePath("cache2");
        auto b = createBackend(o);
        VideoReader rd(media);
        auto load = [&](int f) { AiFrame a; a.index = f; a.source = media.path; a.fullSize = media.size(); a.frameCount = N; a.rgba = rd.read(f); return a; };
        auto s = b->newObject();
        FramePrompts p = object(5).prompts[5];
        cv::Mat m = b->segment(load(5), *s, p);
        p.strokes = {{{{10, 10}, {60, 60}}, 12, true, true}};
        p.base = makeMask(m);
        m = b->segment(load(5), *s, p);
        QVERIFY(m.at<uchar>(35 * m.rows / H, 35 * m.cols / W) > 200);  // painted pixels are kept
        b->begin(load(5), *s, m, true);
        QCOMPARE(b->track(load(6), *s, 1).type(), CV_8U);
        b->track(load(7), *s, 1);
        b->begin(load(7), *s, m, false);
        b->track(load(6), *s, -1);
        AiFrame again = load(6);
        QVERIFY(!b->needsPixels(again));
        again.rgba.release();
        QVERIFY(!b->track(again, *s, -1).empty());  // served from the feature cache
        auto second = createBackend(o);
        QVERIFY(!second->needsPixels(again));  // and from disk in a new session
    }
    void correctionStopsWhenNothingChanges() {
        FrameCache cache(256 << 20);
        AiEngine e(cache);
        Collected c;
        collect(e, c);
        Layer l = object(4);
        TrackRequest r;
        r.clipId = "c"; r.media = media; r.layers = {l}; r.start = 4; r.last = N - 1;
        e.track(r);
        QTRY_VERIFY_WITH_TIMEOUT(c.done, 60000);
        QVERIFY2(c.error.isEmpty(), qPrintable(c.error));
        r.layers[0].masks = c.masks;
        r.correction = true;
        c = {};
        e.track(r);  // same prompts again: converges after a few frames
        QTRY_VERIFY_WITH_TIMEOUT(c.done, 60000);
        QVERIFY2(c.masks.size() <= 9, qPrintable(QString::number(c.masks.size())));
    }
    void interactiveRequestsPreemptTracking() {
        FrameCache cache(256 << 20);
        AiEngine e(cache);
        QVector<QString> order;
        bool done = false;
        connect(&e, &AiEngine::maskReady, this, [&](QString, QString, int f, MaskPtr, quint64, int, bool i) { order << (i ? "click" : QString::number(f)); });
        connect(&e, &AiEngine::trackFinished, this, [&] { done = true; });
        Layer a = object(0), b = object(0);
        TrackRequest r;
        r.clipId = "c"; r.media = media; r.layers = {a}; r.start = 0; r.last = N - 1;
        e.track(r);
        QTRY_VERIFY(order.size() >= 2);
        e.segment("c", media, b, 0);
        QTRY_VERIFY_WITH_TIMEOUT(done, 60000);
        const int at = order.indexOf("click");
        QVERIFY(at > 0 && at < N - 3);
        QCOMPARE(order.size(), N);  // and the track still covered every frame
    }
    void cancelStopsTracking() {
        FrameCache cache(256 << 20);
        AiEngine e(cache);
        Collected c;
        collect(e, c);
        TrackRequest r;
        r.clipId = "c"; r.media = media; r.layers = {object(0)}; r.last = N - 1;
        const auto id = e.track(r);
        QTRY_VERIFY(!c.masks.isEmpty());
        e.cancelTrack(id);
        QTRY_VERIFY(c.done);
        QVERIFY(c.cancelled);
        QVERIFY(c.masks.size() < N - 1);
    }

    void motionTracking_data() {
        QTest::addColumn<int>("method");
        QTest::addColumn<double>("tolerance");
        QTest::newRow("planar") << int(TrackMethod::Planar) << 0.5;
        QTest::newRow("points") << int(TrackMethod::Points) << 0.5;
        QTest::newRow("shape") << int(TrackMethod::Shape) << 4.0;
    }
    void motionTracking() {
        QFETCH(int, method);
        QFETCH(double, tolerance);
        Layer l;
        const auto c0 = centre(2);
        const double inner = R - 6;  // stay on the disc's own texture
        l.spline = shape::ellipse({c0.x() - inner, c0.y() - inner, 2 * inner, 2 * inner}, 2);
        l.trackers = {{"a", {{2, c0}}}, {"b", {{2, c0 + QPointF(12, 6)}}}};
        l.trackRef = 2;
        MotionRequest r;
        r.media = media; r.layers = {l}; r.layerId = l.id; r.method = TrackMethod(method);
        r.model = PlanarModel::Similarity;
        r.start = 2; r.end = 20;
        FrameCache cache(256 << 20);
        MotionTracker mt(cache);
        QMap<int, QPointF> got;
        bool done = false;
        QString msg;
        connect(&mt, &MotionTracker::transformReady, this, [&](QString, QString, int f, QTransform x) { got[f] = x.map(c0); });
        connect(&mt, &MotionTracker::pointsReady, this, [&](QString, QString, int f, QVector<QPointF> p) { got[f] = p[0]; });
        connect(&mt, &MotionTracker::shapeReady, this, [&](QString, QString, int f, QVector<QPointF> p) { QPointF s; for (auto& q : p) s += q; got[f] = s / p.size(); });
        connect(&mt, &MotionTracker::finished, this, [&](QString m) { done = true; msg = m; });
        mt.start(r);
        QTRY_VERIFY_WITH_TIMEOUT(done, 30000);
        QVERIFY2(msg.isEmpty(), qPrintable(msg));
        QCOMPARE(got.size(), 18);
        double worst = 0;
        for (auto it = got.begin(); it != got.end(); ++it) worst = std::max(worst, QLineF(it.value(), centre(it.key())).length());
        qInfo("worst error %.2f px after 18 frames (90 px of motion)", worst);
        QVERIFY(worst < tolerance);
    }
};
QTEST_MAIN(TestAi)
#include "test_ai.moc"
