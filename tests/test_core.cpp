#include <QtTest>
#include "ai/Backend.h"
#include <opencv2/imgproc.hpp>
#include "mask/Check.h"
#include "mask/Render.h"
#include "media/VideoReader.h"
#include "mask/Shape.h"
#include "project/Document.h"
#include "project/ProjectFile.h"
#include "project/Recovery.h"
#include "track/Tracker.h"
#include "HttpServer.h"
#include "ui/ModelStore.h"
#include "ui/Updater.h"
using namespace roto;

static double area(const cv::Mat& m) { return cv::sum(m)[0]; }
static Layer splineLayer(const Spline& s) { Layer l; l.spline = s; return l; }
static Clip demoClip() { Clip c; c.media.path = "/x/a.mov"; c.media.width = 200; c.media.height = 100; c.media.frameCount = 50; c.outFrame = 49; return c; }

class TestCore : public QObject {
    Q_OBJECT
private slots:
    void rasterAreaMatchesGeometry() {
        QVector<Layer> ls{splineLayer(shape::ellipse({50, 20, 80, 60}, 0))};
        auto m = MaskRenderer::render(ls, 0, {200, 100}, 1, {}, false);
        QVERIFY(std::abs(area(m->alpha) - M_PI * 40 * 30) < 15);
        auto half = MaskRenderer::render(ls, 0, {100, 50}, 0.5, {}, false);
        QVERIFY(std::abs(area(half->alpha) * 4 - M_PI * 40 * 30) < 30);
    }
    void interpolation() {
        PointTrack t;
        t.keys[0] = {{0, 0}, {}, {}, Interp::Linear};
        t.keys[10] = {{100, 50}, {}, {}, Interp::Hold};
        t.keys[20] = {{0, 0}, {}, {}, Interp::Smooth};
        QCOMPARE(t.at(5).p, QPointF(50, 25));
        QCOMPARE(t.at(15).p, QPointF(100, 50));
        QCOMPARE(t.at(20).p, QPointF(0, 0));
        QCOMPARE(t.at(99).p, QPointF(0, 0));
        QCOMPARE(t.at(-3).p, QPointF(0, 0));
    }
    void insertPointKeepsShapeOnEveryKey() {
        Spline s = shape::ellipse({10, 10, 100, 60}, 0);
        Spline other = shape::ellipse({40, 20, 60, 70}, 0);
        for (int i = 0; i < 4; ++i) s.points[i].keys[12] = other.points[i].keys[0];
        Spline t = s;
        shape::insertPoint(t, 1, 0.3, 0);
        QCOMPARE(t.points.size(), 5);
        for (int f : {0, 12}) {
            auto a = MaskRenderer::render({splineLayer(s)}, f, {200, 100}, 1, {}, false);
            auto b = MaskRenderer::render({splineLayer(t)}, f, {200, 100}, 1, {}, false);
            QVERIFY2(cv::norm(a->alpha, b->alpha, cv::NORM_INF) < 0.08, qPrintable(QString("%1 %2").arg(cv::norm(a->alpha, b->alpha, cv::NORM_INF)).arg(cv::norm(a->alpha, b->alpha, cv::NORM_L1))));
        }
    }
    void pointFeatherVariesAlongTheEdge() {
        Spline s = shape::rectangle({60, 60, 80, 80}, 0);
        const auto hard = MaskRenderer::render({splineLayer(s)}, 0, {200, 200}, 1, {}, false)->alpha.clone();
        // Soften the left side only (corners 0 and 3).
        for (int i : {0, 3}) s.points[i].keys[0].feather = 16;
        const auto a = MaskRenderer::render({splineLayer(s)}, 0, {200, 200}, 1, {}, false)->alpha.clone();
        auto at = [&](int x, int y) { return double(a.at<float>(y, x)); };
        QVERIFY(std::abs(at(60, 100) - 0.5) < 0.06);                  // the edge itself stays put
        QVERIFY(std::abs(at(52, 100) - 0.17) < 0.04);                 // one sigma out, as for the layer's feather
        QVERIFY(std::abs(at(67, 100) - 0.83) < 0.04);
        QCOMPARE(at(139, 100), 1.0);                                  // the right side is still hard
        QCOMPARE(at(140, 100), 0.0);
        for (int x = 30; x < 90; ++x) QVERIFY(at(x + 1, 100) >= at(x, 100) - 1e-4);
        // Equal feather all round matches the layer's feather, including at half size.
        Spline e = shape::ellipse({40, 40, 120, 120}, 0);
        Layer uniform = splineLayer(e);
        uniform.feather = 12;
        for (auto& p : e.points) p.keys[0].feather = 12;
        for (double k : {1.0, 0.5}) {
            const QSize z(int(200 * k), int(200 * k));
            const auto x = MaskRenderer::render({splineLayer(e)}, 0, z, k, {}, false), y = MaskRenderer::render({uniform}, 0, z, k, {}, false);
            QVERIFY2(cv::norm(x->alpha, y->alpha, cv::NORM_INF) < 0.06, qPrintable(QString::number(cv::norm(x->alpha, y->alpha, cv::NORM_INF))));
        }
        // An open stroke softens too, and a shape partly outside the frame does not fail.
        s.closed = false;
        QVERIFY(MaskRenderer::render({splineLayer(s)}, 0, {200, 200}, 1, {}, false)->alpha.at<float>(50, 100) > 0);
        Spline out = shape::rectangle({-500, -40, 620, 300}, 0);
        for (auto& p : out.points) p.keys[0].feather = 30;
        const auto o = MaskRenderer::render({splineLayer(out)}, 0, {200, 200}, 1, {}, false)->alpha;
        QVERIFY(o.at<float>(100, 20) > 0.99f && o.at<float>(100, 190) < 0.01f);
        QVERIFY(std::abs(o.at<float>(100, 120) - 0.5f) < 0.06f);
        QVERIFY(cv::norm(hard, a, cv::NORM_INF) > 0.3);
    }
    void blendOperations() {
        Layer a = splineLayer(shape::rectangle({0, 0, 100, 100}, 0)), b = splineLayer(shape::rectangle({50, 0, 100, 100}, 0));
        auto run = [&](BlendOp op) { b.op = op; return area(MaskRenderer::render({a, b}, 0, {200, 100}, 1, {}, false)->alpha); };
        QCOMPARE(run(BlendOp::Add), 15000.0);
        QCOMPARE(run(BlendOp::Subtract), 5000.0);
        QCOMPARE(run(BlendOp::Intersect), 5000.0);
        QCOMPARE(run(BlendOp::Difference), 10000.0);
        a.op = BlendOp::Subtract;  // first in the stack: cuts from a full matte
        QCOMPARE(area(MaskRenderer::render({a}, 0, {200, 100}, 1, {}, false)->alpha), 10000.0);
    }
    void groupsAreCompositedAsOne() {
        Layer g; g.kind = LayerKind::Group; g.op = BlendOp::Subtract;
        Layer base = splineLayer(shape::rectangle({0, 0, 200, 100}, 0));
        Layer a = splineLayer(shape::rectangle({0, 0, 100, 100}, 0)), b = splineLayer(shape::rectangle({50, 0, 50, 100}, 0));
        a.parentId = b.parentId = g.id;
        b.op = BlendOp::Subtract;
        QCOMPARE(area(MaskRenderer::render({base, g, a, b}, 0, {200, 100}, 1, {}, false)->alpha), 15000.0);
    }
    void edgeControls() {
        cv::Mat a = MaskRenderer::render({splineLayer(shape::ellipse({60, 10, 80, 80}, 0))}, 0, {200, 100}, 1, {}, false)->alpha;
        for (double px : {-6.0, -0.5, 0.5, 4.0}) {
            const double r = std::sqrt(area(MaskRenderer::offsetEdge(a, px)) / M_PI);
            QVERIFY2(std::abs(r - (40 + px)) < 0.35, qPrintable(QString("offset %1 gave radius %2").arg(px).arg(r)));
        }
        for (double s : {1.0, 2.9, 3.1, 8.0}) QVERIFY(std::abs(area(MaskRenderer::blur(a, s)) / area(a) - 1) < 0.03);
    }
    void refinementSnapsToImageEdge() {
        cv::Mat img(100, 200, CV_8UC4, cv::Scalar(30, 30, 30, 255)), rough = cv::Mat::zeros(100, 200, CV_32F), want = rough.clone();
        img(cv::Rect(100, 0, 100, 100)).setTo(cv::Scalar(220, 200, 180, 255));
        want(cv::Rect(100, 0, 100, 100)).setTo(1);
        rough(cv::Rect(103, 0, 97, 100)).setTo(1);  // three pixels off
        const cv::Mat r = MaskRenderer::refineEdges(rough, img, 10, 0.5);
        QVERIFY(r.at<float>(50, 98) < 0.02f && r.at<float>(50, 101) > 0.7f);
        QVERIFY(cv::norm(r, want, cv::NORM_L1) < 0.6 * cv::norm(rough, want, cv::NORM_L1));
    }
    void refiningOnlyTheObjectChangesNothing() {
        for (const cv::Size z : {cv::Size(960, 540), cv::Size(641, 540)})
            for (double radius : {2.0, 6.0, 20.0}) {
                cv::Mat img(z, CV_8UC4), small = cv::Mat::zeros(z, CV_32F);
                cv::randu(img, 0, 255);
                cv::ellipse(small, {330, 260}, {30, 55}, 20, 0, 360, cv::Scalar(1), -1);
                cv::GaussianBlur(small, small, {}, 1.5);
                cv::Mat spread = small.clone();  // specks in two corners force the whole frame through the filter
                spread.at<float>(0, 0) = spread.at<float>(z.height - 1, z.width - 1) = 1;
                const cv::Rect middle(150, 100, 360, 330);
                const cv::Mat a = MaskRenderer::refineEdges(small, img, radius, 0.5), b = MaskRenderer::refineEdges(spread, img, radius, 0.5);
                QVERIFY(cv::countNonZero(a(middle)) > 1000);
                QCOMPARE(cv::countNonZero(a(middle) != b(middle)), 0);
                QCOMPARE(cv::countNonZero(a), cv::countNonZero(a(middle)));
            }
    }
    void gpuMattesMatchCpu() {
        MaskRenderer::setUseOpenCL(true);
        if (!MaskRenderer::usesOpenCL()) QSKIP("No OpenCL device");
        cv::Mat field(128, 224, CV_8U, cv::Scalar(0)), rgba(540, 960, CV_8UC4);
        cv::circle(field, {110, 64}, 40, 255, -1, cv::LINE_AA);
        cv::randu(rgba, 0, 90);
        cv::circle(rgba, {478, 268}, 165, {200, 180, 90, 255}, -1, cv::LINE_AA);
        Layer l;
        l.kind = LayerKind::Object;
        l.masks[0] = makeMask(field);
        for (double radius : {0.0, 2.0, 12.0})
            for (double smooth : {0.0, 9.0}) {
                l.refineRadius = radius;
                l.smooth = smooth;
                l.feather = smooth;
                auto draw = [&](bool gpu) { MaskRenderer::setUseOpenCL(gpu); return MaskRenderer::render({l}, 0, {960, 540}, 1, [&] { return rgba; }, false)->alpha.clone(); };
                const cv::Mat c = draw(false), g = draw(true);
                QVERIFY(MaskRenderer::usesOpenCL());  // did not fall back
                const double d = cv::norm(c, g, cv::NORM_INF);
                QVERIFY2(d < 0.012, qPrintable(QString("radius %1, smooth %2: %3").arg(radius).arg(smooth).arg(d)));
            }
        MaskRenderer::setUseOpenCL(false);
    }
    void renderKeyChangesOnlyWhenPixelsDo() {
        Layer l = splineLayer(shape::rectangle({0, 0, 50, 50}, 0));
        QVector<Layer> ls{l};
        const size_t k = MaskRenderer::key(ls, 0, {200, 100});
        QCOMPARE(MaskRenderer::key(ls, 7, {200, 100}), k);  // static shape: frames share one matte
        ls[0].feather = 3;
        QVERIFY(MaskRenderer::key(ls, 0, {200, 100}) != k);
    }
    void linkedAndParentedMotion() {
        Layer a = splineLayer(shape::rectangle({0, 0, 10, 10}, 0)), b = a, g;
        b.id = "b";
        g.kind = LayerKind::Group;
        a.track[5] = QTransform::fromTranslate(20, 0);
        g.track[5] = QTransform::fromTranslate(0, 30);
        b.linkId = a.id;
        b.parentId = g.id;
        QVector<Layer> ls{g, a, b};
        QCOMPARE(effectiveTrack(ls, ls[2], 5).map(QPointF(0, 0)), QPointF(20, 30));
        QVERIFY(dependsOn(ls, b.id, a.id));
        QVERIFY(!dependsOn(ls, a.id, b.id));
    }
    void maskToSpline() {
        cv::Mat a = MaskRenderer::render({splineLayer(shape::ellipse({50, 10, 100, 80}, 0))}, 0, {200, 100}, 1, {}, false)->alpha;
        const auto s = shape::fromMask(a, 1.5, 3);
        QCOMPARE(s.size(), 1);
        QVERIFY(s[0].points.size() < 40);
        cv::Mat b = MaskRenderer::render({splineLayer(s[0])}, 3, {200, 100}, 1, {}, false)->alpha;
        QVERIFY(std::abs(area(b) / area(a) - 1) < 0.03);
    }
    void trackerSolve() {
        TrackPoint p{"1", {{0, {10, 10}}, {1, {13, 14}}}}, q{"2", {{0, {20, 10}}, {1, {23, 14}}}};
        QCOMPARE(solveTrackers({p}, 0)[1].map(QPointF(0, 0)), QPointF(3, 4));
        const QPointF m = solveTrackers({p, q}, 0)[1].map(QPointF(0, 0));
        QVERIFY(QLineF(m, QPointF(3, 4)).length() < 1e-3);
    }

    void undoRestoresAndMerges() {
        Document d;
        Project p; p.clips = {demoClip()}; p.activeClip = p.clips[0].id;
        d.reset(p, {});
        Layer l = splineLayer(shape::rectangle({0, 0, 50, 50}, 0));
        d.edit("Add", [&](Clip& c) { c.layers.push_back(l); });
        for (int i = 1; i <= 5; ++i) d.edit("Feather", [&](Clip& c) { c.layers[0].feather = i; }, "feather");
        QCOMPARE(d.undo().count(), 2);
        d.undo().undo();
        QCOMPARE(d.clip()->layers[0].feather, 0.0);
        d.undo().redo();
        QCOMPARE(d.clip()->layers[0].feather, 5.0);
        d.undo().undo(); d.undo().undo();
        QVERIFY(d.clip()->layers.isEmpty());
    }
    void undoKeepsTrackingThatFinishedLater() {
        Document d;
        Clip c = demoClip();
        Layer o; o.kind = LayerKind::Object; o.prompts[0].points = {{{5, 5}, true}};
        c.layers = {o};
        Project p; p.clips = {c}; p.activeClip = c.id;
        d.reset(p, {});
        d.edit("Feather", [&](Clip& k) { k.layers[0].feather = 4; });
        const MaskPtr m = makeMask(cv::Mat(4, 4, CV_8U, cv::Scalar(200)));
        QVERIFY(d.applyMask(c.id, o.id, 7, m, o.promptsHash(), 0));
        QVERIFY(!d.applyMask(c.id, o.id, 8, m, o.promptsHash() + 1, 0));  // stale result
        d.undo().undo();
        QCOMPARE(d.clip()->layers[0].feather, 0.0);
        QCOMPARE(d.clip()->layers[0].masks.value(7), m);
    }
    void projectRoundTrip() {
        QTemporaryDir t;
        Clip c = demoClip();
        c.media.rotation = 3;
        Layer s = splineLayer(shape::ellipse({10, 10, 50, 50}, 3));
        s.spline.points[1].keys[3].feather = 7.5;
        s.track[4] = QTransform(1, 0.1, 0.001, 0, 1, 0, 5, 6, 1);
        s.op = BlendOp::Intersect;
        Layer o; o.kind = LayerKind::Object; o.name = "Ünï";
        cv::Mat f(20, 30, CV_8U);
        cv::randu(f, 0, 255);
        o.masks[2] = o.masks[3] = makeMask(f, 0.5f, "pic");
        c.checkedVersion = "v7";
        o.stale = {3};
        o.prompts[2].strokes = {{{{1, 2}, {3, 4}}, 8, false, true}};
        o.prompts[2].box = {1, 2, 3, 4};
        o.prompts[2].base = o.masks[2];
        c.layers = {s, o};
        c.versions = {{"v1", "now", c.layers}};
        Project p, q; p.clips = {c}; p.activeClip = c.id;
        const QString path = t.filePath("a.rotoforge");
        QString err;
        QVERIFY2(ProjectFile::save(p, path, &err), qPrintable(err));
        QVERIFY2(ProjectFile::load(path, q, &err), qPrintable(err));
        const Layer &s2 = q.clips[0].layers[0], &o2 = q.clips[0].layers[1];
        QCOMPARE(s2.track[4], s.track[4]);
        QCOMPARE(s2.op, s.op);
        QCOMPARE(s2.spline.points[1], s.spline.points[1]);
        QCOMPARE(o2.name, o.name);
        QCOMPARE(o2.stale, o.stale);
        QCOMPARE(o2.masks[2], o2.masks[3]);  // shared masks are stored once
        QCOMPARE(cv::norm(o2.masks[2]->field, f, cv::NORM_INF), 0.0);
        QCOMPARE(o2.masks[2]->confidence, 0.5f);
        QCOMPARE(o2.masks[2]->picture, QByteArray("pic"));
        QCOMPARE(q.clips[0].checkedVersion, QString("v7"));
        QCOMPARE(o2.prompts[2].strokes, o.prompts[2].strokes);
        QCOMPARE(o2.prompts[2].base, o2.masks[2]);
        QCOMPARE(q.clips[0].versions.size(), 1);
        QCOMPARE(q.clips[0].media.rotation, 3);
        // Damaged files are refused, never half-loaded.
        QFile file(path);
        QVERIFY(file.open(QIODevice::ReadWrite));
        file.resize(file.size() - 40);
        file.close();
        QVERIFY(!ProjectFile::load(path, q, &err));
    }
    void suspiciousMasksAreFound() {
        auto disc = [](double x, double y, double r, float confidence = 1) {
            cv::Mat m = cv::Mat::zeros(180, 320, CV_8U);
            if (r > 0) cv::circle(m, cv::Point2d(x, y), cvRound(r), 255, -1);
            return makeMask(m, confidence);
        };
        Layer l;
        l.kind = LayerKind::Object;
        l.prompts[0].points = {{{60, 90}, true}};
        for (int f = 0; f < 30; ++f) l.masks[f] = disc(60 + 5 * f, 90, 25 + 0.5 * f);
        QCOMPARE(checkMasks(l).keys(), QList<int>());  // steady motion and growth are fine
        auto with = [&](std::function<void(Layer&)> change) { Layer x = l; change(x); return checkMasks(x).keys(); };
        QCOMPARE(with([&](Layer& x) { x.masks[12] = disc(120, 90, 50); }), QList<int>{12});   // one bad frame, and not the good one after it
        QCOMPARE(with([&](Layer& x) { for (int f = 12; f < 30; ++f) x.masks[f] = disc(60 + 5 * f, 90, 60); }), QList<int>{12});
        QCOMPARE(with([&](Layer& x) { for (int f = 12; f < 30; ++f) x.masks[f] = disc(5 * f - 10, 40, 25 + 0.5 * f); }), QList<int>{12});
        QCOMPARE(with([&](Layer& x) { for (int f = 12; f < 30; ++f) x.masks[f] = disc(0, 0, -1); }), QList<int>{12});   // vanishes in mid-picture
        QCOMPARE(with([&](Layer& x) { x.masks[20] = disc(160, 90, 35, 0.4f); }), QList<int>{20});
        QCOMPARE(with([&](Layer& x) { x.masks[12] = disc(120, 90, 50, 0.4f); x.prompts[12].points = {{{120, 90}, true}}; }).contains(12), false);  // the user knows best
        // Tracked backward from the last frame, the wrong side of a jump is the earlier one.
        QCOMPARE(with([&](Layer& x) { x.prompts.clear(); x.prompts[29].points = {{{200, 90}, true}}; for (int f = 0; f < 12; ++f) x.masks[f] = disc(60 + 5 * f, 90, 60); }), QList<int>{11});
        // Leaving the picture is not a mistake.
        Layer out;
        for (int f = 0; f < 30; ++f) out.masks[f] = disc(200 + 8 * f, 90, 25);
        QCOMPARE(checkMasks(out).keys(), QList<int>());
        // A dispute ends once the mask it was about is replaced.
        QCOMPARE(checkMasks(l, {{7, l.masks[7]}}).keys(), QList<int>{7});
        QCOMPARE(checkMasks(l, {{7, l.masks[8]}}).keys(), QList<int>());
        QVERIFY(!masksDisagree(l.masks[7]->field, l.masks[7]->field));
        QVERIFY(masksDisagree(l.masks[7]->field, disc(95, 40, 28)->field));
    }
    void crashRecovery() {
        QTemporaryDir t;
        Document d;
        Project p; p.clips = {demoClip()};
        d.reset(p, "/orig.rotoforge");
        d.markModified();
        QString crashed;
        {
            Recovery r(d, t.path());
            r.saveNow();
            r.waitForSave();
            QCOMPARE(r.orphans().size(), 0);  // its own file is not an orphan
            const auto f = QDir(t.path()).entryList({"*.rotoforge"});
            QCOMPARE(f.size(), 1);
            crashed = t.filePath("crashed.rotoforge");  // what a killed process leaves behind
            QVERIFY(QFile::copy(t.filePath(f[0]), crashed));
        }
        QCOMPARE(QDir(t.path()).entryList({"*.rotoforge"}).size(), 1);  // clean exit tidied up
        Recovery r(d, t.path());
        QCOMPARE(r.orphans().size(), 1);
        Project q;
        QVERIFY(ProjectFile::load(r.orphans()[0].file, q, nullptr));
        Recovery::discard(r.orphans()[0]);
        QCOMPARE(r.orphans().size(), 0);
    }
    void failedAutosaveIsTriedAgain() {
        QTemporaryDir t;
        const QString dir = t.filePath("recovery");
        Document d;
        Project p; p.clips = {demoClip()};
        d.reset(p, "/orig.rotoforge");
        d.markModified();
        Recovery r(d, dir);
        const QStringList locks = QDir(dir).entryList({"*.lock"}, QDir::Files);
        QCOMPARE(locks.size(), 1);
        const QString target = dir + "/" + QFileInfo(locks[0]).completeBaseName() + ".rotoforge";
        QVERIFY(QDir().mkdir(target));  // a folder in the way makes the save fail, as a full disk would
        r.saveNow();
        r.waitForSave();
        QVERIFY(!r.isCurrent());
        QVERIFY(QDir().rmdir(target));
        r.saveNow();  // nothing was edited in between
        r.waitForSave();
        QVERIFY(r.isCurrent());
        QCOMPARE(QDir(dir).entryList({"*.rotoforge"}).size(), 1);
        r.clear();
        QCOMPARE(QDir(dir).entryList({"*.rotoforge"}).size(), 0);
    }
    void gapsInSequences() {
        QStringList l;
        for (int i : {8, 9, 10, 15, 16, 18}) l << QString("/x/a_%1.png").arg(i, 4, 10, QChar('0'));
        QCOMPARE(VideoReader::missingImages(l), "11-14, 17");
        QCOMPARE(VideoReader::missingImages(l.mid(0, 3)), "");
        QCOMPARE(VideoReader::missingImages({"/x/still.png"}), "");
        QCOMPARE(VideoReader::missingImages({}), "");
    }
    void uncertaintyIsNotTransparency() {
        cv::Mat f(40, 40, CV_8U, cv::Scalar(0));
        f(cv::Rect(10, 10, 20, 20)) = 200;
        f.at<uchar>(20, 20) = 130;  // unsure, but deep inside
        f.at<uchar>(3, 3) = 120;    // unsure, but far outside
        f.at<uchar>(9, 15) = 120;   // the edge stays soft
        confineSoftness(f);
        const cv::Mat a = MaskRenderer::fieldToAlpha(f, {40, 40});
        QCOMPARE(a.at<float>(20, 20), 1.f);
        QCOMPARE(a.at<float>(3, 3), 0.f);
        QVERIFY(a.at<float>(9, 15) > 0.1f && a.at<float>(9, 15) < 0.9f);
    }
    void modelsAreInstalledWholeOrNotAtAll() {
        QTemporaryDir t;
        HttpServer web;
        const QStringList names{"encoder.onnx", "decoder.onnx", "memory_attention.onnx", "memory_encoder.onnx", "mask_prompt.onnx", "model.json"};
        QJsonArray assets;
        auto add = [&](const QString& model, const QString& file, const QByteArray& body) {
            const QString name = model + "--" + file;
            web.pages["/" + name.toUtf8()] = body;
            assets.append(QJsonObject{{"name", name}, {"size", body.size()}, {"browser_download_url", web.url("/" + name)},
                                      {"digest", "sha256:" + QString::fromLatin1(QCryptographicHash::hash(body, QCryptographicHash::Sha256).toHex())}});
        };
        for (auto& n : names) add("sam2.1-base-plus-512", n, n == "model.json" ? QByteArray(R"({"name":"Big","backend":"sam2"})") : QByteArray(50000, 'b'));
        for (auto& n : names) add("sam2.1-small", n, QByteArray(20, 's'));
        add("sam2.1-large", "encoder.onnx", "not all files are there");
        add("../sam2.1", "model.json", "a path, not a name");
        web.pages["/models"] = QJsonDocument(QJsonObject{{"assets", assets}}).toJson();

        const QString folder = t.filePath("models");
        ModelStore s(QUrl(web.url("/models")), folder);
        QSignalSpy listed(&s, &ModelStore::listed), done(&s, &ModelStore::installed), bad(&s, &ModelStore::failed);
        s.list();
        QTRY_COMPARE(listed.size(), 1);
        QCOMPARE(s.models().size(), 2);
        QCOMPARE(s.models()[0].name, "SAM 2.1 Small");
        const auto m = s.models()[1];
        QCOMPARE(m.name, "SAM 2.1 Base Plus 512");

        const QByteArray good = std::exchange(web.pages["/sam2.1-base-plus-512--memory_encoder.onnx"], QByteArray(50000, 'x'));
        s.install(m);
        QTRY_COMPARE(bad.size(), 1);
        QVERIFY(!s.isInstalled(m) && findModels({folder}).isEmpty());
        web.pages["/sam2.1-base-plus-512--memory_encoder.onnx"] = good;
        s.install(m);
        QTRY_COMPARE(done.size(), 1);
        QVERIFY(s.isInstalled(m));
        QCOMPARE(findModels({folder}).size(), 1);
        QCOMPARE(findModels({folder})[0].name, "Big");
        QCOMPARE(QDir(s.pathOf(m)).entryList(QDir::Files).size(), 6);
        QFile stale(s.pathOf(m) + "/stale");
        QVERIFY(stale.open(QIODevice::WriteOnly));
        stale.close();
        s.install(m);  // over an older copy
        QTRY_COMPARE(done.size(), 2);
        QVERIFY(s.isInstalled(m) && !stale.exists());
        QCOMPARE(QDir(t.path()).entryList(QDir::Dirs | QDir::NoDotAndDotDot), QStringList{"models"});
        s.remove(m);
        QVERIFY(!s.isInstalled(m) && findModels({folder}).isEmpty());
    }
    void archivesAreUnpacked() {
#ifdef Q_OS_LINUX
        if (QStandardPaths::findExecutable("bsdtar").isEmpty()) QSKIP("Needs bsdtar; the app does this only on Windows");
#endif
        // a/b/one.dll, a/b/two.dll, a/b/two.lib and a/c/three.dll
        const QByteArray zip = QByteArray::fromBase64("UEsDBBQAAAAAAAAAIQCjYeWKCwAAAAsAAAALAAAAYS9iL29uZS5kbGxhL2Ivb25lLmRsbFBLAwQUAAAAAAAAACEAZeJVgQsAAAALAAAACwAAAGEvYi90d28uZGxsYS9iL3R3by5kbGxQSwMEFAAAAAAAAAAhAJ9qiRULAAAACwAAAAsAAABhL2IvdHdvLmxpYmEvYi90d28ubGliUEsDBBQAAAAAAAAAIQCclfafDQAAAA0AAAANAAAAYS9jL3RocmVlLmRsbGEvYy90aHJlZS5kbGxQSwECFAMUAAAAAAAAACEAo2HligsAAAALAAAACwAAAAAAAAAAAAAAgAEAAAAAYS9iL29uZS5kbGxQSwECFAMUAAAAAAAAACEAZeJVgQsAAAALAAAACwAAAAAAAAAAAAAAgAE0AAAAYS9iL3R3by5kbGxQSwECFAMUAAAAAAAAACEAn2qJFQsAAAALAAAACwAAAAAAAAAAAAAAgAFoAAAAYS9iL3R3by5saWJQSwECFAMUAAAAAAAAACEAnJX2nw0AAAANAAAADQAAAAAAAAAAAAAAgAGcAAAAYS9jL3RocmVlLmRsbFBLBQYAAAAABAAEAOYAAADUAAAAAAA=");
        QTemporaryDir t;
        HttpServer web;
        web.pages["/zip"] = zip;
        web.pages["/bad"] = "no archive";
        auto sha = [](const QByteArray& b) { return QString::fromLatin1(QCryptographicHash::hash(b, QCryptographicHash::Sha256).toHex()); };
        ModelStore::Model m{"pack", "Pack", zip.size(), {{"p.zip", sha(zip), QUrl(web.url("/zip")), zip.size(), {"a/b/*.dll"}, 2}}};
        ModelStore s({m}, t.filePath("packs"));
        QSignalSpy done(&s, &ModelStore::installed), bad(&s, &ModelStore::failed);
        s.install(m);
        QTRY_VERIFY(done.size() + bad.size() == 1);
        QVERIFY2(bad.isEmpty(), bad.isEmpty() ? "" : qPrintable(bad[0][0].toString()));
        QCOMPARE(QDir(s.pathOf(m)).entryList(QDir::AllEntries | QDir::NoDotAndDotDot, QDir::Name), (QStringList{"one.dll", "two.dll"}));
        s.remove(m);
        QVERIFY(!s.isInstalled(m));
        m.files[0].url = QUrl(web.url("/bad"));
        m.files[0].sha256 = sha("no archive");
        s.install(m);
        QTRY_COMPARE(bad.size(), 1);
        QVERIFY(!s.isInstalled(m));
    }
    void downloadReplacesOrLeavesAlone() {
        QTemporaryDir t;
        HttpServer web;
        web.pages["/f"] = "new";
        const QString sha = QCryptographicHash::hash("new", QCryptographicHash::Sha256).toHex(), path = t.filePath("f");
        QFile f(path);
        QVERIFY(f.open(QIODevice::WriteOnly) && f.write("old") == 3);
        f.close();
        Download d;
        QSignalSpy saved(&d, &Download::saved), bad(&d, &Download::failed);
        d.save(QUrl(web.url("/f")), path, sha);
        QTRY_COMPARE(saved.size(), 1);
        QVERIFY(f.open(QIODevice::ReadOnly));
        QCOMPARE(f.readAll(), QByteArray("new"));
        f.close();
        QVERIFY(QDir().mkpath(t.filePath("taken/inside")));  // a folder is in the way, so the last step fails
        d.save(QUrl(web.url("/f")), t.filePath("taken"), sha);
        QTRY_COMPARE(bad.size(), 1);
        QCOMPARE(QDir(t.path()).entryList(QDir::AllEntries | QDir::NoDotAndDotDot, QDir::Name), (QStringList{"f", "taken"}));
        QVERIFY(QDir(t.filePath("taken/inside")).exists());
    }
    void updateIsFoundAndChecked() {
        QTemporaryDir t;
        HttpServer web;
        Updater u(QUrl(web.url("/latest")), "0.9.0", t.filePath("update"));
        QSignalSpy found(&u, &Updater::found), none(&u, &Updater::upToDate), bad(&u, &Updater::failed), ready(&u, &Updater::ready);
        u.check();  // nothing published
        QTRY_COMPARE(bad.size(), 1);

        const QByteArray package(300000, 'x'), sha = QCryptographicHash::hash(package, QCryptographicHash::Sha256).toHex();
        for (const char* v : {"0.9.0", "0.8.9", "0.9"}) {
            web.release(v, package, sha, Updater::packageSuffix());
            none.clear();
            u.check();
            QTRY_COMPARE(none.size(), 1);
        }
        QCOMPARE(found.size(), 0);

        web.release("0.10.0", package, sha, Updater::packageSuffix());  // a later version, though earlier in the alphabet
        u.check();
        QTRY_COMPARE(found.size(), 1);
        QCOMPARE(u.release().version, "0.10.0");
        QCOMPARE(u.release().notes, "- Faster **export**");  // not how to install
        u.download();
        QTRY_COMPARE(ready.size(), 1);
        QFile f(ready[0][0].toString());
        QVERIFY(f.open(QIODevice::ReadOnly));
        QCOMPARE(f.readAll(), package);
        f.close();
        QVERIFY(!Updater::install(f.fileName(), false).isEmpty());  // a test program is no installed package

        web.pages["/package"] = QByteArray(300000, 'y');  // not what the release promised
        u.download();
        QTRY_COMPARE(bad.size(), 2);
        QCOMPARE(ready.size(), 1);
        QVERIFY(!QFile::exists(f.fileName() + ".part"));
        QVERIFY(f.open(QIODevice::ReadOnly));
        QCOMPARE(f.readAll(), package);  // the good download is still there

        web.release("1.0.0", package, sha, ".zip");  // nothing for this system: only the page can be offered
        u.check();
        QTRY_COMPARE(found.size(), 2);
        QVERIFY(u.release().download.isEmpty() && !u.release().page.isEmpty());
        web.pages["/latest"] = "<html>";
        u.check();
        QTRY_COMPARE(bad.size(), 3);
    }
};
QTEST_MAIN(TestCore)
#include "test_core.moc"
