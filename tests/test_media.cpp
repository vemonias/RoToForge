#include "TestClip.h"
#include <QProcess>
#include "export/Exporter.h"
#include "mask/Shape.h"
#include "media/AudioReader.h"
#include "media/Av.h"
#include "media/FrameServer.h"
using namespace roto;
using namespace testclip;

class TestMedia : public QObject {
    Q_OBJECT
    QTemporaryDir t;
private slots:
    void readsExactFrames_data() {
        QTest::addColumn<QString>("format");
        QTest::addColumn<QString>("file");
        for (auto& f : outputFormats()) QTest::newRow(qPrintable(f.id)) << f.id << "rt_" + f.id + "." + f.extension;
    }
    // Writes every available format, reads it back in random order and compares pixels.
    void readsExactFrames() {
        QFETCH(QString, format);
        QFETCH(QString, file);
        const bool seq = findFormat(format)->isSequence;
        write(t.filePath(file), format, N, findFormat(format)->bitDepths.first());
        VideoReader r(seq ? t.filePath("rt_" + format + ".0001." + findFormat(format)->extension) : t.filePath(file));
        QCOMPARE(r.info().frameCount, N);
        QCOMPARE(r.info().size(), QSize(W, H));
        if (!seq) QVERIFY(std::abs(r.info().fps() - 23.976) < 0.01);
        const double tol = format == "exr" || format.startsWith("png") || format == "tiff" || format == "qtrle" || format == "ffv1" ? 0.6 : 7;
        for (int f : {0, 17, 3, 4, 23, 22, 10}) {
            const double self = meanDiff(r.read(f), frame(f)), other = meanDiff(r.read(f), frame(f ? f - 1 : 1));
            QVERIFY2(self < tol, qPrintable(QString("frame %1 differs by %2").arg(f).arg(self)));
            QVERIFY(self < other);  // really this frame, not a neighbour
        }
    }
    void halfSizeAndCache() {
        const QString p = write(t.filePath("a.mp4"), "h264");
        FrameCache cache(64 << 20);
        CachedReader r(VideoReader(p).info(), cache, false);
        QCOMPARE(r.get(20, 2, -1).cols, W / 2);
        QVERIFY(cache.contains({VideoReader(p).info().cacheKey(), 12, 2}));  // backwards reads decode a run at once
    }
    void frameServerDelivers() {
        const QString p = write(t.filePath("s.mp4"), "h264");
        FrameServer s(256 << 20);
        s.setSource(VideoReader(p).info());
        s.request(5, 1, 1, 0, N - 1);
        QTRY_VERIFY(s.has(5, 1) && s.has(N - 1, 1));
        QVERIFY(meanDiff(s.cached(5, 1), frame(5)) < 7);
    }
    void replacedFileIsReadAgain() {
        const QString p = write(t.filePath("replaced.mov"), "qtrle", 3);
        FrameCache cache(64 << 20);
        const MediaInfo before = VideoReader(p, false).info();
        CachedReader(before, cache, false).get(0, 1);
        WriterConfig c;
        c.path = p; c.formatId = "qtrle"; c.width = W; c.height = H;
        VideoWriter w(c);
        const cv::Mat grey(H, W, CV_8UC4, cv::Scalar(90, 90, 90, 255));
        w.write(grey);
        w.finish();
        const MediaInfo after = VideoReader(p, false).info();
        QVERIFY(after.version != before.version);
        QVERIFY(meanDiff(CachedReader(after, cache, false).get(0, 1), grey) < 2);
        QCOMPARE(VideoReader::fileVersion(p), after.version);
    }
    void turnsPhoneVideoUpright() {
        const QString p = write(t.filePath("phone.mov"), "qtrle", 3);
        const cv::Mat stored = VideoReader(p, false).read(1);
        QFile f(p);
        QVERIFY(f.open(QIODevice::ReadWrite));
        const QByteArray all = f.readAll();
        QVERIFY(f.seek(all.indexOf("tkhd") + 44));  // the picture's matrix, as an iPhone held upright writes it
        QDataStream s(&f);
        for (qint32 v : {0, 1 << 16, 0, -(1 << 16), 0, 0, H << 16, 0, 1 << 30}) s << v;
        f.close();
        VideoReader r(p, false);
        QCOMPARE(r.info().size(), QSize(H, W));
        cv::Mat want;
        cv::rotate(stored, want, cv::ROTATE_90_CLOCKWISE);
        QCOMPARE(cv::norm(r.read(1), want, cv::NORM_INF), 0.0);
        QCOMPARE(r.read(1, PixelKind::Rgba8, 2).size(), VideoReader::scaledSize({H, W}, 2));
        MediaInfo old = r.info();  // a project made before rotation was read
        old.rotation = 0;
        VideoReader sideways(old, false);
        QCOMPARE(sideways.info().size(), QSize(W, H));
        QCOMPARE(cv::norm(sideways.read(1), stored, cv::NORM_INF), 0.0);
    }
    void keepsSourceTransparency() {
        Layer all;
        all.spline = shape::rectangle({-50, -50, 200, 200}, 0);
        auto at = [&](const cv::Mat& src, const ExportSettings& s, bool linear) {
            const cv::Mat o = Exporter::compose(src, {all}, 0, s, linear, src);
            cv::Mat f;
            o.convertTo(f, CV_32F, o.depth() == CV_8U ? 1 / 255.0 : 1);
            return f.at<cv::Vec4f>(8, 8);
        };
        auto near = [](cv::Vec4f v, float c, float a) { return std::abs(v[0] - c) < 0.01f && std::abs(v[3] - a) < 0.01f; };
        const cv::Mat straight(16, 16, CV_8UC4, cv::Scalar(204, 204, 204, 128)), exr(16, 16, CV_32FC4, cv::Scalar(0.25, 0.25, 0.25, 0.5));
        ExportSettings s;  // 8 bit, not premultiplied
        s.bitDepth = 8;
        QVERIFY(near(at(straight, s, false), 0.8f, 0.5f));
        s.premultiplied = true;
        QVERIFY(near(at(straight, s, false), 0.4f, 0.5f));
        s.content = ExportContent::Composite;  // over black
        QVERIFY(near(at(straight, s, false), 0.4f, 1));
        s.content = ExportContent::Foreground;
        s.formatId = "exr";
        QVERIFY(near(at(exr, s, true), 0.25f, 0.5f));  // EXR colour is already multiplied
        s.premultiplied = false;
        QVERIFY(near(at(exr, s, true), 0.5f, 0.5f));
    }
    void failedOpenIsAnError() {  // used to crash while cleaning up
        WriterConfig c;
        c.path = t.filePath("folder.mov");
        c.formatId = "qtrle"; c.width = W; c.height = H;
        QVERIFY(QDir().mkpath(c.path));
        QVERIFY_THROWS_EXCEPTION(MediaError, VideoWriter{c});
    }
    void rejectsNonsense() {
        QFile f(t.filePath("bad.mp4"));
        QVERIFY(f.open(QIODevice::WriteOnly));
        f.write("nope");
        f.close();
        QVERIFY_THROWS_EXCEPTION(MediaError, VideoReader(f.fileName()));
        QVERIFY_THROWS_EXCEPTION(MediaError, VideoReader(t.filePath("missing.mov")));
    }

    void exportsAlpha_data() {
        QTest::addColumn<QString>("format");
        for (auto& f : outputFormats())
            if (f.alpha) QTest::newRow(qPrintable(f.id)) << f.id;
    }
    void exportsAlpha() {
        QFETCH(QString, format);
        const auto* of = findFormat(format);
        Clip c;
        c.media = VideoReader(write(t.filePath("src.mov"), "pngmov")).info();
        Layer l;
        l.spline = shape::ellipse({centre(0).x() - R, centre(0).y() - R, 2 * R, 2 * R}, 0);
        l.track[5] = {};
        l.track[6] = QTransform::fromTranslate(30, 6);
        c.layers = {l};
        ExportSettings s;
        s.formatId = format;
        s.path = t.filePath("out_" + format + "." + of->extension);
        s.bitDepth = of->bitDepths.last();
        s.first = 2;
        s.last = 9;
        Exporter e;
        QSignalSpy done(&e, &Exporter::finished);
        e.start(c, s, false);
        QVERIFY(done.wait(30000));
        QVERIFY2(done[0][0].toBool(), qPrintable(done[0][1].toString()));
        VideoReader r(of->isSequence ? t.filePath("out_" + format + ".0001." + of->extension) : s.path);
        QCOMPARE(r.info().frameCount, 8);
        QVERIFY(r.info().hasAlpha);
        for (int i : {0, 7}) {  // file frame i is clip frame i + 2
            const cv::Mat m = r.read(i);
            cv::Mat a;
            cv::extractChannel(m, a, 3);
            QVERIFY2(iou(a, truth(i + 2 >= 6 ? 6 : 0)) > 0.985, qPrintable(QString::number(iou(a, truth(i + 2 >= 6 ? 6 : 0)))));
            const auto inside = m.at<cv::Vec4b>(int(centre(i + 2 >= 6 ? 6 : 0).y()), int(centre(i + 2 >= 6 ? 6 : 0).x()));
            const auto want = frame(i + 2).at<cv::Vec4b>(int(centre(i + 2 >= 6 ? 6 : 0).y()), int(centre(i + 2 >= 6 ? 6 : 0).x()));
            for (int k = 0; k < 3; ++k) QVERIFY(std::abs(inside[k] - want[k]) < 16);
        }
    }
    void keepsVariableTimingAndAudio() {
        const QString src = t.filePath("vfr.mp4");
        QProcess p;  // one second at 30 fps, one at 10 fps, with a tone
        p.start("ffmpeg", {"-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=320x192:r=30:d=2", "-f", "lavfi", "-i", "sine=d=2", "-vf",
                           "select='lt(t,1)+not(mod(n,3))'", "-fps_mode", "vfr", "-c:v", "libx264", "-c:a", "aac", src});
        if (!p.waitForFinished(30000) || p.exitCode()) QSKIP("ffmpeg command line tool not available");
        VideoReader in(src);
        Clip c;
        c.media = in.info();
        QVERIFY(c.media.hasAudio);
        ExportSettings s;
        s.path = t.filePath("vfr_out.mov");
        s.last = c.media.frameCount - 1;
        Exporter e;
        QSignalSpy done(&e, &Exporter::finished);
        e.start(c, s, false);
        QVERIFY(done.wait(30000));
        QVERIFY2(done[0][0].toBool(), qPrintable(done[0][1].toString()));
        VideoReader out(s.path);
        QCOMPARE(out.info().frameCount, c.media.frameCount);
        QVERIFY(out.info().hasAudio);
        for (int f = 0; f < c.media.frameCount; ++f) QVERIFY(std::abs(out.timeOf(f) - in.timeOf(f)) < 0.002);
    }
    void readsSoundAtTheRightTime() {
        // Mono 16-bit WAV: silence, with a 1 kHz tone from 1.0 s to 1.5 s.
        const int rate = 44100, n = rate * 2;
        QByteArray pcm(n * 2, 0);
        for (int i = rate; i < rate * 3 / 2; ++i) qToLittleEndian<qint16>(qint16(16000 * std::sin(i * 2 * M_PI * 1000 / rate)), pcm.data() + i * 2);
        QByteArray h;
        QDataStream s(&h, QIODevice::WriteOnly);
        s.setByteOrder(QDataStream::LittleEndian);
        s.writeRawData("RIFF", 4); s << quint32(36 + pcm.size());
        s.writeRawData("WAVEfmt ", 8); s << quint32(16) << quint16(1) << quint16(1) << quint32(rate) << quint32(rate * 2) << quint16(2) << quint16(16);
        s.writeRawData("data", 4); s << quint32(pcm.size());
        QFile f(t.filePath("tone.wav"));
        QVERIFY(f.open(QIODevice::WriteOnly));
        f.write(h + pcm);
        f.close();
        AudioReader r(f.fileName(), 48000);  // also resamples and makes it stereo
        auto onset = [&](double from) {  // seconds of silence before the tone when reading from `from`
            r.seek(from);
            std::vector<float> b(48000 * 2 * 3);
            const int got = r.read(b.data(), 48000 * 3);
            for (int i = 0; i < got; ++i)
                if (std::abs(b[size_t(i) * 2]) > 0.05f) return std::pair(i / 48000.0, got / 48000.0);
            return std::pair(-1.0, got / 48000.0);
        };
        for (double from : {0.0, 0.25, 0.9137, 0.5}) {
            const auto [at, length] = onset(from);
            QVERIFY2(std::abs(at - (1 - from)) < 0.001, qPrintable(QString("from %1: %2").arg(from).arg(at)));
            QVERIFY(std::abs(length - (2 - from)) < 0.002);
        }
        QVERIFY(std::abs(onset(1.2).first) < 0.001);  // starts inside the tone
        r.seek(5);
        float x[2];
        QCOMPARE(r.read(x, 1), 0);
        QVERIFY_THROWS_EXCEPTION(MediaError, AudioReader(write(t.filePath("silent.mov"), "qtrle", 3), 48000));
    }
    void linearExr() {
        // 50% sRGB grey is 0.214 in linear light, and comes back as the same grey for display.
        ExportSettings s;
        s.formatId = "exr";
        cv::Mat g(8, 8, CV_8UC4, cv::Scalar(128, 128, 128, 255));
        const cv::Mat o = Exporter::compose(g, {}, 0, s, false, g);
        QVERIFY(std::abs(o.at<cv::Vec4f>(3, 3)[0] - 0.2158f) < 0.001f);
    }
};
QTEST_MAIN(TestMedia)
#include "test_media.moc"
