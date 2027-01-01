#include "export/Exporter.h"
#include <QElapsedTimer>
#include <deque>
#include <future>
#include <opencv2/imgproc.hpp>
#include "mask/Render.h"

namespace roto {

QJsonObject ExportSettings::toJson() const {
    return {{"format", formatId}, {"content", int(content)}, {"bitDepth", bitDepth}, {"quality", quality}, {"startNumber", startNumber},
            {"premultiplied", premultiplied}, {"audio", audio}, {"background", background.name()}};
}
void ExportSettings::applyPreset(const QJsonObject& o) {
    formatId = o["format"].toString(formatId);
    content = ExportContent(std::clamp(o["content"].toInt(), 0, 3));
    bitDepth = o["bitDepth"].toInt(bitDepth);
    quality = std::clamp(o["quality"].toInt(quality), 1, 100);
    startNumber = std::max(0, o["startNumber"].toInt(startNumber));
    premultiplied = o["premultiplied"].toBool();
    audio = o["audio"].toBool(true);
    background = QColor(o["background"].toString("#000000"));
}

int Exporter::missingFrames(const Clip& c, int first, int last) {
    int n = 0;
    for (int f = first; f <= last; ++f)
        for (auto& l : c.layers)
            if (l.visible && l.kind == LayerKind::Object && !l.prompts.isEmpty() && !l.masks.contains(f)) { ++n; break; }
    return n;
}

static float toLinear(float v) { return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f); }
static float toSrgb(float v) { return v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(std::min(v, 1.f), 1 / 2.4f) - 0.055f; }

cv::Mat Exporter::compose(const cv::Mat& src, const QVector<Layer>& layers, int frame, const ExportSettings& s, bool srcLinear, const cv::Mat& guide) {
    const bool wantFloat = s.formatId == "exr";
    const MattePtr m = MaskRenderer::render(layers, frame, {src.cols, src.rows}, 1.0, [&] { return guide; }, s.content == ExportContent::Overlay);
    cv::Mat px;
    src.convertTo(px, CV_32F, src.depth() == CV_8U ? 1 / 255.0 : src.depth() == CV_16U ? 1 / 65535.0 : 1);
    cv::Mat tint;
    if (!m->tint.empty()) cv::resize(m->tint, tint, px.size(), 0, 0, cv::INTER_LINEAR);
    float bg[3] = {float(s.background.redF()), float(s.background.greenF()), float(s.background.blueF())};
    std::array<float, 256> lut8;
    for (int i = 0; i < 256; ++i) lut8[i] = toLinear(i / 255.f);
    const bool linearize = wantFloat && !srcLinear;
    if (linearize) for (float& b : bg) b = toLinear(b);
    // The source's own transparency counts too. EXR stores colour already multiplied by it, other formats do not.
    const bool multiplied = srcLinear && wantFloat;
    cv::parallel_for_({0, px.rows}, [&](const cv::Range& rg) {
        for (int y = rg.start; y < rg.end; ++y) {
            auto* p = px.ptr<cv::Vec4f>(y);
            auto* a = m->alpha.ptr<float>(y);
            auto* s8 = src.depth() == CV_8U ? src.ptr<cv::Vec4b>(y) : nullptr;
            auto* t = tint.empty() ? nullptr : tint.ptr<cv::Vec3b>(y);
            for (int x = 0; x < px.cols; ++x) {
                const float al = a[x];
                if (s.content == ExportContent::Matte) { p[x] = {al, al, al, 1}; continue; }
                if (linearize) for (int c = 0; c < 3; ++c) p[x][c] = s8 ? lut8[s8[x][c]] : toLinear(p[x][c]);
                const float sa = std::clamp(p[x][3], 0.f, 1.f), both = al * sa, k = multiplied ? al : both;
                if (srcLinear && !wantFloat && sa > 0 && sa < 1) for (int c = 0; c < 3; ++c) p[x][c] = toSrgb(toLinear(p[x][c]) / sa);
                switch (s.content) {
                    case ExportContent::Foreground:
                        if (s.premultiplied) for (int c = 0; c < 3; ++c) p[x][c] *= k;
                        else if (multiplied && sa > 0) for (int c = 0; c < 3; ++c) p[x][c] /= sa;
                        p[x][3] = both;
                        break;
                    case ExportContent::Composite:
                        for (int c = 0; c < 3; ++c) p[x][c] = p[x][c] * k + bg[c] * (1 - both);
                        p[x][3] = 1;
                        break;
                    default:
                        for (int c = 0; c < 3; ++c) p[x][c] = p[x][c] * (1 - 0.5f * al) + t[x][c] / 255.f * 0.5f * al;
                        p[x][3] = 1;
                }
            }
        }
    });
    if (wantFloat) return px;
    cv::Mat out;
    px.convertTo(out, s.bitDepth > 8 ? CV_16U : CV_8U, s.bitDepth > 8 ? 65535 : 255);
    return out;
}

void Exporter::start(const Clip& c, const ExportSettings& s, bool hw) {
    if (m_running) return;
    if (m_thread.joinable()) m_thread.join();
    m_stop = false;
    m_running = true;
    m_thread = std::thread([this, c, s, hw] {
        QString msg;
        bool ok = false;
        try {
            msg = run(c, s, hw);
            ok = !m_stop;
            if (!ok) msg = "Export cancelled";
        } catch (const std::exception& e) {
            msg = QString::fromUtf8(e.what());
        }
        m_running = false;
        emit finished(ok, msg);
    });
}

QString Exporter::run(const Clip& c, const ExportSettings& s, bool hw) {
    const OutputFormat* f = findFormat(s.formatId);
    if (!f) throw std::runtime_error("This output format is not available on this computer");
    VideoReader reader(c.media, hw);
    WriterConfig w;
    w.path = s.path;
    w.formatId = s.formatId;
    w.width = c.media.width;
    w.height = c.media.height;
    w.bitDepth = s.bitDepth;
    w.fpsNum = c.media.fpsNum;
    w.fpsDen = c.media.fpsDen;
    w.quality = s.quality;
    w.startNumber = s.startNumber;
    const double t0 = reader.timeOf(s.first), frameDur = 1 / c.media.fps();
    bool variable = false;
    for (int i = s.first; i <= s.last; ++i) {
        w.times.push_back(reader.timeOf(i) - t0);
        variable |= std::abs(w.times.last() - (i - s.first) * frameDur) > frameDur * 0.25;
    }
    if (!variable) w.times.clear();  // constant rate: store exact frame numbers instead
    if (s.audio && c.media.hasAudio) w.audio = {c.media.path, t0, reader.timeOf(s.last) + frameDur};
    VideoWriter writer(w);

    const PixelKind kind = s.formatId == "exr" ? (c.media.isFloat || c.media.bitDepth > 8 ? PixelKind::RgbaF32 : PixelKind::Rgba8)
                                               : (s.bitDepth > 8 ? PixelKind::Rgba16 : PixelKind::Rgba8);
    // Decode here, render and convert several frames at once, and encode in order.
    const size_t window = std::clamp<size_t>(std::thread::hardware_concurrency(), 2, 6);
    std::deque<std::future<VideoWriter::Prepared>> jobs;
    const int total = s.last - s.first + 1;
    int done = 0;
    QElapsedTimer clock;
    clock.start();
    auto flushOne = [&] {
        const auto p = jobs.front().get();
        jobs.pop_front();
        writer.write(p);
        ++done;
        emit progress(done, total, done / std::max(1e-3, clock.elapsed() / 1000.0));
    };
    for (int i = s.first; i <= s.last && !m_stop; ++i) {
        const cv::Mat src = reader.read(i, kind);
        cv::Mat guide = src;
        if (src.depth() == CV_16U) src.convertTo(guide, CV_8U, 255.0 / 65535.0);
        else if (src.depth() == CV_32F) {
            cv::Mat g;
            cv::min(cv::max(src, 0), 1, g);
            cv::pow(g, c.media.isFloat ? 1 / 2.2 : 1, g);
            g.convertTo(guide, CV_8U, 255);
        }
        jobs.push_back(std::async(std::launch::async, [&c, &s, &writer, src, guide, i] { return writer.prepare(compose(src, c.layers, i, s, c.media.isFloat, guide)); }));
        if (jobs.size() >= window) flushOne();
    }
    while (!jobs.empty() && !m_stop) flushOne();
    for (auto& j : jobs) j.wait();
    if (!m_stop) writer.finish();
    return writer.audioNote();
}
}  // namespace roto
