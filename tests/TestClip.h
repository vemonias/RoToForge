// Synthetic footage with a known answer: a textured disc moving over a different texture.
#pragma once
#include <QTemporaryDir>
#include <QtTest>
#include <opencv2/imgproc.hpp>
#include "media/VideoWriter.h"

namespace testclip {
inline const int W = 320, H = 192, N = 24;
inline QPointF centre(int f) { return {90 + 5.0 * f, 96 + 1.0 * f}; }
inline constexpr double R = 36;

inline cv::Mat texture(int w, int h, int seed, cv::Scalar tint) {
    cv::Mat n(h / 4, w / 4, CV_8UC3), up;
    cv::RNG rng(seed);
    rng.fill(n, cv::RNG::UNIFORM, 0, 110);
    cv::resize(n, up, {w, h}, 0, 0, cv::INTER_CUBIC);
    return up + tint;
}
inline cv::Mat truth(int f) {  // exact coverage, to within a fraction of a grey level
    cv::Mat m(H, W, CV_8U);
    const auto c = centre(f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            m.at<uchar>(y, x) = cv::saturate_cast<uchar>(255 * (R - std::hypot(x + 0.5 - c.x(), y + 0.5 - c.y()) + 0.5));
    return m;
}
inline cv::Mat frame(int f) {
    static const cv::Mat bg = texture(W, H, 1, {20, 90, 20}), fg = texture(W, H, 2, {140, 20, 30});
    const auto c = centre(f);
    cv::Mat shifted, out = bg.clone(), rgba;
    const cv::Matx23d m(1, 0, c.x() - W / 2.0, 0, 1, c.y() - H / 2.0);
    cv::warpAffine(fg, shifted, m, {W, H}, cv::INTER_LINEAR, cv::BORDER_REFLECT);
    const cv::Mat t = truth(f);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const float a = t.at<uchar>(y, x) / 255.f;
            out.at<cv::Vec3b>(y, x) = cv::Vec3b(cv::Vec3f(shifted.at<cv::Vec3b>(y, x)) * a + cv::Vec3f(bg.at<cv::Vec3b>(y, x)) * (1 - a));
        }
    cv::cvtColor(out, rgba, cv::COLOR_RGB2RGBA);
    return rgba;
}
inline QString write(const QString& path, const QString& format, int n = N, int bits = 8, cv::Mat (*picture)(int) = frame) {
    roto::WriterConfig c;
    c.path = path;
    c.formatId = format;
    c.width = W;
    c.height = H;
    c.bitDepth = bits;
    c.fpsNum = 24000;
    c.fpsDen = 1001;
    c.quality = 95;
    roto::VideoWriter w(c);
    for (int i = 0; i < n; ++i) {
        cv::Mat m = picture(i);
        if (format == "exr") {  // float formats store linear light
            m.convertTo(m, CV_32F, 1 / 255.0);
            for (float* p = m.ptr<float>(); p < m.ptr<float>() + m.total() * 4; ++p)
                if ((p - m.ptr<float>()) % 4 != 3) *p = *p <= 0.04045f ? *p / 12.92f : std::pow((*p + 0.055f) / 1.055f, 2.4f);
        }
        w.write(m);
    }
    w.finish();
    return path;
}
inline double iou(const cv::Mat& a, const cv::Mat& b) {
    const cv::Mat x = a >= 128, y = b >= 128;
    return double(cv::countNonZero(x & y)) / std::max(1, cv::countNonZero(x | y));
}
inline double meanDiff(const cv::Mat& a, const cv::Mat& b) { return cv::norm(a, b, cv::NORM_L1) / double(a.total() * a.channels()); }
}  // namespace testclip
