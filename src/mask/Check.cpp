#include "mask/Check.h"
#include <algorithm>
#include <opencv2/imgproc.hpp>
#include "core/CvGeometry.h"

namespace roto {
namespace {
constexpr int kSide = 128;     // masks are compared at this size, whatever the engine's own
constexpr int kPicture = 40;   // cells per side
constexpr int kPictureTolerance = 8;  // grey levels a cell may move: H.264 at CRF 18 stays under 4, at CRF 28 under 9

struct Shape {
    cv::Mat m;
    double area = 0;  // in pixels of m
    cv::Point2d c;
    bool atBorder = false;
};
Shape shapeOf(const cv::Mat& field) {
    Shape s;
    cv::Mat small;
    cv::resize(field, small, {kSide, kSide}, 0, 0, field.cols > kSide ? cv::INTER_AREA : cv::INTER_LINEAR);
    s.m = small >= 128;
    s.area = double(cv::countNonZero(field >= 128)) / double(field.total()) * kSide * kSide;
    const auto o = cv::moments(s.m, true);
    if (o.m00 > 0) s.c = {o.m10 / o.m00, o.m01 / o.m00};
    const cv::Rect r = cv::boundingRect(s.m);
    s.atBorder = !r.empty() && (r.x <= 1 || r.y <= 1 || r.br().x >= kSide - 1 || r.br().y >= kSide - 1);
    return s;
}
// Overlap of two shapes once b is moved onto a.
double likeness(const Shape& a, const Shape& b, cv::Point move) {
    const cv::Rect all(0, 0, kSide, kSide), ra = all & (all + move);
    const int na = cv::countNonZero(a.m), nb = cv::countNonZero(b.m);
    const int both = ra.empty() ? 0 : cv::countNonZero(a.m(ra) & b.m(ra - move));
    return na + nb == 0 ? 1 : double(both) / (na + nb - both);
}
double likeness(const Shape& a, const Shape& b) { return likeness(a, b, {cvRound(a.c.x - b.c.x), cvRound(a.c.y - b.c.y)}); }
double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}
}  // namespace

QMap<int, QString> checkMasks(const Layer& l, const QMap<int, MaskPtr>& disputed) {
    QMap<int, QString> r;
    QMap<int, Shape> s;
    for (auto it = l.masks.begin(); it != l.masks.end(); ++it) s[it.key()] = shapeOf(it.value()->field);
    auto flag = [&](int f, const QString& why) { if (!l.prompts.contains(f) && !r.contains(f)) r[f] = why; };

    // One bad frame between two that agree with each other.
    QSet<int> odd;
    for (auto it = s.begin(); it != s.end(); ++it) {
        const auto a = s.constFind(it.key() - 1), b = s.constFind(it.key() + 1);
        if (a == s.constEnd() || b == s.constEnd() || a->area < 4 || b->area < 4 || l.prompts.contains(it.key())) continue;
        const double margin = 0.1 + 1 / std::sqrt(a->area);
        if (std::max(likeness(*a, *it), likeness(*it, *b)) + margin < likeness(*a, *b)) odd.insert(it.key());
    }
    for (int f : odd) flag(f, "the mask flickers on this frame");

    struct Step { double size, x, y; };
    QMap<int, Step> steps;  // from the frame before
    for (auto it = s.begin(); it != s.end(); ++it) {
        const auto a = s.constFind(it.key() - 1);
        if (a == s.constEnd() || a->area < 4 || it->area < 4) continue;
        steps[it.key()] = {std::log(it->area / a->area), it->c.x - a->c.x, it->c.y - a->c.y};
    }
    // Of the two frames around a jump, the one further from a frame the user selected is the likelier mistake.
    auto distance = [&](int f) {
        int d = 1 << 30;
        for (auto p = l.prompts.begin(); p != l.prompts.end(); ++p) d = std::min(d, std::abs(p.key() - f));
        return d;
    };
    auto blame = [&](int f) { return distance(f - 1) > distance(f) ? f - 1 : f; };
    for (auto it = s.begin(); it != s.end(); ++it) {
        const int f = it.key();
        const auto a = s.constFind(f - 1);
        if (a == s.constEnd() || odd.contains(f) || odd.contains(f - 1)) continue;
        if ((a->area < 4) != (it->area < 4)) {  // leaving or entering the picture is normal
            const int empty = it->area < 4 ? f : f - 1;
            if (!(it->area < 4 ? *a : *it).atBorder) flag(empty, "the object disappears here");
            continue;
        }
        const auto here = steps.constFind(f);
        if (here == steps.constEnd()) continue;
        std::vector<double> size, x, y;  // the usual change around here, so steady growth or motion is not a jump
        for (int k = f - 5; k <= f + 5; ++k)
            if (const auto q = steps.constFind(k); q != steps.constEnd() && k != f) size.push_back(q->size), x.push_back(q->x), y.push_back(q->y);
        const double px = std::sqrt(a->area);
        double jump = std::abs(here->size - median(size));
        if (a->atBorder || it->atBorder)  // sliding out of the picture shrinks a mask faster and faster
            for (int k : {f - 1, f + 1})
                if (const auto q = steps.constFind(k); q != steps.constEnd() && q->size * here->size > 0) jump = std::min(jump, std::abs(here->size) - 3 * std::abs(q->size));
        if (jump > 0.25 + 2 / px) flag(blame(f), "the size jumps here");
        else if (std::hypot(here->x - median(x), here->y - median(y)) > 1 + 0.4 * px) flag(blame(f), "the mask jumps to another place");
    }
    for (auto it = l.masks.begin(); it != l.masks.end(); ++it) {
        if (disputed.value(it.key()) == it.value()) flag(it.key(), "the second engine disagrees");
        if (it.value()->confidence < 0.75f) flag(it.key(), "the AI is unsure");
    }
    return r;
}

bool masksDisagree(const cv::Mat& a, const cv::Mat& b) {
    const Shape x = shapeOf(a), y = shapeOf(b);
    if (x.area < 4 && y.area < 4) return false;
    return likeness(x, y, {}) < 0.75 - 1 / std::sqrt(std::max(4.0, std::max(x.area, y.area)));
}

QByteArray pictureOf(const cv::Mat& rgba) {
    cv::Mat s, rgb;
    cv::resize(rgba, s, {kPicture, kPicture}, 0, 0, cv::INTER_AREA);
    cv::cvtColor(s, rgb, cv::COLOR_RGBA2RGB);
    return {reinterpret_cast<const char*>(rgb.data), qsizetype(rgb.total() * 3)};
}
bool samePicture(const QByteArray& a, const QByteArray& b) {
    if (a.size() != b.size()) return false;
    for (qsizetype i = 0; i < a.size(); ++i)
        if (std::abs(int(uchar(a[i])) - int(uchar(b[i]))) > kPictureTolerance) return false;
    return true;
}
}  // namespace roto
