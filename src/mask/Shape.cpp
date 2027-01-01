#include "mask/Shape.h"
#include <algorithm>
#include <opencv2/imgproc.hpp>
#include "core/CvGeometry.h"

namespace roto::shape {

QPainterPath path(const QVector<BezPoint>& pts, bool closed, const QTransform& t) {
    QPainterPath p;
    p.setFillRule(Qt::WindingFill);
    if (pts.isEmpty()) return p;
    // A projective map does not keep Beziers exact, but mapping control points is accurate to
    // well under a pixel for the mild perspective that planar tracking produces.
    p.moveTo(t.map(pts[0].p));
    const int n = pts.size(), segs = closed ? n : n - 1;
    for (int i = 0; i < segs; ++i) {
        const auto &a = pts[i], &b = pts[(i + 1) % n];
        p.cubicTo(t.map(a.p + a.out), t.map(b.p + b.in), t.map(b.p));
    }
    if (closed) p.closeSubpath();
    return p;
}

QPointF evalSegment(const BezPoint& a, const BezPoint& b, double t) {
    const double u = 1 - t;
    return a.p * (u * u * u) + (a.p + a.out) * (3 * u * u * t) + (b.p + b.in) * (3 * u * t * t) + b.p * (t * t * t);
}

static double len2(QPointF p) { return QPointF::dotProduct(p, p); }

SegmentHit nearestSegment(const QVector<BezPoint>& pts, bool closed, QPointF p) {
    SegmentHit best;
    const int n = pts.size(), segs = closed ? n : n - 1;
    for (int i = 0; i < segs && n > 1; ++i) {
        const auto &a = pts[i], &b = pts[(i + 1) % n];
        double bt = 0, bd = 1e36;
        for (int k = 0; k <= 32; ++k) {
            const double d = len2(evalSegment(a, b, k / 32.0) - p);
            if (d < bd) bd = d, bt = k / 32.0;
        }
        for (double step = 1 / 64.0; step > 1e-5; step /= 2)
            for (double c : {bt - step, bt + step})
                if (c >= 0 && c <= 1)
                    if (double d = len2(evalSegment(a, b, c) - p); d < bd) bd = d, bt = c;
        if (std::sqrt(bd) < best.distance) best = {i, bt, std::sqrt(bd)};
    }
    return best;
}

int insertPoint(Spline& s, int seg, double t, int frame) {
    const int n = s.points.size(), j = (seg + 1) % n;
    PointTrack &A = s.points[seg], &B = s.points[j];
    QSet<int> frames;
    for (int f : A.keys.keys()) frames.insert(f);
    for (int f : B.keys.keys()) frames.insert(f);
    if (frames.isEmpty()) frames.insert(frame);
    PointTrack a2 = A, b2 = B, mid;
    for (int f : frames) {
        BezPoint a = A.at(f), b = B.at(f);
        auto mix = [t](QPointF x, QPointF y) { return x + (y - x) * t; };
        const QPointF p0 = a.p, p1 = a.p + a.out, p2 = b.p + b.in, p3 = b.p;
        const QPointF q0 = mix(p0, p1), q1 = mix(p1, p2), q2 = mix(p2, p3);
        const QPointF r0 = mix(q0, q1), r1 = mix(q1, q2), m = mix(r0, r1);
        a.out = q0 - p0;
        b.in = q2 - p3;
        a2.keys[f] = a;
        b2.keys[f] = b;
        mid.keys[f] = BezPoint{m, r0 - m, r1 - m, a.interp, a.feather + (b.feather - a.feather) * t * t * (3 - 2 * t)};
    }
    A = a2;
    B = b2;
    s.points.insert(seg + 1, mid);
    return seg + 1;
}

void removePoint(Spline& s, int idx) { s.points.removeAt(idx); }

void setPoint(Spline& s, int idx, int frame, const BezPoint& v, bool autoKey) {
    auto& keys = s.points[idx].keys;
    if (autoKey || keys.isEmpty() || keys.contains(frame)) {
        keys[frame] = v;
        return;
    }
    const BezPoint cur = s.points[idx].at(frame);
    for (auto& k : keys) {
        k.p += v.p - cur.p;
        k.in += v.in - cur.in;
        k.out += v.out - cur.out;
        k.feather = std::max(0.0, k.feather + v.feather - cur.feather);
    }
}

void setKeyAll(Spline& s, int frame) {
    for (auto& p : s.points) {
        const BezPoint v = p.at(frame);
        p.keys[frame] = v;
    }
}
bool removeKey(Spline& s, int frame) {
    bool any = false;
    for (auto& p : s.points)
        if (p.keys.size() > 1) any |= p.keys.remove(frame) > 0;
    return any;
}
void moveKey(Spline& s, int from, int to) {
    if (from == to) return;
    for (auto& p : s.points)
        if (p.keys.contains(from)) {
            const BezPoint v = p.keys.take(from);
            p.keys[to] = v;
        }
}
void setInterp(Spline& s, int frame, Interp i) {
    for (auto& p : s.points)
        if (auto it = p.keys.find(frame); it != p.keys.end()) it->interp = i;
}

static PointTrack key(int frame, QPointF p, QPointF in = {}, QPointF out = {}) {
    PointTrack t;
    t.keys[frame] = BezPoint{p, in, out, Interp::Smooth};
    return t;
}

Spline rectangle(QRectF r, int f) {
    Spline s;
    r = r.normalized();
    for (QPointF p : {r.topLeft(), r.topRight(), r.bottomRight(), r.bottomLeft()}) s.points.push_back(key(f, p));
    return s;
}
Spline ellipse(QRectF r, int f) {
    Spline s;
    r = r.normalized();
    const double k = 0.5522847498, hx = r.width() / 2 * k, hy = r.height() / 2 * k;
    const QPointF c = r.center();
    s.points = {key(f, {c.x(), r.top()}, {-hx, 0}, {hx, 0}), key(f, {r.right(), c.y()}, {0, -hy}, {0, hy}),
                key(f, {c.x(), r.bottom()}, {hx, 0}, {-hx, 0}), key(f, {r.left(), c.y()}, {0, hy}, {0, -hy})};
    return s;
}

QVector<Spline> fromMask(const cv::Mat& alpha, double tol, int frame) {
    cv::Mat bin = alpha >= 0.5f;
    std::vector<std::vector<cv::Point>> cs;
    cv::findContours(bin, cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    std::sort(cs.begin(), cs.end(), [](auto& a, auto& b) { return cv::contourArea(a) > cv::contourArea(b); });
    QVector<Spline> out;
    for (auto& c : cs) {
        if (cv::contourArea(c) < 64) break;
        std::vector<cv::Point> poly;
        cv::approxPolyDP(c, poly, tol, true);
        const int n = int(poly.size());
        if (n < 3) continue;
        Spline s;
        auto P = [&](int i) { auto& p = poly[(i + n) % n]; return QPointF(p.x + 0.5, p.y + 0.5); };
        for (int i = 0; i < n; ++i) {
            const QPointF p = P(i), a = P(i - 1), b = P(i + 1);
            const double la = std::sqrt(len2(p - a)), lb = std::sqrt(len2(b - p));
            QPointF in, outT;
            const double cosv = QPointF::dotProduct(p - a, b - p) / std::max(1e-6, la * lb);
            if (cosv > 0.2) {  // gentle turn: smooth tangent; otherwise leave a corner
                QPointF d = b - a;
                d /= std::max(1e-6, std::sqrt(len2(d)));
                in = -d * (la / 3);
                outT = d * (lb / 3);
            }
            s.points.push_back(key(frame, p, in, outT));
        }
        out.push_back(s);
    }
    return out;
}
}  // namespace roto::shape
