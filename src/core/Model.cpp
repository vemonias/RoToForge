#include "core/Model.h"
#include <QHashFunctions>
#include <algorithm>

namespace roto {

static size_t hp(const QPointF& p, size_t s) { return qHashMulti(s, p.x(), p.y()); }

bool FramePrompts::hasModelHints() const {
    return !points.isEmpty() || !box.isNull() ||
           std::any_of(strokes.begin(), strokes.end(), [](const Stroke& s) { return !s.paint; });
}
bool FramePrompts::hasPaint() const {
    return std::any_of(strokes.begin(), strokes.end(), [](const Stroke& s) { return s.paint; });
}
size_t FramePrompts::hash() const {
    size_t h = qHashMulti(0, box.x(), box.y(), box.width(), box.height(), quintptr(base.get()));
    for (auto& p : points) h = qHashMulti(hp(p.pos, h), p.positive);
    for (auto& s : strokes) {
        h = qHashMulti(h, s.radius, s.positive, s.paint, s.pts.size());
        for (auto& p : s.pts) h = hp(p, h);
    }
    return h;
}

size_t Layer::promptsHash() const {
    size_t h = 0;
    for (auto it = prompts.begin(); it != prompts.end(); ++it) h = qHashMulti(h, it.key(), it.value().hash());
    return h;
}

// Cubic Hermite with non-uniform Catmull-Rom slopes, so motion stays smooth through keys.
static double hermite(double a, double b, double ma, double mb, double t) {
    const double t2 = t * t, t3 = t2 * t;
    return (2 * t3 - 3 * t2 + 1) * a + (t3 - 2 * t2 + t) * ma + (-2 * t3 + 3 * t2) * b + (t3 - t2) * mb;
}

BezPoint PointTrack::at(double frame) const {
    if (keys.isEmpty()) return {};
    auto hi = keys.upperBound(int(std::floor(frame)));
    if (hi == keys.begin()) return hi.value();
    auto lo = std::prev(hi);
    if (hi == keys.end() || lo.value().interp == Interp::Hold) return lo.value();
    const BezPoint &a = lo.value(), &b = hi.value();
    const double span = hi.key() - lo.key();
    const double t = (frame - lo.key()) / span;
    BezPoint r;
    r.interp = a.interp;
    if (a.interp == Interp::Linear) {
        r.p = a.p + (b.p - a.p) * t;
        r.in = a.in + (b.in - a.in) * t;
        r.out = a.out + (b.out - a.out) * t;
        r.feather = a.feather + (b.feather - a.feather) * t;
        return r;
    }
    const bool hasPrev = lo != keys.begin(), hasNext = std::next(hi) != keys.end();
    const int fPrev = hasPrev ? std::prev(lo).key() : 0, fNext = hasNext ? std::next(hi).key() : 0;
    const BezPoint prev = hasPrev ? std::prev(lo).value() : a, next = hasNext ? std::next(hi).value() : b;
    auto curve = [&](QPointF BezPoint::* m) {
        const QPointF d = b.*m - a.*m;
        const QPointF ma = hasPrev ? (b.*m - prev.*m) * (span / (hi.key() - fPrev)) : d;
        const QPointF mb = hasNext ? (next.*m - a.*m) * (span / (fNext - lo.key())) : d;
        return QPointF(hermite((a.*m).x(), (b.*m).x(), ma.x(), mb.x(), t),
                       hermite((a.*m).y(), (b.*m).y(), ma.y(), mb.y(), t));
    };
    r.p = curve(&BezPoint::p);
    r.in = curve(&BezPoint::in);
    r.out = curve(&BezPoint::out);
    r.feather = a.feather + (b.feather - a.feather) * t * t * (3 - 2 * t);  // never overshoots below zero
    return r;
}

QVector<BezPoint> Spline::at(double frame) const {
    QVector<BezPoint> r;
    r.reserve(points.size());
    for (auto& p : points) r.push_back(p.at(frame));
    return r;
}
QSet<int> Spline::keyFrames() const {
    QSet<int> s;
    for (auto& p : points)
        for (auto it = p.keys.begin(); it != p.keys.end(); ++it) s.insert(it.key());
    return s;
}

QTransform Layer::ownTrackAt(int frame) const {
    if (track.isEmpty()) return {};
    auto it = track.lowerBound(frame);
    if (it != track.end() && it.key() == frame) return it.value();
    if (it == track.begin()) return it.value();
    return std::prev(it).value();  // hold the last solved frame
}

int Clip::indexOf(const QVector<Layer>& ls, const QString& id) {
    for (int i = 0; i < ls.size(); ++i)
        if (ls[i].id == id) return i;
    return -1;
}
Layer* Clip::layer(const QString& id) {
    const int i = indexOf(id);
    return i < 0 ? nullptr : &layers[i];
}
const Layer* Clip::layer(const QString& id) const {
    const int i = indexOf(id);
    return i < 0 ? nullptr : &layers.at(i);
}

static QTransform effective(const QVector<Layer>& ls, const Layer& l, int frame, int depth) {
    QTransform t = l.ownTrackAt(frame);
    if (depth > 32) return t;
    for (const QString& id : {l.linkId, l.parentId}) {
        if (id.isEmpty()) continue;
        const int i = Clip::indexOf(ls, id);
        if (i >= 0) t = t * effective(ls, ls[i], frame, depth + 1);
    }
    return t;
}
QTransform effectiveTrack(const QVector<Layer>& ls, const Layer& l, int frame) { return effective(ls, l, frame, 0); }

static bool reaches(const QVector<Layer>& ls, const QString& from, const QString& to, int depth) {
    if (from.isEmpty() || depth > 64) return false;
    if (from == to) return true;
    const int i = Clip::indexOf(ls, from);
    return i >= 0 && (reaches(ls, ls[i].linkId, to, depth + 1) || reaches(ls, ls[i].parentId, to, depth + 1));
}
bool dependsOn(const QVector<Layer>& ls, const QString& target, const QString& child) {
    return reaches(ls, target, child, 0);
}

const char* blendOpName(BlendOp op) {
    static const char* n[] = {"Add", "Subtract", "Intersect", "Difference"};
    return n[int(op)];
}
}  // namespace roto
