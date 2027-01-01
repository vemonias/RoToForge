#include "track/Tracker.h"
#include <optional>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include "core/CvGeometry.h"
#include "mask/Render.h"
#include "mask/Shape.h"

namespace roto {

static QTransform fromH(const cv::Matx33d& h) {
    return {h(0, 0), h(1, 0), h(2, 0), h(0, 1), h(1, 1), h(2, 1), h(0, 2), h(1, 2), h(2, 2)};
}
static cv::Point2f cvp(QPointF p) { return {float(p.x()), float(p.y())}; }

// Least-squares fit of the chosen motion model; empty when the points do not support it.
static std::optional<cv::Matx33d> fit(const std::vector<cv::Point2f>& a, const std::vector<cv::Point2f>& b, PlanarModel model,
                                      bool robust, double* inliers = nullptr) {
    std::vector<uchar> in(a.size(), 1);
    cv::Matx33d H = cv::Matx33d::eye();
    auto put = [&](const cv::Mat& m) {
        if (m.empty()) return false;
        for (int r = 0; r < m.rows; ++r)
            for (int c = 0; c < 3; ++c) H(r, c) = m.at<double>(r, c);
        return true;
    };
    const int method = robust ? cv::RANSAC : cv::LMEDS;
    if (model == PlanarModel::Translation || a.size() < 2) {
        if (a.empty()) return {};
        std::vector<float> dx, dy;
        for (size_t i = 0; i < a.size(); ++i) dx.push_back(b[i].x - a[i].x), dy.push_back(b[i].y - a[i].y);
        std::nth_element(dx.begin(), dx.begin() + dx.size() / 2, dx.end());
        std::nth_element(dy.begin(), dy.begin() + dy.size() / 2, dy.end());
        H(0, 2) = dx[dx.size() / 2];
        H(1, 2) = dy[dy.size() / 2];
    } else if (model == PlanarModel::Similarity || a.size() < 3) {
        if (!put(cv::estimateAffinePartial2D(a, b, in, method, 1.0))) return {};
    } else if (model == PlanarModel::Affine || a.size() < 4) {
        if (!put(cv::estimateAffine2D(a, b, in, method, 1.0))) return {};
    } else {
        if (!put(cv::findHomography(a, b, in, cv::RANSAC, 1.0))) return {};
    }
    if (inliers) *inliers = double(cv::countNonZero(in)) / a.size();
    return H;
}

// Pyramidal Lucas-Kanade with a forward-backward check; drops points that do not return home.
static std::vector<uchar> flow(const cv::Mat& a, const cv::Mat& b, const std::vector<cv::Point2f>& pa, std::vector<cv::Point2f>& pb, int win) {
    std::vector<uchar> ok, back;
    std::vector<float> err;
    std::vector<cv::Point2f> ret;
    const cv::TermCriteria tc(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 40, 0.005);
    const bool guess = pb.size() == pa.size();
    cv::calcOpticalFlowPyrLK(a, b, pa, pb, ok, err, {win, win}, 4, tc, guess ? cv::OPTFLOW_USE_INITIAL_FLOW : 0, 1e-4);
    cv::calcOpticalFlowPyrLK(b, a, pb, ret, back, err, {win, win}, 4, tc, 0, 1e-4);
    for (size_t i = 0; i < ok.size(); ++i) {
        const auto d = ret[i] - pa[i];
        ok[i] = ok[i] && back[i] && d.dot(d) < 1.0f && pb[i].x >= 0 && pb[i].y >= 0 && pb[i].x < b.cols && pb[i].y < b.rows;
    }
    return ok;
}

QMap<int, QTransform> solveTrackers(const QVector<TrackPoint>& pts, int ref) {
    QMap<int, QTransform> r;
    QSet<int> frames;
    for (auto& p : pts)
        for (int f : p.pos.keys()) frames.insert(f);
    for (int f : frames) {
        std::vector<cv::Point2f> a, b;
        for (auto& p : pts)
            if (p.pos.contains(f) && p.pos.contains(ref)) a.push_back(cvp(p.pos[ref])), b.push_back(cvp(p.pos[f]));
        if (a.empty()) continue;
        const auto m = a.size() == 1 ? PlanarModel::Translation : a.size() == 2 ? PlanarModel::Similarity : PlanarModel::Affine;
        if (f == ref) r[f] = {};
        else if (auto h = fit(a, b, m, false)) r[f] = fromH(*h);
    }
    return r;
}

QMap<int, QTransform> smoothTrack(const QMap<int, QTransform>& t, double sigma, int ref) {
    if (sigma <= 0 || t.size() < 3) return t;
    QMap<int, QTransform> r;
    const int rad = int(std::ceil(sigma * 3));
    for (auto it = t.begin(); it != t.end(); ++it) {
        if (it.key() == ref) { r[it.key()] = it.value(); continue; }
        double v[9] = {}, w = 0;
        for (int k = -rad; k <= rad; ++k) {
            auto j = t.find(it.key() + k);
            if (j == t.end() || !t.contains(it.key() - k)) continue;  // symmetric window: no drag at the ends
            const double g = std::exp(-0.5 * k * k / (sigma * sigma));
            const QTransform& m = j.value();
            const double e[9] = {m.m11(), m.m12(), m.m13(), m.m21(), m.m22(), m.m23(), m.m31(), m.m32(), m.m33()};
            for (int i = 0; i < 9; ++i) v[i] += g * e[i] / e[8];
            w += g;
        }
        for (double& x : v) x /= w;
        r[it.key()] = QTransform(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]);
    }
    return r;
}

void MotionTracker::stop() {
    m_stop = true;
    if (m_thread.joinable()) m_thread.join();
}
quint64 MotionTracker::start(const MotionRequest& r) {
    stop();
    const quint64 id = ++m_run;
    m_stop = false;
    m_running = true;
    m_thread = std::thread([this, r] {
        try {
            run(r);
        } catch (const std::exception& e) {
            m_running = false;
            emit finished(QString::fromUtf8(e.what()), m_run);
        }
    });
    return id;
}

void MotionTracker::run(MotionRequest r) {
    CachedReader reader(r.media, m_cache, m_hw);
    const int dir = r.end >= r.start ? 1 : -1, total = std::abs(r.end - r.start);
    auto grayAt = [&](int f) {
        cv::Mat g;
        cv::cvtColor(reader.get(f, 1, dir), g, cv::COLOR_RGBA2GRAY);
        return g;
    };
    const int li = Clip::indexOf(r.layers, r.layerId);
    if (li < 0) throw std::runtime_error("The shape to track no longer exists");
    Layer& layer = r.layers[li];
    QString message;
    int done = 0;
    const cv::Mat first = grayAt(r.start);
    cv::Mat prev = first;
    // Motion solved here sits closest to the shape; links and parents apply on top of it.
    auto outerInverse = [&](int f) { return (layer.ownTrackAt(f).inverted() * effectiveTrack(r.layers, layer, f)).inverted(); };

    if (r.method == TrackMethod::Points) {
        std::vector<cv::Point2f> p0;
        QVector<int> idx;
        for (int i = 0; i < layer.trackers.size(); ++i)
            if (layer.trackers[i].pos.contains(r.start)) idx << i, p0.push_back(cvp(layer.trackers[i].pos[r.start]));
        if (p0.empty()) throw std::runtime_error("Place a tracker point on this frame first");
        auto p = p0;
        for (int f = r.start + dir; done < total && !m_stop; f += dir) {
            const cv::Mat g = grayAt(f);
            std::vector<cv::Point2f> n;
            auto ok = flow(prev, g, p, n, 31);
            // Matching against the starting frame as well removes the drift that builds up frame by frame.
            auto n2 = n;
            auto ok2 = flow(first, g, p0, n2, 31);
            for (size_t i = 0; i < n.size(); ++i) {
                const auto d = n2[i] - n[i];
                if (ok2[i] && d.dot(d) < 4) n[i] = n2[i], ok[i] = 1;
            }
            if (size_t(cv::countNonZero(ok)) < ok.size()) {
                message = QString("Lost a tracker point on frame %1. Move it back into place and track on from there.").arg(f);
                break;
            }
            QVector<QPointF> out(layer.trackers.size(), QPointF(qQNaN(), qQNaN()));
            for (int i = 0; i < idx.size(); ++i) out[idx[i]] = QPointF(n[i].x, n[i].y);
            emit pointsReady(r.clipId, r.layerId, f, out, m_run);
            p = n;
            prev = g;
            emit progress(++done, total);
        }
    } else if (r.method == TrackMethod::Planar) {
        const QSize size = r.media.size();
        cv::Mat mask = MaskRenderer::renderLayer(r.layers, [&] { Layer l = layer; l.invert = false; l.feather = l.softness = 0; return l; }(), r.start, size, 1, {});
        cv::Mat region = mask > 0.5f;
        const QTransform startOwn = layer.ownTrackAt(r.start);
        const QTransform outer0 = outerInverse(r.start).inverted();
        const double area = std::max(1, cv::countNonZero(region));
        // Shapes are usually drawn along the object's outline, where the matching window would also
        // see background that moves differently. Keep clear of it as far as the shape's size allows.
        const int margin = int(std::min(10.0, std::sqrt(area) * 0.12));
        auto detect = [&](const cv::Mat& g, const cv::Mat& whole) {
            std::vector<cv::Point2f> v;
            cv::Mat rgn;
            cv::erode(whole, rgn, cv::getStructuringElement(cv::MORPH_ELLIPSE, {2 * margin + 1, 2 * margin + 1}), {-1, -1}, 1, cv::BORDER_CONSTANT, 255);
            if (cv::countNonZero(rgn) < area / 5) rgn = whole;  // thin shapes have no interior
            cv::goodFeaturesToTrack(g, v, 600, 0.003, std::max(3.0, std::sqrt(area) / 40), rgn, 5);
            return v;
        };
        // Points live in starting-frame coordinates (ref) and current coordinates (cur).
        std::vector<cv::Point2f> ref = detect(first, region), cur = ref;
        if (ref.size() < 4) throw std::runtime_error("There is not enough texture inside the shape to track");
        cv::Matx33d H = cv::Matx33d::eye();
        for (int f = r.start + dir; done < total && !m_stop; f += dir) {
            const cv::Mat g = grayAt(f);
            std::vector<cv::Point2f> n;
            auto ok = flow(prev, g, cur, n, 21);
            std::vector<cv::Point2f> a, b;
            for (size_t i = 0; i < ok.size(); ++i)
                if (ok[i]) a.push_back(ref[i]), b.push_back(n[i]);
            double inl = 0;
            auto h = a.size() >= 4 ? fit(a, b, r.model, true, &inl) : std::nullopt;
            if (!h || inl < 0.3) {
                message = QString("Lost the surface on frame %1. Adjust the shape there and track on.").arg(f);
                break;
            }
            H = *h;
            // Refine against the starting frame, which cancels accumulated drift.
            std::vector<cv::Point2f> proj;
            cv::perspectiveTransform(ref, proj, H);
            cv::Mat warped;
            cv::warpPerspective(g, warped, H, g.size(), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP);
            std::vector<cv::Point2f> w = ref;
            auto okw = flow(first, warped, ref, w, 21);
            std::vector<cv::Point2f> a2, b2;
            for (size_t i = 0; i < okw.size(); ++i) {
                const auto d = w[i] - ref[i];
                if (okw[i] && d.dot(d) < 9) a2.push_back(ref[i]), b2.push_back(w[i]);
            }
            if (a2.size() > ref.size() / 3 && a2.size() >= 8) {
                std::vector<cv::Point2f> back;
                cv::perspectiveTransform(b2, back, H);
                double inl2 = 0;
                if (auto h2 = fit(a2, back, r.model, true, &inl2); h2 && inl2 > 0.5) H = *h2, inl = std::max(inl, inl2);
            }
            // startOwn maps shape to image at the start; H carries it to this frame.
            emit transformReady(r.clipId, r.layerId, f, startOwn * outer0 * fromH(H) * outerInverse(f), inl, m_run);
            cv::perspectiveTransform(ref, cur, H);
            // Drop points that left the frame, and refill when too few are left.
            std::vector<cv::Point2f> r2, c2;
            for (size_t i = 0; i < ref.size(); ++i)
                if (cv::Rect2f(0, 0, float(g.cols), float(g.rows)).contains(cur[i])) r2.push_back(ref[i]), c2.push_back(cur[i]);
            ref = r2, cur = c2;
            if (ref.size() < 60) {
                cv::Mat rgn;
                cv::warpPerspective(region, rgn, H, region.size(), cv::INTER_NEAREST);
                auto extra = detect(g, rgn);
                if (!extra.empty()) {
                    std::vector<cv::Point2f> back;
                    cv::perspectiveTransform(extra, back, H.inv());
                    ref.insert(ref.end(), back.begin(), back.end());
                    cur.insert(cur.end(), extra.begin(), extra.end());
                }
            }
            prev = g;
            emit progress(++done, total);
        }
    } else {
        const QTransform t0 = effectiveTrack(r.layers, layer, r.start);
        std::vector<cv::Point2f> p;
        for (auto& b : layer.spline.at(r.start)) p.push_back(cvp(t0.map(b.p)));
        for (int f = r.start + dir; done < total && !m_stop; f += dir) {
            const cv::Mat g = grayAt(f);
            // Only texture inside the outline says how the object moves; at the outline itself
            // half of every patch is background.
            std::vector<cv::Point2i> poly(p.begin(), p.end());
            cv::Mat inside = cv::Mat::zeros(g.size(), CV_8U);
            if (layer.spline.closed && poly.size() > 2) cv::fillPoly(inside, std::vector<std::vector<cv::Point2i>>{poly}, 255);
            else cv::polylines(inside, poly, false, 255, std::max(9, int(layer.spline.strokeWidth)));
            const double extent = std::sqrt(std::max(1, cv::countNonZero(inside)));
            std::vector<cv::Point2f> a, b, ga, gb;
            cv::goodFeaturesToTrack(prev, a, 800, 0.002, std::max(3.0, extent / 50), inside, 5);
            if (!a.empty()) {
                const auto ok = flow(prev, g, a, b, 21);
                for (size_t i = 0; i < ok.size(); ++i)
                    if (ok[i]) ga.push_back(a[i]), gb.push_back(b[i]);
            }
            auto h = ga.size() >= 3 ? fit(ga, gb, PlanarModel::Similarity, true) : std::nullopt;
            if (!h) {
                message = QString("Lost the shape on frame %1: there is too little texture inside it.").arg(f);
                break;
            }
            // Overall motion, then each control point adds the local deviation of features near it.
            std::vector<cv::Point2f> n, gp;
            cv::perspectiveTransform(p, n, *h);
            cv::perspectiveTransform(ga, gp, *h);
            const float sigma = float(std::max(8.0, extent * 0.15)), limit = float(std::max(3.0, extent * 0.06));
            for (size_t i = 0; i < p.size(); ++i) {
                cv::Point2f sum(0, 0);
                float w = 0.5f;  // pulls towards the overall motion where support is thin
                for (size_t k = 0; k < ga.size(); ++k) {
                    const cv::Point2f dev = gb[k] - gp[k], d = ga[k] - p[i];
                    if (dev.dot(dev) > limit * limit) continue;  // background seen through a gap
                    const float e = std::exp(-0.5f * d.dot(d) / (sigma * sigma));
                    sum += dev * e;
                    w += e;
                }
                n[i] += sum * (1 / w);
            }
            QVector<QPointF> out;
            for (auto& q : n) out << QPointF(q.x, q.y);
            emit shapeReady(r.clipId, r.layerId, f, out, m_run);
            p = n;
            prev = g;
            emit progress(++done, total);
        }
    }
    m_running = false;
    emit finished(m_stop ? QString("Tracking stopped") : message, m_run);
}
}  // namespace roto
