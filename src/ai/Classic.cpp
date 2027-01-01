// Model-free backend: GrabCut colour models plus dense optical flow. It works out of the box and on
// any machine, but it follows colour and motion only; it does not recognise objects as SAM 2 does.
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include "core/CvGeometry.h"
#include "ai/Backend.h"
#include "mask/Render.h"

namespace roto {
namespace {
constexpr int kSide = 640;

struct State : ObjectState {
    cv::Mat prevGray, prevField;
};

cv::Mat shrink(const cv::Mat& rgba) {
    const double s = std::min(1.0, double(kSide) / std::max(rgba.cols, rgba.rows));
    cv::Mat rgb, out;
    cv::cvtColor(rgba, rgb, cv::COLOR_RGBA2BGR);
    cv::resize(rgb, out, {std::max(8, int(rgba.cols * s)), std::max(8, int(rgba.rows * s))}, 0, 0, cv::INTER_AREA);
    return out;
}
cv::Mat gray(const cv::Mat& bgr) {
    cv::Mat g;
    cv::cvtColor(bgr, g, cv::COLOR_BGR2GRAY);
    return g;
}
cv::Mat labelsToField(const cv::Mat& labels) {
    cv::Mat m = ((labels == cv::GC_FGD) | (labels == cv::GC_PR_FGD)), f;
    cv::GaussianBlur(m, f, {}, 1.2);
    return f;
}

// Runs GrabCut only inside the object's neighbourhood; pixels marked sure never change.
void cutRegion(const cv::Mat& bgr, cv::Mat& labels, int iterations, bool wholeFrame = false) {
    cv::Mat fg = ((labels == cv::GC_FGD) | (labels == cv::GC_PR_FGD));
    cv::Rect r = cv::boundingRect(fg);
    if (r.area() < 16) return;
    const int pad = std::max(16, std::max(r.width, r.height) / 2);
    r = (r - cv::Point(pad, pad) + cv::Size(2 * pad, 2 * pad)) & cv::Rect({0, 0}, labels.size());
    if (wholeFrame) r = cv::Rect({0, 0}, labels.size());
    cv::Mat roi = labels(r).clone(), bg, fgm;
    const int nf = cv::countNonZero(fg(r));
    if (nf < 10 || nf > r.area() - 10) return;
    cv::grabCut(bgr(r), roi, {}, bg, fgm, iterations, cv::GC_INIT_WITH_MASK);
    roi.copyTo(labels(r));
}

class Classic : public SegmentationBackend {
public:
    QString name() const override { return "Classic (colour + optical flow)"; }
    QString device() const override { return "CPU"; }
    std::unique_ptr<ObjectState> newObject() const override { return std::make_unique<State>(); }
    void forget(ObjectState&, int) override {}

    cv::Mat segment(const AiFrame& f, ObjectState&, const FramePrompts& p) override {
        const cv::Mat img = shrink(f.rgba);
        const double sx = double(img.cols) / f.fullSize.width(), sy = double(img.rows) / f.fullSize.height();
        auto at = [&](QPointF q) { return cv::Point(std::clamp(int(q.x() * sx), 0, img.cols - 1), std::clamp(int(q.y() * sy), 0, img.rows - 1)); };
        cv::Mat field;
        if (p.base) {
            cv::resize(p.base->field, field, img.size(), 0, 0, cv::INTER_LINEAR);
        } else {
            field = cv::Mat::zeros(img.size(), CV_8U);
        }
        if (p.hasModelHints()) {
            auto pts = promptPoints(p, 12);
            if (!p.base) {
                // The box, or the first thing clicked or brushed, selects the object.
                cv::Mat labels(img.size(), CV_8U, cv::Scalar(cv::GC_PR_BGD));
                QVector<PromptPoint> seeds;
                if (!p.box.isNull()) {
                    labels.setTo(cv::GC_BGD);
                    labels(cv::Rect(at(p.box.topLeft()), at(p.box.bottomRight())) & cv::Rect({0, 0}, img.size())).setTo(cv::GC_PR_FGD);
                } else {
                    for (int i = 0; i < pts.size(); ++i)
                        if (pts[i].positive) {
                            const int n = i < p.points.size() ? 1 : std::min<int>(12, pts.size() - i);
                            for (int j = 0; j < n && pts[i].positive; ++j) seeds << pts.takeAt(i);
                            break;
                        }
                    seedByColour(img, labels, seeds, at);
                }
                const int r = std::max(2, img.cols / 200);
                for (auto& q : seeds) cv::circle(labels, at(q.pos), r, cv::GC_FGD, -1);
                cutRegion(img, labels, 4, p.box.isNull());
                if (!seeds.isEmpty()) keepConnected(labels, seeds, at);
                field = labelsToField(labels);
            }
            // Everything after that corrects the selection near where it was placed.
            cv::Mat lab;
            cv::GaussianBlur(img, lab, {}, 1.2);
            cv::cvtColor(lab, lab, cv::COLOR_BGR2Lab);
            cv::Mat mask = field >= 128, before = mask.clone();
            for (auto& q : pts)
                if ((mask.at<uchar>(at(q.pos)) > 0) != q.positive) correctNear(img, lab, mask, at(q.pos), q.positive);
            for (auto& s : p.strokes)
                if (!s.paint)
                    for (int i = 1; i < s.pts.size(); ++i) cv::line(mask, at(s.pts[i - 1]), at(s.pts[i]), s.positive ? 255 : 0, std::max(1, int(s.radius * sx)));
            cv::Mat changed = mask != before, soft;
            cv::dilate(changed, changed, cv::getStructuringElement(cv::MORPH_ELLIPSE, {7, 7}));
            cv::GaussianBlur(mask, soft, {}, 1.2);
            soft.copyTo(field, changed);
        }
        MaskRenderer::applyPaint(field, p.strokes, f.fullSize);
        return field;
    }

    void begin(const AiFrame& f, ObjectState& os, const cv::Mat& field, bool) override {
        auto& s = static_cast<State&>(os);
        const cv::Mat img = shrink(f.rgba);
        s.prevGray = gray(img);
        cv::resize(field, s.prevField, img.size(), 0, 0, cv::INTER_LINEAR);
    }

    cv::Mat track(const AiFrame& f, ObjectState& os, int) override {
        auto& s = static_cast<State&>(os);
        const cv::Mat img = shrink(f.rgba), g = gray(img);
        cv::Mat flow;
        cv::DISOpticalFlow::create(cv::DISOpticalFlow::PRESET_MEDIUM)->calc(s.prevGray, g, flow);
        // Spread the object's own motion outwards past its outline, so background motion at the
        // silhouette does not drag the mask edge along.
        cv::Mat core = s.prevField >= 128, w;
        cv::erode(core, w, cv::getStructuringElement(cv::MORPH_ELLIPSE, {7, 7}));
        if (cv::countNonZero(w) < 50) w = core;
        w.convertTo(w, CV_32F, 1 / 255.0);
        cv::Mat num = flow.clone();
        auto eachRow = [&](auto row) { cv::parallel_for_({0, num.rows}, [&](const cv::Range& r) { for (int y = r.start; y < r.end; ++y) row(y); }); };
        eachRow([&](int y) {
            for (int x = 0; x < num.cols; ++x) num.at<cv::Point2f>(y, x) *= w.at<float>(y, x);
        });
        const int k = std::max(9, img.cols / 24) | 1;
        for (int i = 0; i < 2; ++i) {
            cv::boxFilter(num, num, -1, {k, k}, {-1, -1}, true, cv::BORDER_CONSTANT);
            cv::boxFilter(w, w, -1, {k, k}, {-1, -1}, true, cv::BORDER_CONSTANT);
        }
        cv::Mat map(flow.size(), CV_32FC2);
        eachRow([&](int y) {
            for (int x = 0; x < map.cols; ++x) {
                const float d = w.at<float>(y, x);
                if (d > 1e-4f) num.at<cv::Point2f>(y, x) *= 1 / d;
                else num.at<cv::Point2f>(y, x) = flow.at<cv::Point2f>(y, x);
            }
        });
        eachRow([&](int y) {
            for (int x = 0; x < map.cols; ++x) {  // invert the field with two fixed-point steps
                cv::Point2f u = num.at<cv::Point2f>(y, x);
                for (int i = 0; i < 2; ++i)
                    u = num.at<cv::Point2f>(std::clamp(int(std::lround(y - u.y)), 0, map.rows - 1), std::clamp(int(std::lround(x - u.x)), 0, map.cols - 1));
                map.at<cv::Point2f>(y, x) = cv::Point2f(float(x), float(y)) - u;
            }
        });
        cv::Mat warped;
        cv::remap(s.prevField, warped, map, {}, cv::INTER_LINEAR, cv::BORDER_CONSTANT, 0);
        cv::Mat bin = warped >= 128, inner, outer;
        cv::Mat result = warped;
        if (const int area = cv::countNonZero(bin); area > 30) {
            const int band = std::clamp(int(std::sqrt(area) * 0.04), 2, 7);
            const cv::Mat k = cv::getStructuringElement(cv::MORPH_ELLIPSE, {2 * band + 1, 2 * band + 1});
            cv::erode(bin, inner, k);
            cv::dilate(bin, outer, k);
            cv::Mat labels(img.size(), CV_8U, cv::Scalar(cv::GC_BGD));
            labels.setTo(cv::GC_PR_BGD, outer);
            labels.setTo(cv::GC_PR_FGD, bin);
            labels.setTo(cv::GC_FGD, inner);
            cutRegion(img, labels, 1);
            cv::addWeighted(labelsToField(labels), 0.5, warped, 0.5, 0, result);
        }
        s.prevGray = g;
        // Re-sharpen what is carried forward so repeated warping does not blur the boundary away.
        result.convertTo(s.prevField, CV_8U, 1.6, 128 - 128 * 1.6);
        return result;
    }

private:
    // Adds or removes the patch of similar colour around one click. Only pixels connected to the
    // click and within reach of it can change.
    static void correctNear(const cv::Mat& img, const cv::Mat& lab, cv::Mat& mask, cv::Point c, bool add) {
        const int reach = std::max(12, img.cols / 9);
        const cv::Rect win = cv::Rect(c.x - reach, c.y - reach, 2 * reach + 1, 2 * reach + 1) & cv::Rect({0, 0}, img.size());
        const cv::Point o = c - win.tl();
        cv::Mat disc = cv::Mat::zeros(win.size(), CV_8U);
        cv::circle(disc, o, reach, 255, -1);
        const cv::Mat l = lab(win), old = mask(win);
        const cv::Mat blocked = (add ? cv::Mat(old > 0) : cv::Mat(old == 0)) | (disc == 0);
        cv::Mat fill = cv::Mat::zeros(win.height + 2, win.width + 2, CV_8U);
        fill(cv::Rect(1, 1, win.width, win.height)).setTo(1, blocked);
        cv::Mat tmp = l.clone();
        const cv::Scalar fixed(34, 12, 14);  // lightness varies most across one surface
        cv::floodFill(tmp, fill, o, {}, nullptr, fixed, fixed, 8 | cv::FLOODFILL_FIXED_RANGE | cv::FLOODFILL_MASK_ONLY | (255 << 8));
        cv::Mat patch = fill(cv::Rect(1, 1, win.width, win.height)) == 255;
        cv::circle(patch, o, std::max(3, img.cols / 130), 255, -1);
        const cv::Mat k = cv::getStructuringElement(cv::MORPH_ELLIPSE, {5, 5});
        cv::morphologyEx(patch, patch, cv::MORPH_CLOSE, k);
        cv::morphologyEx(patch, patch, cv::MORPH_OPEN, k);  // cuts thin leaks into the surroundings
        cv::Mat ids;
        cv::connectedComponents(patch, ids);
        patch = ids == ids.at<int>(o);
        mask(win).setTo(add ? 255 : 0, patch);
        if (add) cv::morphologyEx(mask(win), mask(win), cv::MORPH_CLOSE, k);  // seam between old and new
    }
    // First guess from clicks alone: a pixel is probably the object if its local colour is closer to
    // what was clicked than to the frame's border and the negative clicks.
    template <class At>
    static void seedByColour(const cv::Mat& img, cv::Mat& labels, const QVector<PromptPoint>& pts, At at) {
        cv::Mat lab, f;
        cv::GaussianBlur(img, lab, {}, std::max(2.0, img.cols / 160.0));
        cv::cvtColor(lab, lab, cv::COLOR_BGR2Lab);
        lab.convertTo(f, CV_32FC3);
        std::vector<cv::Vec3f> pos, neg;
        const int reach = std::max(2, img.cols / 60);
        for (auto& q : pts)
            for (int dy : {-reach, 0, reach})
                for (int dx : {-reach, 0, reach}) {
                    const cv::Point c = at(q.pos);
                    (q.positive ? pos : neg).push_back(f.at<cv::Vec3f>(std::clamp(c.y + dy, 0, f.rows - 1), std::clamp(c.x + dx, 0, f.cols - 1)));
                }
        cv::Mat border;
        for (int x = 0; x < f.cols; x += 4) border.push_back(f.at<cv::Vec3f>(0, x)), border.push_back(f.at<cv::Vec3f>(f.rows - 1, x));
        for (int y = 0; y < f.rows; y += 4) border.push_back(f.at<cv::Vec3f>(y, 0)), border.push_back(f.at<cv::Vec3f>(y, f.cols - 1));
        cv::Mat ids, centres;
        cv::setRNGSeed(1);  // the same click always gives the same mask
        cv::kmeans(border.reshape(1), std::min(8, border.rows), ids, {cv::TermCriteria::COUNT, 10, 0}, 1, cv::KMEANS_PP_CENTERS, centres);
        for (int i = 0; i < centres.rows; ++i) neg.push_back(cv::Vec3f(centres.ptr<float>(i)));
        auto nearest = [](const cv::Vec3f& v, const std::vector<cv::Vec3f>& set) {
            float d = 1e9f;
            for (auto& s : set) d = std::min(d, float(cv::norm(v - s, cv::NORM_L2SQR)));
            return d;
        };
        if (pos.empty()) return;
        for (int y = 0; y < f.rows; ++y)
            for (int x = 0; x < f.cols; ++x) {
                const auto& v = f.at<cv::Vec3f>(y, x);
                if (nearest(v, pos) < nearest(v, neg)) labels.at<uchar>(y, x) = cv::GC_PR_FGD;
            }
        keepConnected(labels, pts, at);
        labels.setTo(cv::GC_PR_BGD, labels == cv::GC_BGD);
    }
    template <class At>
    static void keepConnected(cv::Mat& labels, const QVector<PromptPoint>& pts, At at) {
        cv::Mat fg = ((labels == cv::GC_FGD) | (labels == cv::GC_PR_FGD)), cc;
        cv::connectedComponents(fg, cc, 8);
        QSet<int> keep;
        for (auto& q : pts)
            if (q.positive) keep.insert(cc.at<int>(at(q.pos)));
        keep.remove(0);
        if (keep.isEmpty()) return;
        for (int y = 0; y < cc.rows; ++y)
            for (int x = 0; x < cc.cols; ++x)
                if (const int c = cc.at<int>(y, x); c && !keep.contains(c)) labels.at<uchar>(y, x) = cv::GC_BGD;
    }
};
}  // namespace
std::unique_ptr<SegmentationBackend> createClassic() { return std::make_unique<Classic>(); }
}  // namespace roto
