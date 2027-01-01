#include "mask/Render.h"
#include <QHash>
#include <QImage>
#include <QPainter>
#include <atomic>
#include <opencv2/core/ocl.hpp>
#include <opencv2/imgproc.hpp>
#include "core/CvGeometry.h"
#include "mask/Shape.h"

namespace roto {

static std::atomic<bool> g_opencl{false};
void MaskRenderer::setUseOpenCL(bool on) {
    cv::ocl::setUseOpenCL(on);
    g_opencl = on && cv::ocl::useOpenCL();  // stays off when there is a driver but no usable device
}

bool MaskRenderer::usesOpenCL() { return g_opencl; }

// Gaussian for small radii; three box passes beyond that, whose cost does not grow with radius.
template <class M>
static void blurInto(const M& src, M& dst, double sigma) {
    if (sigma < 3) {
        cv::GaussianBlur(src, dst, {}, sigma, sigma, cv::BORDER_REPLICATE);
        return;
    }
    // Two neighbouring odd widths, mixed so the three passes add up to the right variance.
    int lo = int(std::sqrt(4 * sigma * sigma + 1));
    lo -= lo % 2 == 0;
    const int narrow = int(std::lround((12 * sigma * sigma - 3 * lo * lo - 12 * lo - 9) / (-4.0 * lo - 4)));
    M from = src;
    for (int i = 0; i < 3; ++i) {
        const int w = i < narrow ? lo : lo + 2;
        M t;
        cv::boxFilter(from, t, -1, {w, w}, {-1, -1}, true, cv::BORDER_REPLICATE);
        from = t;
    }
    dst = from;
}
cv::Mat MaskRenderer::blur(const cv::Mat& a, double sigma) {
    if (sigma < 0.2) return a;
    cv::Mat r;
    if (g_opencl) {
        try {
            cv::UMat ua, ur;
            a.copyTo(ua);
            cv::ocl::setUseOpenCL(true);  // the flag is per thread
            blurInto(ua, ur, sigma);
            ur.copyTo(r);
            return r;
        } catch (const cv::Exception& e) {
            qWarning("GPU blur stopped working, using the CPU: %s", e.what());
            setUseOpenCL(false);
        }
    }
    blurInto(a, r, sigma);
    return r;
}

// Moves the edge by a sub-pixel amount using a signed distance field. The soft edge's own
// coverage places the zero crossing between pixels, so small offsets are not quantised.
cv::Mat MaskRenderer::offsetEdge(const cv::Mat& a, double px) {
    cv::Mat in = a >= 0.5f, out, dIn, dOut;
    cv::bitwise_not(in, out);
    if (!cv::countNonZero(in)) return a;
    if (!cv::countNonZero(out)) return a;
    cv::distanceTransform(in, dIn, cv::DIST_L2, cv::DIST_MASK_5);
    cv::distanceTransform(out, dOut, cv::DIST_L2, cv::DIST_MASK_5);
    cv::Mat r(a.size(), CV_32F);
    cv::parallel_for_({0, a.rows}, [&](const cv::Range& rg) {
        for (int y = rg.start; y < rg.end; ++y) {
            const float *pa = a.ptr<float>(y), *pi = dIn.ptr<float>(y), *po = dOut.ptr<float>(y);
            auto* pr = r.ptr<float>(y);
            for (int x = 0; x < a.cols; ++x) {
                float sd = pi[x] > 0 ? pi[x] - 0.5f : 0.5f - po[x];
                if (std::abs(sd) < 1.f) sd = 0.5f * sd + 0.5f * (pa[x] - 0.5f);
                pr[x] = std::clamp(sd + float(px) + 0.5f, 0.f, 1.f);
            }
        }
    });
    return r;
}

// Fast guided filter with a colour guide (He et al.): the matte follows real image edges.
// Coefficients are solved at half size, then applied at full size.
static cv::Mat guidedFilter(const cv::Mat& alpha, const cv::Mat& rgba, double radius, double detail) {
    const int sub = radius >= 4 ? 2 : 1;
    const int r = std::max(1, int(std::round(radius / sub))), k = 2 * r + 1;
    const float eps = float(std::pow(10.0, -2.0 - 3.0 * detail));
    cv::Mat rgb, I, p;
    cv::cvtColor(rgba, rgb, cv::COLOR_RGBA2RGB);
    cv::Mat If;
    rgb.convertTo(If, CV_32FC3, 1 / 255.0);
    if (sub > 1) {
        cv::resize(If, I, {}, 1.0 / sub, 1.0 / sub, cv::INTER_AREA);
        cv::resize(alpha, p, I.size(), 0, 0, cv::INTER_AREA);
    } else {
        I = If;
        p = alpha;
    }
    auto box = [&](const cv::Mat& s) {
        cv::Mat d;
        cv::boxFilter(s, d, CV_32F, {k, k}, {-1, -1}, true, cv::BORDER_REFLECT);
        return d;
    };
    // Products packed into multi-channel images so each box filter pass covers several terms.
    cv::Mat IpP(p.size(), CV_32FC4), IIa(p.size(), CV_32FC3), IIb(p.size(), CV_32FC3);
    cv::parallel_for_({0, p.rows}, [&](const cv::Range& rg) {
        for (int y = rg.start; y < rg.end; ++y) {
            auto* i = I.ptr<cv::Vec3f>(y);
            auto* q = p.ptr<float>(y);
            auto* o = IpP.ptr<cv::Vec4f>(y);
            auto *a = IIa.ptr<cv::Vec3f>(y), *b = IIb.ptr<cv::Vec3f>(y);
            for (int x = 0; x < p.cols; ++x) {
                const auto& v = i[x];
                o[x] = {v[0] * q[x], v[1] * q[x], v[2] * q[x], q[x]};
                a[x] = {v[0] * v[0], v[0] * v[1], v[0] * v[2]};
                b[x] = {v[1] * v[1], v[1] * v[2], v[2] * v[2]};
            }
        }
    });
    const cv::Mat* const terms[] = {&I, &IpP, &IIa, &IIb};
    cv::Mat means[4];
    cv::parallel_for_({0, 4}, [&](const cv::Range& rg) { for (int i = rg.start; i < rg.end; ++i) means[i] = box(*terms[i]); });
    const auto& [mI, mIp, mA, mB] = means;
    cv::Mat ab(p.size(), CV_32FC4);
    cv::parallel_for_({0, p.rows}, [&](const cv::Range& rg) {
        for (int y = rg.start; y < rg.end; ++y) {
            auto* m = mI.ptr<cv::Vec3f>(y);
            auto* ip = mIp.ptr<cv::Vec4f>(y);
            auto *A = mA.ptr<cv::Vec3f>(y), *B = mB.ptr<cv::Vec3f>(y);
            auto* o = ab.ptr<cv::Vec4f>(y);
            for (int x = 0; x < p.cols; ++x) {
                const float mp = ip[x][3];
                const float c0 = ip[x][0] - m[x][0] * mp, c1 = ip[x][1] - m[x][1] * mp, c2 = ip[x][2] - m[x][2] * mp;
                const float s00 = A[x][0] - m[x][0] * m[x][0] + eps, s01 = A[x][1] - m[x][0] * m[x][1],
                            s02 = A[x][2] - m[x][0] * m[x][2], s11 = B[x][0] - m[x][1] * m[x][1] + eps,
                            s12 = B[x][1] - m[x][1] * m[x][2], s22 = B[x][2] - m[x][2] * m[x][2] + eps;
                const float i00 = s11 * s22 - s12 * s12, i01 = s02 * s12 - s01 * s22, i02 = s01 * s12 - s02 * s11;
                const float i11 = s00 * s22 - s02 * s02, i12 = s02 * s01 - s00 * s12, i22 = s00 * s11 - s01 * s01;
                const float inv = 1.f / (s00 * i00 + s01 * i01 + s02 * i02);
                const float a0 = (i00 * c0 + i01 * c1 + i02 * c2) * inv, a1 = (i01 * c0 + i11 * c1 + i12 * c2) * inv,
                            a2 = (i02 * c0 + i12 * c1 + i22 * c2) * inv;
                o[x] = {a0, a1, a2, mp - a0 * m[x][0] - a1 * m[x][1] - a2 * m[x][2]};
            }
        }
    });
    ab = box(ab);
    if (sub > 1) cv::resize(ab, ab, alpha.size(), 0, 0, cv::INTER_LINEAR);
    cv::Mat q(alpha.size(), CV_32F);
    cv::parallel_for_({0, q.rows}, [&](const cv::Range& rg) {
        for (int y = rg.start; y < rg.end; ++y) {
            auto* i = If.ptr<cv::Vec3f>(y);
            auto* c = ab.ptr<cv::Vec4f>(y);
            auto* o = q.ptr<float>(y);
            for (int x = 0; x < q.cols; ++x) {
                const float v = c[x][0] * i[x][0] + c[x][1] * i[x][1] + c[x][2] * i[x][2] + c[x][3];
                // Steepen the result: the filter alone leaves haze beside a corrected edge.
                o[x] = std::clamp((v - 0.14f) / 0.72f, 0.f, 1.f);
            }
        }
    });
    return q;
}
cv::Mat MaskRenderer::refineEdges(const cv::Mat& alpha, const cv::Mat& rgba, double radius, double detail) {
    if (radius < 0.5 || rgba.empty()) return alpha;
    cv::Mat guide = rgba;
    if (rgba.size() != alpha.size()) cv::resize(rgba, guide, alpha.size(), 0, 0, cv::INTER_LINEAR);
    // Where the matte is empty for a few radii around, the result is zero: filter only the rest. The
    // rectangle starts on a multiple of 64 so that halving and vector code split pixels as in the whole frame.
    const cv::Rect all({0, 0}, alpha.size()), used = cv::boundingRect(alpha > 0);
    cv::Mat r = cv::Mat::zeros(alpha.size(), CV_32F);
    if (used.empty()) return r;
    const int pad = 4 * int(std::ceil(radius)) + 16;
    auto down = [&](int v) { return std::max(0, v - pad) & ~63; };
    auto up = [&](int v, int end) { return end % 2 ? end : std::min(end, (v + pad + 63) & ~63); };  // an odd size does not halve exactly
    const cv::Point from(all.width % 2 ? 0 : down(used.x), all.height % 2 ? 0 : down(used.y));
    const cv::Rect part(from, cv::Point(up(used.br().x, all.width), up(used.br().y, all.height)));
    if (part == all) return guidedFilter(alpha, guide, radius, detail);
    guidedFilter(alpha(part), guide(part), radius, detail).copyTo(r(part));
    return r;
}

// The same filter on the GPU. OpenCV's own OpenCL code does the resizing and box filters.
static const char* const kGuided = R"CL(
#define AT(p, s, o, T) ((__global T*)((__global uchar*)p + o + y * s + x * (int)sizeof(T)))
#define IMG(n, T) __global T* n, int n##_s, int n##_o
#define OUT(n, T) IMG(n, T), int rows, int cols
__kernel void products(IMG(I, const float4), IMG(P, const float), IMG(A, float4), IMG(B, float4), OUT(C, float4)) {
    const int x = get_global_id(0), y = get_global_id(1);
    if (x >= cols || y >= rows) return;  // OpenCV rounds the work size up
    const float4 v = *AT(I, I_s, I_o, const float4);
    const float q = *AT(P, P_s, P_o, const float);
    *AT(A, A_s, A_o, float4) = (float4)(v.xyz * q, q);
    *AT(B, B_s, B_o, float4) = (float4)(v.x * v.xyz, 0);
    *AT(C, C_s, C_o, float4) = (float4)(v.y * v.y, v.y * v.z, v.z * v.z, 0);
}
__kernel void solve(IMG(I, const float4), IMG(P, const float4), IMG(A, const float4), IMG(B, const float4), OUT(O, float4), float eps) {
    const int x = get_global_id(0), y = get_global_id(1);
    if (x >= cols || y >= rows) return;  // OpenCV rounds the work size up
    const float3 m = AT(I, I_s, I_o, const float4)->xyz;
    const float4 ip = *AT(P, P_s, P_o, const float4), a = *AT(A, A_s, A_o, const float4), b = *AT(B, B_s, B_o, const float4);
    const float3 c = ip.xyz - m * ip.w;
    const float s00 = a.x - m.x * m.x + eps, s01 = a.y - m.x * m.y, s02 = a.z - m.x * m.z;
    const float s11 = b.x - m.y * m.y + eps, s12 = b.y - m.y * m.z, s22 = b.z - m.z * m.z + eps;
    const float i00 = s11 * s22 - s12 * s12, i01 = s02 * s12 - s01 * s22, i02 = s01 * s12 - s02 * s11;
    const float i11 = s00 * s22 - s02 * s02, i12 = s02 * s01 - s00 * s12, i22 = s00 * s11 - s01 * s01;
    const float3 r = (float3)(i00 * c.x + i01 * c.y + i02 * c.z, i01 * c.x + i11 * c.y + i12 * c.z, i02 * c.x + i12 * c.y + i22 * c.z)
                     / (s00 * i00 + s01 * i01 + s02 * i02);
    *AT(O, O_s, O_o, float4) = (float4)(r, ip.w - dot(r, m));
}
__kernel void apply(IMG(I, const float4), IMG(C, const float4), OUT(O, float)) {
    const int x = get_global_id(0), y = get_global_id(1);
    if (x >= cols || y >= rows) return;  // OpenCV rounds the work size up
    const float4 c = *AT(C, C_s, C_o, const float4);
    const float v = dot(c.xyz, AT(I, I_s, I_o, const float4)->xyz) + c.w;
    *AT(O, O_s, O_o, float) = clamp((v - 0.14f) / 0.72f, 0.f, 1.f);
}
)CL";
template <class... A>
static void runKernel(const char* name, const cv::UMat& out, A... args) {
    static const cv::ocl::ProgramSource src(kGuided);
    cv::ocl::Kernel k(name, src);
    size_t global[] = {size_t(out.cols), size_t(out.rows)};
    if (k.empty() || !k.args(args...).run(2, global, nullptr, false)) throw std::runtime_error("OpenCL kernel failed");
}
static cv::UMat refineGpu(const cv::UMat& alpha, const cv::Mat& rgba, double radius, double detail) {
    using K = cv::ocl::KernelArg;
    const int sub = radius >= 4 ? 2 : 1;
    const int r = std::max(1, int(std::round(radius / sub))), k = 2 * r + 1;
    const float eps = float(std::pow(10.0, -2.0 - 3.0 * detail));
    cv::UMat u8, full, I, p;
    rgba.copyTo(u8);
    if (u8.size() != alpha.size()) cv::resize(u8, u8, alpha.size(), 0, 0, cv::INTER_LINEAR);
    u8.convertTo(full, CV_32FC4, 1 / 255.0);
    if (sub > 1) {
        cv::resize(full, I, {}, 1.0 / sub, 1.0 / sub, cv::INTER_AREA);
        cv::resize(alpha, p, I.size(), 0, 0, cv::INTER_AREA);
    } else {
        I = full;
        p = alpha;
    }
    auto box = [&](const cv::UMat& s) {
        cv::UMat d;
        cv::boxFilter(s, d, CV_32F, {k, k}, {-1, -1}, true, cv::BORDER_REFLECT);
        return d;
    };
    cv::UMat ip(p.size(), CV_32FC4), a(p.size(), CV_32FC4), b(p.size(), CV_32FC4), ab(p.size(), CV_32FC4);
    runKernel("products", b, K::ReadOnlyNoSize(I), K::ReadOnlyNoSize(p), K::WriteOnlyNoSize(ip), K::WriteOnlyNoSize(a), K::WriteOnly(b));
    const cv::UMat mI = box(I), mP = box(ip), mA = box(a), mB = box(b);
    runKernel("solve", ab, K::ReadOnlyNoSize(mI), K::ReadOnlyNoSize(mP), K::ReadOnlyNoSize(mA), K::ReadOnlyNoSize(mB), K::WriteOnly(ab), eps);
    ab = box(ab);
    if (sub > 1) cv::resize(ab, ab, alpha.size(), 0, 0, cv::INTER_LINEAR);
    cv::UMat q(alpha.size(), CV_32F);
    runKernel("apply", q, K::ReadOnlyNoSize(full), K::ReadOnlyNoSize(ab), K::WriteOnly(q));
    return q;
}
// An object's matte up to and including "Smooth", without leaving the GPU in between. Empty if the GPU fails.
static cv::Mat objectOnGpu(const cv::Mat& field, QSize size, const cv::Mat& guide, double radius, double detail, double smooth) {
    try {
        cv::ocl::setUseOpenCL(true);  // the flag is per thread
        cv::UMat f, a;
        field.copyTo(f);
        f.convertTo(f, CV_32F, 1, -128);
        cv::resize(f, a, {size.width(), size.height()}, 0, 0, size.width() > field.cols ? cv::INTER_CUBIC : cv::INTER_AREA);
        auto clamped = [](const cv::UMat& x, double k, double o) {
            cv::UMat t;
            x.convertTo(t, CV_32F, k, o);
            cv::min(t, 1.0, t);
            cv::max(t, 0.0, t);
            return t;
        };
        a = clamped(a, 1 / 48.0, 0.5);
        if (!guide.empty()) a = refineGpu(a, guide, radius, detail);
        if (smooth > 0.2) {
            cv::UMat t;
            blurInto(a, t, smooth / 2);
            a = clamped(t, std::max(1.0, smooth), 0.5 - 0.5 * std::max(1.0, smooth));
        }
        cv::Mat r;
        a.copyTo(r);
        return r;
    } catch (const std::exception& e) {
        qWarning("GPU matte rendering stopped working, using the CPU: %s", e.what());
        MaskRenderer::setUseOpenCL(false);
        return {};
    }
}

cv::Mat MaskRenderer::fieldToAlpha(const cv::Mat& field, QSize size) {
    cv::Mat up, f;
    field.convertTo(f, CV_32F, 1, -128);
    cv::resize(f, up, {size.width(), size.height()}, 0, 0,
               size.width() > field.cols ? cv::INTER_CUBIC : cv::INTER_AREA);
    cv::Mat a;
    up.convertTo(a, CV_32F, 1 / 48.0, 0.5);
    cv::min(a, 1.0, a);
    cv::max(a, 0.0, a);
    return a;
}

void MaskRenderer::applyPaint(cv::Mat& field, const QVector<Stroke>& strokes, QSize fs) {
    const double sx = double(field.cols) / fs.width(), sy = double(field.rows) / fs.height();
    for (auto& s : strokes) {
        if (!s.paint || s.pts.isEmpty()) continue;
        cv::Mat m(field.size(), CV_8U, cv::Scalar(0));
        QImage img(m.data, m.cols, m.rows, int(m.step), QImage::Format_Grayscale8);
        QPainter p(&img);
        p.setRenderHint(QPainter::Antialiasing);
        p.scale(sx, sy);
        QPainterPath path(s.pts[0]);
        for (int i = 1; i < s.pts.size(); ++i) path.lineTo(s.pts[i]);
        if (s.pts.size() == 1) path.lineTo(s.pts[0] + QPointF(0.01, 0));
        p.strokePath(path, QPen(Qt::white, s.radius * 2, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        p.end();
        for (int y = 0; y < field.rows; ++y) {
            auto* f = field.ptr<uchar>(y);
            auto* a = m.ptr<uchar>(y);
            for (int x = 0; x < field.cols; ++x)
                f[x] = s.positive ? std::max(f[x], a[x]) : std::min(f[x], uchar(255 - a[x]));
        }
    }
}

static cv::Mat rasterize(const QPainterPath& path, bool closed, double stroke, QSize size, double scale) {
    cv::Mat m(size.height(), size.width(), CV_8U, cv::Scalar(0));
    QImage img(m.data, m.cols, m.rows, int(m.step), QImage::Format_Grayscale8);
    QPainter p(&img);
    p.setRenderHint(QPainter::Antialiasing);
    p.scale(scale, scale);
    if (closed)
        p.fillPath(path, Qt::white);
    else
        p.strokePath(path, QPen(Qt::white, stroke, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    p.end();
    cv::Mat a;
    m.convertTo(a, CV_32F, 1 / 255.0);
    return a;
}

// Softens a spline's edge by an amount that varies along it, blending smoothly from point to point.
// Same falloff as the layer's own feather, but driven by distance to the nearest part of the edge.
static void pointFeather(cv::Mat& a, const QPainterPath& path, const QVector<BezPoint>& pts, bool closed, double stroke, double scale) {
    double widest = 0;
    for (auto& p : pts) widest = std::max(widest, p.feather * scale);
    if (widest < 0.2) return;
    const int pad = int(std::ceil(widest * 2)) + 2;
    const double half = closed ? 0 : stroke * scale / 2;
    const QRectF b = path.boundingRect();
    const cv::Rect around(cv::Point(int(std::floor(std::clamp(b.left() * scale - half, -1e6, 1e6))) - pad, int(std::floor(std::clamp(b.top() * scale - half, -1e6, 1e6))) - pad),
                          cv::Point(int(std::ceil(std::clamp(b.right() * scale + half, -1e6, 1e6))) + pad, int(std::ceil(std::clamp(b.bottom() * scale + half, -1e6, 1e6))) + pad));
    const cv::Rect roi = around & cv::Rect(-pad, -pad, a.cols + 2 * pad, a.rows + 2 * pad);
    const cv::Rect inside = roi & cv::Rect(0, 0, a.cols, a.rows);
    if (inside.empty()) return;
    const cv::Mat cover = rasterize(path.translated(-roi.x / scale, -roi.y / scale), closed, stroke, {roi.width, roi.height}, scale);

    // Mark the pixels the edge runs through, with the exact position, feather and direction there.
    cv::Mat edge(roi.size(), CV_8U, cv::Scalar(255)), at(roi.size(), CV_32FC4, cv::Scalar::all(0));
    auto buried = [&](int x, int y) {  // where a shape overlaps itself, the line inside is not an edge
        for (int j = std::max(0, y - 1); j <= std::min(roi.height - 1, y + 1); ++j)
            for (int i = std::max(0, x - 1); i <= std::min(roi.width - 1, x + 1); ++i)
                if (cover.at<float>(j, i) < 0.5f) return false;
        return true;
    };
    const int n = int(pts.size()), segs = closed ? n : n - 1;
    for (int s = 0; s < segs; ++s) {  // element 0 is the move, then three per curve
        const int e = 1 + 3 * s;
        if (e + 2 >= path.elementCount()) break;
        const QPointF p0 = path.elementAt(e - 1), p1 = path.elementAt(e), p2 = path.elementAt(e + 1), p3 = path.elementAt(e + 2);
        const double f0 = pts[s].feather * scale, f1 = pts[(s + 1) % n].feather * scale;
        const double len = (QLineF(p0, p1).length() + QLineF(p1, p2).length() + QLineF(p2, p3).length()) * scale;
        const int steps = int(std::clamp(len * 2, 2.0, 200000.0));
        for (int i = 0; i <= steps; ++i) {
            const double t = double(i) / steps, u = 1 - t;
            const QPointF q = (p0 * (u * u * u) + p1 * (3 * u * u * t) + p2 * (3 * u * t * t) + p3 * (t * t * t)) * scale;
            const int x = int(std::floor(q.x())) - roi.x, y = int(std::floor(q.y())) - roi.y;
            if (x < 0 || y < 0 || x >= roi.width || y >= roi.height || (closed && buried(x, y))) continue;
            edge.at<uchar>(y, x) = 0;
            const QPointF g = (p1 - p0) * (u * u) + (p2 - p1) * (2 * u * t) + (p3 - p2) * (t * t);
            at.at<cv::Vec4f>(y, x) = {float(q.x()), float(q.y()), float(f0 + (f1 - f0) * t * t * (3 - 2 * t)), float(std::atan2(g.y(), g.x()))};
        }
    }
    if (cv::countNonZero(edge) == int(edge.total())) return;
    cv::Mat dist, label;
    cv::distanceTransform(edge, dist, label, cv::DIST_L2, cv::DIST_MASK_5, cv::DIST_LABEL_PIXEL);
    std::vector<cv::Vec4f> nearest(edge.total() + 1, cv::Vec4f::all(0));
    for (int y = 0; y < edge.rows; ++y)
        for (int x = 0; x < edge.cols; ++x)
            if (!edge.at<uchar>(y, x)) nearest[size_t(label.at<int>(y, x))] = at.at<cv::Vec4f>(y, x);
    cv::parallel_for_({inside.y, inside.y + inside.height}, [&](const cv::Range& rg) {
        for (int y = rg.start; y < rg.end; ++y) {
            auto* o = a.ptr<float>(y);
            const auto* c = cover.ptr<float>(y - roi.y);
            const auto* l = label.ptr<int>(y - roi.y);
            for (int x = inside.x; x < inside.x + inside.width; ++x) {
                const int i = x - roi.x;
                const cv::Vec4f& e = nearest[size_t(l[i])];
                const float w = e[2];
                if (w < 0.2f) continue;
                // Each pixel keeps one point of the edge, up to a pixel or so along it from the nearest: ignore that much.
                const float dx = x + 0.5f - e[0], dy = y + 0.5f - e[1], cs = std::cos(e[3]), sn = std::sin(e[3]);
                const float d = std::hypot(dx * sn - dy * cs, std::max(0.f, std::abs(dx * cs + dy * sn) - 1.5f));
                float sd = closed ? (c[i] >= 0.5f ? d : -d) : float(half) - d;
                if (closed && d < 1 && c[i] > 0.02f && c[i] < 0.98f) sd = c[i] - 0.5f;  // coverage is exact here
                // sigma is half the width, as for the layer's feather; the edge's own one-pixel ramp adds to it
                const float sigma = std::sqrt(w * w / 4 + 0.08f);
                o[x] = 0.5f * (1 + std::erf(sd / (sigma * 1.41421356f)));
            }
        }
    });
}

// Fades one-frame flicker by moving towards the median of three frames; unlike averaging,
// this leaves no ghost behind a moving edge.
static cv::Mat temporalField(const Layer& l, int frame, const cv::Mat& cur) {
    if (l.temporalSmooth <= 0.01 || l.prompts.contains(frame)) return cur;
    const MaskPtr a = l.masks.value(frame - 1), b = l.masks.value(frame + 1);
    if (!a || !b || a->field.size() != cur.size() || b->field.size() != cur.size()) return cur;
    cv::Mat lo, hi, med;
    cv::min(a->field, b->field, lo);
    cv::max(a->field, b->field, hi);
    cv::max(lo, cur, med);
    cv::min(med, hi, med);
    cv::addWeighted(cur, 1 - l.temporalSmooth, med, l.temporalSmooth, 0, med);
    return med;
}

static cv::Mat renderChildren(const QVector<Layer>& ls, const QString& parent, int frame, QSize size, double scale,
                              const GuideFn& guide, cv::Mat* tint, int depth);

static cv::Mat renderOne(const QVector<Layer>& ls, const Layer& l, int frame, QSize size, double scale,
                         const GuideFn& guide, cv::Mat* tint, int depth) {
    cv::Mat a;
    bool smoothed = false;
    if (l.kind == LayerKind::Group) {
        a = renderChildren(ls, l.id, frame, size, scale, guide, tint, depth + 1);
    } else if (l.kind == LayerKind::Spline) {
        if (l.spline.points.size() >= 2) {
            const auto pts = l.spline.at(frame);
            const QPainterPath path = shape::path(pts, l.spline.closed, effectiveTrack(ls, l, frame));
            a = rasterize(path, l.spline.closed, l.spline.strokeWidth, size, scale);
            pointFeather(a, path, pts, l.spline.closed, l.spline.strokeWidth, scale);
        }
    } else if (const MaskPtr m = l.masks.value(frame)) {
        const cv::Mat field = temporalField(l, frame, m->field);
        const cv::Mat picture = l.refineRadius * scale >= 0.5 && guide ? guide() : cv::Mat();
        if (g_opencl) a = objectOnGpu(field, size, picture, l.refineRadius * scale, l.refineDetail, l.smooth * scale);
        smoothed = !a.empty();
        if (a.empty()) {
            a = MaskRenderer::fieldToAlpha(field, size);
            if (!picture.empty()) a = MaskRenderer::refineEdges(a, picture, l.refineRadius * scale, l.refineDetail);
        }
    }
    if (a.empty()) a = cv::Mat::zeros(size.height(), size.width(), CV_32F);
    if (!smoothed && l.smooth * scale > 0.2) {
        a = MaskRenderer::blur(a, l.smooth * scale / 2);
        cv::Mat t;
        a.convertTo(t, CV_32F, std::max(1.0, l.smooth * scale), 0.5 - 0.5 * std::max(1.0, l.smooth * scale));
        cv::min(t, 1.0, t);
        cv::max(t, 0.0, a);
    }
    if (std::abs(l.expand * scale) > 0.01) a = MaskRenderer::offsetEdge(a, l.expand * scale);
    if (l.softness * scale > 0.2) a = MaskRenderer::blur(a, l.softness * scale / 3);
    if (l.feather * scale > 0.2) a = MaskRenderer::blur(a, l.feather * scale / 2);
    if (l.invert) cv::subtract(1.0, a, a);
    return a;
}

void MaskRenderer::blend(cv::Mat& acc, const cv::Mat& a, BlendOp op, double opacity) {
    const float o = float(opacity);
    cv::parallel_for_({0, acc.rows}, [&](const cv::Range& rg) {
        for (int y = rg.start; y < rg.end; ++y) {
            auto* d = acc.ptr<float>(y);
            auto* s = a.ptr<float>(y);
            const int n = acc.cols;
            switch (op) {
                case BlendOp::Add: for (int x = 0; x < n; ++x) d[x] += s[x] * o * (1 - d[x]); break;
                case BlendOp::Subtract: for (int x = 0; x < n; ++x) d[x] *= 1 - s[x] * o; break;
                case BlendOp::Intersect: for (int x = 0; x < n; ++x) d[x] *= 1 - o + s[x] * o; break;
                case BlendOp::Difference: for (int x = 0; x < n; ++x) d[x] = std::abs(d[x] - s[x] * o); break;
            }
        }
    });
}

static cv::Mat renderChildren(const QVector<Layer>& ls, const QString& parent, int frame, QSize size, double scale,
                              const GuideFn& guide, cv::Mat* tint, int depth) {
    cv::Mat acc;
    if (depth < 32)
        for (auto& l : ls) {
            if (l.parentId != parent || !l.visible) continue;
            cv::Mat a = renderOne(ls, l, frame, size, scale, guide, tint, depth);
            // A stack that starts by cutting away starts from a full matte.
            if (acc.empty())
                acc = cv::Mat(a.size(), CV_32F, cv::Scalar(l.op == BlendOp::Add || l.op == BlendOp::Difference ? 0 : 1));
            MaskRenderer::blend(acc, a, l.op, l.opacity);
            if (tint && l.kind != LayerKind::Group && l.op != BlendOp::Subtract) {
                const cv::Vec3f c(l.color.red(), l.color.green(), l.color.blue());
                cv::Mat small;
                cv::resize(a, small, tint->size(), 0, 0, cv::INTER_LINEAR);
                for (int y = 0; y < tint->rows; ++y) {
                    auto* t = tint->ptr<cv::Vec3b>(y);
                    auto* s = small.ptr<float>(y);
                    for (int x = 0; x < tint->cols; ++x)
                        if (s[x] > 0.01f)
                            for (int k = 0; k < 3; ++k) t[x][k] = uchar(t[x][k] + (c[k] - t[x][k]) * s[x]);
                }
            }
        }
    if (acc.empty()) acc = cv::Mat::zeros(size.height(), size.width(), CV_32F);
    return acc;
}

cv::Mat MaskRenderer::renderLayer(const QVector<Layer>& ls, const Layer& l, int frame, QSize size, double scale,
                                  const GuideFn& guide) {
    return renderOne(ls, l, frame, size, scale, guide, nullptr, 0);
}

MattePtr MaskRenderer::render(const QVector<Layer>& ls, int frame, QSize size, double scale, const GuideFn& guide,
                              bool tint) {
    auto m = std::make_shared<Matte>();
    if (tint) {
        cv::Vec3b first(77, 159, 255);
        for (auto& l : ls)
            if (l.visible && l.kind != LayerKind::Group) { first = {uchar(l.color.red()), uchar(l.color.green()), uchar(l.color.blue())}; break; }
        m->tint = cv::Mat(std::max(1, size.height() / 4), std::max(1, size.width() / 4), CV_8UC3, cv::Scalar(first[0], first[1], first[2]));
    }
    m->alpha = renderChildren(ls, {}, frame, size, scale, guide, tint ? &m->tint : nullptr, 0);
    return m;
}

size_t MaskRenderer::key(const QVector<Layer>& ls, int frame, QSize size) {
    size_t h = qHashMulti(0, size.width(), size.height());
    for (auto& l : ls) {
        h = qHashMulti(h, l.id, l.parentId, l.visible, int(l.op), l.invert, l.opacity, l.feather, l.softness, l.expand,
                       l.smooth, l.color.rgb());
        if (!l.visible) continue;
        if (l.kind == LayerKind::Spline) {
            const QTransform t = effectiveTrack(ls, l, frame);
            h = qHashMulti(h, l.spline.closed, l.spline.strokeWidth, t.m11(), t.m12(), t.m13(), t.m21(), t.m22(),
                           t.m23(), t.m31(), t.m32(), t.m33());
            for (auto& p : l.spline.at(frame))
                h = qHashMulti(h, p.p.x(), p.p.y(), p.in.x(), p.in.y(), p.out.x(), p.out.y(), p.feather);
        } else if (l.kind == LayerKind::Object) {
            const bool guided = l.refineRadius > 0;
            h = qHashMulti(h, guided ? frame : 0, l.refineRadius, l.refineDetail, l.temporalSmooth);
            h = qHashMulti(h, quintptr(l.masks.value(frame).get()));
            if (l.temporalSmooth > 0.01)
                h = qHashMulti(h, l.prompts.contains(frame), quintptr(l.masks.value(frame - 1).get()),
                               quintptr(l.masks.value(frame + 1).get()));
        }
    }
    return h;
}
}  // namespace roto
