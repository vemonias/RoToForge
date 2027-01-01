// Turns layers into mattes. Pure functions of their inputs: safe to call from any thread.
#pragma once
#include <functional>
#include "core/Lru.h"
#include "core/Model.h"

namespace roto {

struct Matte {
    cv::Mat alpha;  // CV_32F, 0..1
    cv::Mat tint;   // CV_8UC3 RGB, per-object overlay colour (only when requested)
};
using MattePtr = std::shared_ptr<const Matte>;

// Supplies the RGBA8 picture at the render size for image-guided edge refinement.
using GuideFn = std::function<cv::Mat()>;

class MaskRenderer {
public:
    // scale: render size divided by full-resolution size.
    static MattePtr render(const QVector<Layer>& layers, int frame, QSize size, double scale,
                           const GuideFn& guide, bool tint);
    static cv::Mat renderLayer(const QVector<Layer>& layers, const Layer& l, int frame, QSize size,
                               double scale, const GuideFn& guide);
    // Identifies the pixels render() would produce. Equal keys mean an equal matte, so caches
    // need no invalidation: an edit that does not touch a frame leaves that frame's key alone.
    static size_t key(const QVector<Layer>& layers, int frame, QSize size);

    static void blend(cv::Mat& acc, const cv::Mat& a, BlendOp op, double opacity);
    static cv::Mat refineEdges(const cv::Mat& alpha, const cv::Mat& rgba, double radius, double detail);
    static cv::Mat offsetEdge(const cv::Mat& alpha, double px);
    static cv::Mat blur(const cv::Mat& a, double sigma);
    static cv::Mat fieldToAlpha(const cv::Mat& field, QSize size);
    static void applyPaint(cv::Mat& field, const QVector<Stroke>& strokes, QSize frameSize);

    static void setUseOpenCL(bool on);
    static bool usesOpenCL();
};
}  // namespace roto
