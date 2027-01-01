// Spline geometry: flattening, hit testing and edits that stay correct across keyframes.
#pragma once
#include <QPainterPath>
#include "core/Model.h"

namespace roto::shape {
QPainterPath path(const QVector<BezPoint>& pts, bool closed, const QTransform& t = {});
QPointF evalSegment(const BezPoint& a, const BezPoint& b, double t);

struct SegmentHit { int segment = -1; double t = 0; double distance = 1e18; };
SegmentHit nearestSegment(const QVector<BezPoint>& pts, bool closed, QPointF p);

// Splits segment `seg` at parameter t on every keyframe of its two ends, so the shape is unchanged.
// Returns the index of the new point.
int insertPoint(Spline& s, int seg, double t, int frame);
void removePoint(Spline& s, int idx);

// Writes one point's value on a frame. With autoKey off and existing keys elsewhere, the whole
// animation is offset instead, matching how layer properties behave without a key.
void setPoint(Spline& s, int idx, int frame, const BezPoint& v, bool autoKey);
void setKeyAll(Spline& s, int frame);
bool removeKey(Spline& s, int frame);
void moveKey(Spline& s, int from, int to);
void setInterp(Spline& s, int frame, Interp i);

Spline rectangle(QRectF r, int frame);
Spline ellipse(QRectF r, int frame);
// Outlines of a soft mask as editable Bezier splines at frame resolution; largest first.
QVector<Spline> fromMask(const cv::Mat& alpha32f, double tolerancePx, int frame);
}  // namespace roto::shape
