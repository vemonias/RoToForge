// The document data model. Everything here is a plain value type built on Qt's
// copy-on-write containers, so copying a whole clip (for undo, a render or an export
// snapshot) is cheap and worker threads can read their copy without locks.
#pragma once
#include <QByteArray>
#include <QColor>
#include <QMap>
#include <QPointF>
#include <QRectF>
#include <QSet>
#include <QSize>
#include <QString>
#include <QTransform>
#include <QUuid>
#include <QVector>
#include <memory>
#include <opencv2/core.hpp>

namespace roto {

// A segmentation result covering the full frame at any resolution. CV_8U "level set":
// 128 is the object boundary, 255 certainly inside, 0 certainly outside. Storing the
// field rather than alpha keeps edges sharp when it is scaled up to frame resolution.
struct MaskField {
    cv::Mat field;
    mutable QByteArray png;  // lazily encoded, reused by every save (written by one saver at a time)
    float confidence = 1;    // 0..1, how sure the model was; 1 when it cannot tell
    QByteArray picture;      // pictureOf() the frame it was made from; empty in older projects
};
using MaskPtr = std::shared_ptr<const MaskField>;
inline MaskPtr makeMask(cv::Mat m, float confidence = 1, QByteArray picture = {}) {
    return std::make_shared<const MaskField>(MaskField{std::move(m), {}, confidence, std::move(picture)});
}

enum class LayerKind { Group, Object, Spline };
enum class BlendOp { Add, Subtract, Intersect, Difference };
enum class Interp { Linear, Smooth, Hold };

// ---- AI object prompts -------------------------------------------------------------
struct PromptPoint {
    QPointF pos;
    bool positive = true;
    bool operator==(const PromptPoint&) const = default;
};
struct Stroke {
    QVector<QPointF> pts;
    double radius = 10;
    bool positive = true;
    bool paint = false;  // true: edits mask pixels directly; false: a hint for the model
    bool operator==(const Stroke&) const = default;
};
struct FramePrompts {
    QVector<PromptPoint> points;
    QVector<Stroke> strokes;
    QRectF box;
    MaskPtr base;  // the tracked mask this correction started from, if any
    bool hasModelHints() const;
    bool hasPaint() const;
    bool isEmpty() const { return points.isEmpty() && strokes.isEmpty() && box.isNull(); }
    bool operator==(const FramePrompts&) const = default;
    size_t hash() const;
};

// ---- Splines ------------------------------------------------------------------------
struct BezPoint {
    QPointF p, in, out;  // tangent handles are offsets from p
    Interp interp = Interp::Smooth;
    double feather = 0;  // px, softens the edge near this point
    bool operator==(const BezPoint&) const = default;
};
struct PointTrack {
    QMap<int, BezPoint> keys;
    BezPoint at(double frame) const;
    bool operator==(const PointTrack&) const = default;
};
struct Spline {
    bool closed = true;
    double strokeWidth = 12;  // used only when open
    QVector<PointTrack> points;
    QVector<BezPoint> at(double frame) const;
    QSet<int> keyFrames() const;
};

// ---- Tracking -----------------------------------------------------------------------
struct TrackPoint {
    QString id;
    QMap<int, QPointF> pos;
};

struct Layer {
    QString id = QUuid::createUuid().toString(QUuid::WithoutBraces);
    QString name;
    LayerKind kind = LayerKind::Spline;
    QColor color = QColor(0x4d, 0x9f, 0xff);
    QString parentId;  // enclosing group
    QString linkId;    // layer whose tracking motion this one follows
    bool visible = true;
    bool locked = false;

    BlendOp op = BlendOp::Add;
    bool invert = false;
    double opacity = 1.0;
    double feather = 0;   // px, full-resolution
    double softness = 0;  // px, widens the anti-aliased edge without moving it
    double expand = 0;    // px, negative contracts
    double smooth = 0;    // px, rounds off small bumps

    // Object layers
    QMap<int, FramePrompts> prompts;
    QMap<int, MaskPtr> masks;
    QSet<int> stale;  // has a mask that waits for an update: after a correction, or because the picture changed
    int trackGeneration = 0;
    double refineRadius = 6;     // px; 0 turns image-guided refinement off
    double refineDetail = 0.5;   // 0..1
    double temporalSmooth = 0.3; // 0..1

    // Spline layers
    Spline spline;

    // Motion, in any layer. Maps shape space to image space on each frame.
    QMap<int, QTransform> track;
    QVector<TrackPoint> trackers;
    int trackRef = 0;

    size_t promptsHash() const;
    QTransform ownTrackAt(int frame) const;
};

struct MediaInfo {
    QString path;
    bool isSequence = false;
    int width = 0, height = 0;
    int frameCount = 0;
    int fpsNum = 25, fpsDen = 1;
    int bitDepth = 8;
    bool hasAlpha = false, hasAudio = false, isFloat = false;
    int rotation = 0;  // clockwise quarter turns applied to the stored picture; width and height are as shown
    QString codec;
    QString version;  // changes when the file's contents do; not saved
    QString cacheKey() const { return path + "|" + version + "|" + QString::number(rotation); }
    double fps() const { return fpsDen ? double(fpsNum) / fpsDen : 25; }
    QSize size() const { return {width, height}; }
};

struct Version {
    QString name;
    QString when;
    QVector<Layer> layers;
};

struct Clip {
    QString id = QUuid::createUuid().toString(QUuid::WithoutBraces);
    QString name;
    MediaInfo media;
    QVector<Layer> layers;  // bottom to top
    QVector<Version> versions;
    int inFrame = 0, outFrame = 0;  // inclusive work range
    QString checkedVersion;         // MediaInfo::version the masks were last compared with

    int indexOf(const QString& id) const { return indexOf(layers, id); }
    Layer* layer(const QString& id);
    const Layer* layer(const QString& id) const;
    static int indexOf(const QVector<Layer>& ls, const QString& id);
};

struct Project {
    QVector<Clip> clips;
    QString activeClip;
};

// Full shape-to-image motion for a layer: own track, then link target, then parents.
QTransform effectiveTrack(const QVector<Layer>& layers, const Layer& l, int frame);
// True if making `child` depend on `target` (by link or parent) would create a loop.
bool dependsOn(const QVector<Layer>& layers, const QString& target, const QString& child);

const char* blendOpName(BlendOp op);
}  // namespace roto
