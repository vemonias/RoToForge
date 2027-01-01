// Motion tracking for splines: points, planes and free-form contours.
#pragma once
#include <QObject>
#include <atomic>
#include <thread>
#include "media/FrameServer.h"

namespace roto {

enum class TrackMethod {
    Points,  // follows the layer's own tracker points
    Planar,  // solves one motion for the texture inside the shape
    Shape    // moves every control point by local optical flow and writes keyframes
};
enum class PlanarModel { Translation, Similarity, Affine, Perspective };

struct MotionRequest {
    QString clipId, layerId;
    MediaInfo media;
    QVector<Layer> layers;
    TrackMethod method = TrackMethod::Planar;
    PlanarModel model = PlanarModel::Perspective;
    int start = 0, end = 0;  // inclusive, either direction
};

// Solves trackers' positions into one transform per frame, relative to the reference frame.
// One point gives translation, two a similarity, three or more an affine fit.
QMap<int, QTransform> solveTrackers(const QVector<TrackPoint>& pts, int ref);
// Gaussian smoothing of a noisy solve; the reference frame keeps its exact value.
QMap<int, QTransform> smoothTrack(const QMap<int, QTransform>& t, double sigma, int ref);

class MotionTracker : public QObject {
    Q_OBJECT
public:
    explicit MotionTracker(FrameCache& cache) : m_cache(cache) { qRegisterMetaType<QVector<QPointF>>(); }
    ~MotionTracker() override { stop(); }
    quint64 start(const MotionRequest& r);  // stops any earlier run; returns this run's number
    void cancel() { m_stop = true; }
    void stop();
    bool isRunning() const { return m_running; }
    void setHardwareDecode(bool on) { m_hw = on; }
signals:
    // `run` is the number start() returned: results can still be queued after a run was cancelled.
    void transformReady(QString clip, QString layer, int frame, QTransform t, double confidence, quint64 run);
    void pointsReady(QString clip, QString layer, int frame, QVector<QPointF> pts, quint64 run);  // tracker points
    void shapeReady(QString clip, QString layer, int frame, QVector<QPointF> pts, quint64 run);   // control points, image space
    void progress(int done, int total);
    void finished(QString message, quint64 run);  // empty when the whole range was tracked

private:
    void run(MotionRequest r);
    FrameCache& m_cache;
    std::atomic<bool> m_stop{false}, m_running{false}, m_hw{true};
    quint64 m_run = 0;  // changed only while no thread runs
    std::thread m_thread;
};
}  // namespace roto
