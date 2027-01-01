// Schedules segmentation and tracking on one inference thread. Interactive requests always run
// before the next tracked frame, so clicking stays quick while a long track is in progress.
#pragma once
#include <QElapsedTimer>
#include <QObject>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include "ai/Backend.h"
#include "media/FrameServer.h"

namespace roto {

struct TrackRequest {
    QString clipId;
    MediaInfo media;
    QVector<Layer> layers;  // the objects to track, as they are now
    int start = 0, first = 0, last = 0;
    bool forward = true, backward = true;
    // After a correction: stop an object at its next prompted frame, where its old masks run out
    // (unless extend is set), or once new masks match the old ones.
    bool correction = false, extend = false;
};

class AiEngine : public QObject {
    Q_OBJECT
public:
    explicit AiEngine(FrameCache& cache);
    ~AiEngine() override;

    static int decodeDiv(const MediaInfo& m);  // the size at which it reads frames
    void setOptions(const AiOptions& o);  // (re)loads the model in the background
    void setHardwareDecode(bool on) { m_hw = on; }
    void segment(const QString& clipId, const MediaInfo& media, const Layer& layer, int frame);
    quint64 track(const TrackRequest& r);
    void cancelTrack(quint64 id);
    bool isTracking() const { return m_tracking; }

    QString backendName() const;
    QString device() const;
    QString problem() const;
    double frameMs() const { return m_ms; }
    size_t cacheBytes() const { return m_cacheBytes; }

signals:
    // promptsHash and generation identify the layer state the result belongs to.
    void maskReady(QString clipId, QString layerId, int frame, roto::MaskPtr mask, quint64 promptsHash, int generation, bool interactive);
    void trackProgress(quint64 id, int done, int total, double fps, double etaSeconds, int frame);
    void trackFinished(quint64 id, QString error, bool cancelled);
    void segmentFailed(QString error);
    void busyChanged(bool interactive);
    void modelChanged(QString name, QString device, QString error);

private:
    struct SegJob { QString clip; MediaInfo media; Layer layer; int frame; };
    struct Run;
    void loop();
    void doSegment(const SegJob& j);
    bool step(Run& r);  // false when finished
    AiFrame load(const MediaInfo& m, int frame, int dir);
    ObjectState& state(const QString& layerId);
    void condition(const MediaInfo& m, const Layer& l);
    CachedReader& reader(const MediaInfo& m);

    FrameCache& m_frames;
    mutable std::mutex m;
    std::condition_variable cv;
    bool m_quit = false, m_reload = true;
    AiOptions m_opts;
    std::deque<SegJob> m_segments;
    std::deque<std::pair<quint64, TrackRequest>> m_tracks;
    std::set<quint64> m_cancelled;
    quint64 m_nextId = 1;
    std::atomic<bool> m_tracking{false}, m_hw{true};
    std::atomic<double> m_ms{0};
    std::atomic<size_t> m_cacheBytes{0};
    QString m_name, m_device, m_problem;

    // Used only on the inference thread (the reader also by its one prefetch task at a time).
    std::unique_ptr<SegmentationBackend> m_backend;
    std::map<QString, std::unique_ptr<ObjectState>> m_states;
    std::unique_ptr<CachedReader> m_reader;
    QString m_picturesOf;             // cacheKey() of the clip below
    QHash<int, QByteArray> m_pictures;  // by frame
    std::thread m_thread;
};
}  // namespace roto
Q_DECLARE_METATYPE(roto::MaskPtr)
