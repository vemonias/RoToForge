// Decodes on background threads and keeps recent frames in memory. The viewer, the AI engine and
// the trackers all read through the same cache, so a frame is decoded once.
#pragma once
#include <QObject>
#include <QString>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include "core/Lru.h"
#include "media/VideoReader.h"

namespace roto {

struct FrameKey {
    QString media;  // MediaInfo::cacheKey()
    int frame, div;
    bool operator==(const FrameKey&) const = default;
};
struct FrameKeyHash {
    size_t operator()(const FrameKey& k) const { return qHashMulti(0, k.media, k.frame, k.div); }
};
using FrameCache = Lru<FrameKey, cv::Mat, FrameKeyHash>;

// A synchronous reader for worker threads. Consults the shared cache first, and when read
// backwards it decodes whole runs so each group of pictures is only decoded once.
class CachedReader {
public:
    CachedReader(MediaInfo info, FrameCache& cache, bool hw) : m_info(std::move(info)), m_cache(cache), m_hw(hw) {}
    cv::Mat get(int frame, int div, int direction = 1);
    const MediaInfo& info() const { return m_info; }
    VideoReader& reader();
    double lastDecodeMs = 0;

private:
    MediaInfo m_info;
    FrameCache& m_cache;
    bool m_hw;
    std::unique_ptr<VideoReader> m_reader;
};

class FrameServer : public QObject {
    Q_OBJECT
public:
    explicit FrameServer(size_t budget);
    ~FrameServer() override;
    void setSource(const MediaInfo& info);
    void clearSource();
    void setHardwareDecode(bool on) { m_hw = on; }
    bool hardwareDecode() const { return m_hw; }
    // Frame to show now; frames ahead in `direction` are then decoded in the background.
    void request(int frame, int div, int direction, int first, int last);
    cv::Mat cached(int frame, int div) const;
    bool has(int frame, int div) const;
    FrameCache& cache() { return m_cache; }
    double decodeMs() const { return m_ms; }
    QString decoderName() const;
signals:
    void frameReady(int frame, int div);
    void failed(QString message);

private:
    void run();
    FrameCache m_cache;
    mutable std::mutex m;
    std::condition_variable cv;
    MediaInfo m_info;
    int m_frame = -1, m_div = 1, m_dir = 1, m_first = 0, m_last = 0;
    quint64 m_serial = 0, m_sourceSerial = 0;
    bool m_quit = false;
    std::atomic<bool> m_hw{true};
    std::atomic<double> m_ms{0};
    QString m_name;
    std::thread m_thread;
};
}  // namespace roto
