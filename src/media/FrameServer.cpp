#include "media/FrameServer.h"
#include <QElapsedTimer>

namespace roto {

static size_t matBytes(const cv::Mat& m) { return m.total() * m.elemSize(); }

VideoReader& CachedReader::reader() {
    if (!m_reader) m_reader = std::make_unique<VideoReader>(m_info, m_hw);
    return *m_reader;
}
cv::Mat CachedReader::get(int f, int div, int dir) {
    if (auto c = m_cache.get({m_info.cacheKey(), f, div})) return *c;
    QElapsedTimer t;
    t.start();
    const int first = dir < 0 && !m_info.isSequence ? std::max(0, f - 11) : f;
    cv::Mat r;
    for (int i = first; i <= f; ++i) {
        if (i != f && m_cache.contains({m_info.cacheKey(), i, div})) continue;
        r = reader().read(i, PixelKind::Rgba8, div);
        m_cache.put({m_info.cacheKey(), i, div}, r, matBytes(r));
    }
    lastDecodeMs = t.nsecsElapsed() / 1e6 / (f - first + 1);
    return r;
}

FrameServer::FrameServer(size_t budget) : m_cache(budget), m_thread([this] { run(); }) {}
FrameServer::~FrameServer() {
    {
        std::lock_guard g(m);
        m_quit = true;
    }
    cv.notify_all();
    m_thread.join();
}
void FrameServer::setSource(const MediaInfo& i) {
    std::lock_guard g(m);
    m_info = i;
    m_frame = -1;
    ++m_sourceSerial;
    ++m_serial;
}
void FrameServer::clearSource() { setSource({}); }
void FrameServer::request(int f, int div, int dir, int first, int last) {
    {
        std::lock_guard g(m);
        m_frame = f;
        m_div = div;
        m_dir = dir < 0 ? -1 : 1;
        m_first = first;
        m_last = last;
        ++m_serial;
    }
    cv.notify_all();
}
cv::Mat FrameServer::cached(int f, int div) const {
    QString media;
    {
        std::lock_guard g(m);
        media = m_info.cacheKey();
    }
    return const_cast<FrameCache&>(m_cache).get({media, f, div}).value_or(cv::Mat());
}
bool FrameServer::has(int f, int div) const {
    std::lock_guard g(m);
    return m_cache.contains({m_info.cacheKey(), f, div});
}
QString FrameServer::decoderName() const {
    std::lock_guard g(m);
    return m_name;
}

void FrameServer::run() {
    std::unique_ptr<CachedReader> reader;
    quint64 seen = 0, source = ~0ull;
    for (;;) {
        std::unique_lock l(m);
        cv.wait(l, [&] { return m_quit || (m_serial != seen && m_frame >= 0); });
        if (m_quit) return;
        seen = m_serial;
        const MediaInfo info = m_info;
        const int f = m_frame, div = m_div, dir = m_dir, first = m_first, last = m_last;
        const quint64 src = m_sourceSerial;
        l.unlock();
        try {
            if (src != source) {
                reader = std::make_unique<CachedReader>(info, m_cache, m_hw);
                source = src;
            }
            const size_t bytes = size_t(VideoReader::scaledSize(info.size(), div).area()) * 4;
            const int ahead = int(std::min<size_t>(120, m_cache.budget() / 2 / std::max<size_t>(1, bytes)));
            for (int i = 0; i <= ahead; ++i) {
                const int n = f + i * dir;
                if (n < first || n > last) break;
                {
                    std::lock_guard g(m);
                    if (m_quit || m_sourceSerial != src) break;
                    // A newer request interrupts read-ahead, but never the frame being asked for.
                    if (i > 0 && m_serial != seen) break;
                }
                if (m_cache.contains({info.cacheKey(), n, div})) {
                    if (i == 0) emit frameReady(n, div);
                    continue;
                }
                reader->get(n, div, dir);
                m_ms = m_ms * 0.9 + reader->lastDecodeMs * 0.1;
                if (i == 0) {
                    std::lock_guard g(m);
                    m_name = reader->reader().decoderName();
                }
                emit frameReady(n, div);
            }
        } catch (const std::exception& e) {
            emit failed(QString::fromUtf8(e.what()));
        }
    }
}
}  // namespace roto
