#include "ui/AudioPlayer.h"
#include <QAudioDevice>
#include <QAudioSink>
#include <QIODevice>
#include <QMediaDevices>
#include <cmath>
#include <vector>
#include "media/AudioReader.h"
#include "media/Av.h"

namespace roto {
class AudioFeed : public QIODevice {  // what the sound device reads from
public:
    explicit AudioFeed(AudioPlayer& p) : m_player(p) { open(QIODevice::ReadOnly); }
    bool isSequential() const override { return true; }
    qint64 bytesAvailable() const override { return 1 << 20; }

protected:
    qint64 readData(char* out, qint64 max) override {
        const int frame = m_player.m_float ? 8 : 4, n = int(max / frame);
        if (m_player.m_float) {
            m_player.take(reinterpret_cast<float*>(out), n);
        } else {
            m_tmp.resize(size_t(n) * 2);
            m_player.take(m_tmp.data(), n);
            auto* o = reinterpret_cast<qint16*>(out);
            for (size_t i = 0; i < m_tmp.size(); ++i) o[i] = qint16(std::lround(std::clamp(m_tmp[i], -1.f, 1.f) * 32767));
        }
        return qint64(n) * frame;
    }
    qint64 writeData(const char*, qint64) override { return -1; }

private:
    AudioPlayer& m_player;
    std::vector<float> m_tmp;
};

AudioPlayer::AudioPlayer(QObject* parent) : QObject(parent), m_feed(std::make_unique<AudioFeed>(*this)) {}
AudioPlayer::~AudioPlayer() {
    stop();
    {
        std::lock_guard g(m);
        m_quit = true;
    }
    cv.notify_all();
    if (m_thread.joinable()) m_thread.join();
}

void AudioPlayer::play(const QString& path, double seconds) {
    m_since.start();
    if (m_sink) m_sink->stop();
    const QAudioDevice dev = QMediaDevices::defaultAudioOutput();
    if (dev.isNull()) return;
    QAudioFormat f;
    f.setSampleRate(std::clamp(dev.preferredFormat().sampleRate(), 8000, 192000));
    f.setChannelCount(2);
    f.setSampleFormat(QAudioFormat::Float);
    if (!dev.isFormatSupported(f)) f.setSampleFormat(QAudioFormat::Int16);
    if (!dev.isFormatSupported(f)) return;
    m_float = f.sampleFormat() == QAudioFormat::Float;
    m_sink = std::make_unique<QAudioSink>(dev, f);
    m_sink->setBufferSize(f.bytesForDuration(120000));  // rides out a busy interface thread
    m_sink->setVolume(m_muted ? 0 : 1);
    {
        std::lock_guard g(m);
        m_rate = f.sampleRate();
        m_path = path;
        m_from = seconds;
        m_ring.clear();
        m_active = true;
        ++m_serial;
    }
    if (!m_thread.joinable()) m_thread = std::thread([this] { decodeLoop(); });
    cv.notify_all();
}
void AudioPlayer::stop() {
    {
        std::lock_guard g(m);
        m_active = false;
        ++m_serial;
        m_ring.clear();
    }
    if (m_sink) m_sink->stop();
}
void AudioPlayer::setMuted(bool on) {
    m_muted = on;
    if (m_sink) m_sink->setVolume(on ? 0 : 1);
}

// The first samples are decoded: skip the time that took, then start the device.
void AudioPlayer::begin(quint64 serial) {
    {
        std::lock_guard g(m);
        if (serial != m_serial || !m_active || !m_sink) return;
        const size_t late = size_t(m_since.nsecsElapsed() / 1e9 * m_rate) * 2;
        m_ring.erase(m_ring.begin(), m_ring.begin() + std::ptrdiff_t(std::min(late, m_ring.size())));
    }
    m_taken = 0;
    m_checks = 0;
    m_sink->start(m_feed.get());
}
// Compares how fast the device consumes sound with the clock the picture follows.
void AudioPlayer::keepInStep() {
    if (!m_sink || m_sink->state() == QAudio::StoppedState) return;
    const double ahead = double(m_taken) / m_rate - m_since.nsecsElapsed() / 1e9;
    if (++m_checks == 1) m_baseline = ahead;
    if (std::abs(ahead - m_baseline) < 0.1) return;
    QString path;
    double at;
    {
        std::lock_guard g(m);
        path = m_path;
        at = m_from + m_since.nsecsElapsed() / 1e9;
    }
    play(path, at);
}

int AudioPlayer::take(float* out, int n) {
    std::unique_lock l(m);
    const size_t have = std::min(size_t(n) * 2, m_ring.size());
    std::copy_n(m_ring.begin(), have, out);
    m_ring.erase(m_ring.begin(), m_ring.begin() + std::ptrdiff_t(have));
    l.unlock();
    cv.notify_all();
    std::fill(out + have, out + size_t(n) * 2, 0.f);
    m_taken += n;
    return int(have / 2);
}

void AudioPlayer::decodeLoop() {
    std::unique_ptr<AudioReader> reader;
    QString open;
    int openRate = 0;
    quint64 serial = 0;
    bool ended = false;
    std::vector<float> chunk;
    std::unique_lock l(m);
    for (;;) {
        cv.wait(l, [&] { return m_quit || (m_active && (serial != m_serial || (!ended && m_ring.size() < size_t(m_rate)))); });  // half a second ahead
        if (m_quit) return;
        const bool fresh = serial != m_serial;
        serial = m_serial;
        const QString path = m_path;
        const int rate = m_rate;
        const double from = m_from;
        l.unlock();
        int n = 0;
        try {
            if (fresh) {
                if (!reader || open != path || openRate != rate) {
                    reader.reset();
                    reader = std::make_unique<AudioReader>(path, rate);
                    open = path;
                    openRate = rate;
                }
                reader->seek(from);
            }
            chunk.resize(size_t(rate / 5) * 2);
            if (reader) n = reader->read(chunk.data(), rate / 5);
        } catch (const MediaError&) {
            reader.reset();  // sound that cannot be decoded leaves the picture playing in silence
        }
        l.lock();
        if (serial != m_serial) continue;  // stopped or restarted meanwhile
        ended = n < rate / 5;
        m_ring.insert(m_ring.end(), chunk.begin(), chunk.begin() + std::ptrdiff_t(n) * 2);
        if (fresh) QMetaObject::invokeMethod(this, [this, serial] { begin(serial); }, Qt::QueuedConnection);
    }
}
}  // namespace roto
