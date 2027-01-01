// Plays a clip's sound alongside the picture. The picture's clock leads; sound that falls behind is
// restarted at the right place. Without an output device it does nothing.
#pragma once
#include <QElapsedTimer>
#include <QObject>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>

class QAudioSink;
class QIODevice;

namespace roto {
class AudioPlayer : public QObject {
    Q_OBJECT
public:
    explicit AudioPlayer(QObject* parent = nullptr);
    ~AudioPlayer() override;
    void play(const QString& path, double seconds);
    void stop();
    void setMuted(bool on);
    bool muted() const { return m_muted; }
    void keepInStep();  // call now and then while playing

private:
    friend class AudioFeed;
    void decodeLoop();
    void begin(quint64 serial);
    int take(float* out, int samples);  // always fills, with silence when there is nothing

    std::unique_ptr<QIODevice> m_feed;
    std::unique_ptr<QAudioSink> m_sink;
    bool m_muted = false, m_float = true;
    int m_rate = 48000;
    QElapsedTimer m_since;  // since play()
    double m_baseline = 0;
    int m_checks = 0;
    std::atomic<qint64> m_taken{0};  // samples handed to the device

    std::mutex m;
    std::condition_variable cv;
    QString m_path;
    double m_from = 0;
    quint64 m_serial = 0;
    bool m_active = false, m_quit = false;
    std::deque<float> m_ring;
    std::thread m_thread;
};
}  // namespace roto
