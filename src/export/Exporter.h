// Renders and encodes on background threads from a snapshot, so editing can continue meanwhile.
#pragma once
#include <QColor>
#include <QJsonObject>
#include <QObject>
#include <atomic>
#include <thread>
#include "media/VideoWriter.h"

namespace roto {

enum class ExportContent { Foreground, Matte, Composite, Overlay };

struct ExportSettings {
    QString path, formatId = "prores4444";
    ExportContent content = ExportContent::Foreground;
    int bitDepth = 10, quality = 80, startNumber = 1;
    bool premultiplied = false, audio = true;
    QColor background = Qt::black;
    int first = 0, last = 0;
    QJsonObject toJson() const;  // preset: everything except path and range
    void applyPreset(const QJsonObject& o);
};

class Exporter : public QObject {
    Q_OBJECT
public:
    ~Exporter() override { cancel(); if (m_thread.joinable()) m_thread.join(); }
    void start(const Clip& clip, const ExportSettings& s, bool hwDecode);
    void cancel() { m_stop = true; }
    bool isRunning() const { return m_running; }
    // Frames in range where an AI object has no mask yet.
    static int missingFrames(const Clip& clip, int first, int last);
    // One finished frame, as written to the file (also used for tests).
    static cv::Mat compose(const cv::Mat& src, const QVector<Layer>& layers, int frame, const ExportSettings& s, bool srcLinear, const cv::Mat& guide);
signals:
    void progress(int done, int total, double fps);
    void finished(bool ok, QString message);  // on success, the message is an optional note

private:
    QString run(const Clip& clip, const ExportSettings& s, bool hw);
    std::atomic<bool> m_stop{false}, m_running{false};
    std::thread m_thread;
};
}  // namespace roto
