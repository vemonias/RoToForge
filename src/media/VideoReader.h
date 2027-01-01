// Frame-accurate random access to a video file or numbered image sequence.
#pragma once
#include <QString>
#include <QStringList>
#include <opencv2/core.hpp>
#include <vector>
#include "core/Model.h"

namespace roto {

enum class PixelKind { Rgba8, Rgba16, RgbaF32 };  // F32 keeps EXR values linear and unclamped

struct AudioSource { QString path; double start = 0, end = 0; };

// Not thread safe: each thread that decodes owns its own reader.
class VideoReader {
public:
    explicit VideoReader(const QString& path, bool hwDecode = true);
    explicit VideoReader(const MediaInfo& info, bool hwDecode = true);
    ~VideoReader();
    const MediaInfo& info() const;
    // Presentation time of a frame in seconds from the first frame; keeps variable timing.
    double timeOf(int frame) const;
    // div: 1, 2, 4 ... decoded size divisor. Throws MediaError.
    cv::Mat read(int frame, PixelKind kind = PixelKind::Rgba8, int div = 1);
    QString decoderName() const;  // e.g. "h264 (cuda)"
    static cv::Size scaledSize(QSize full, int div);
    static QString fileVersion(const QString& path);  // from size and modification time, of every image in a sequence
    static QStringList findSequence(const QString& path);  // empty when not a numbered sequence
    static QString missingImages(const QStringList& sequence);  // such as "11-14, 20"; empty when none is missing

private:
    struct Impl;
    std::unique_ptr<Impl> d;
};
}  // namespace roto
