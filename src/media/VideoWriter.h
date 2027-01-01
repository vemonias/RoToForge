// Encodes RGBA frames to a movie or image sequence.
#pragma once
#include <QByteArray>
#include <QString>
#include <QVector>
#include <memory>
#include <opencv2/core.hpp>
#include "media/VideoReader.h"

struct AVFrame;

namespace roto {

struct OutputFormat {
    QString id, label, extension;  // extension without dot
    bool isSequence, alpha;
    QVector<int> bitDepths;  // per channel; 32 means float
    QString note;
};
// Only formats whose encoder exists in this FFmpeg build (and, for GPU encoders, this machine).
const QVector<OutputFormat>& outputFormats();
const OutputFormat* findFormat(const QString& id);

struct WriterConfig {
    QString path, formatId;
    int width = 0, height = 0, bitDepth = 8;
    int fpsNum = 25, fpsDen = 1;
    int quality = 80;       // 1..100
    int startNumber = 1;    // sequences
    QVector<double> times;  // per-frame seconds; empty means constant rate
    AudioSource audio;      // copied without re-encoding when the container allows it
};

class VideoWriter {
public:
    explicit VideoWriter(const WriterConfig& c);
    ~VideoWriter();
    // CV_8UC4, CV_16UC4 or CV_32FC4 RGBA. Float is linear light; write it only to float formats.
    void write(const cv::Mat& rgba) { write(prepare(rgba)); }
    // The same in two steps. prepare() is safe to call from several threads at once; write() takes frames in order.
    struct Prepared {
        std::shared_ptr<AVFrame> frame;  // in the encoder's pixel format
        QByteArray file;                 // a whole image of a sequence
    };
    Prepared prepare(const cv::Mat& rgba) const;
    void write(const Prepared& p);
    void finish();
    // Where one image of a sequence goes: name.png -> name.0001.png; "####" sets position and padding.
    static QString sequencePath(const QString& path, const QString& extension, int number);
    QString audioNote() const;  // why audio was left out, if it was
private:
    struct Impl;
    std::unique_ptr<Impl> d;
};
}  // namespace roto
