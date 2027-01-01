// Decodes a clip's sound to interleaved stereo float samples at a chosen rate.
#pragma once
#include <QString>
#include <memory>

struct AVFormatContext;
namespace roto {
class AudioReader {
public:
    AudioReader(const QString& path, int sampleRate);  // throws MediaError, also when there is no sound
    ~AudioReader();
    void seek(double seconds);  // measured from the first video frame; sample accurate
    // Returns the number of stereo samples written; fewer than asked only at the end.
    int read(float* out, int samples);

private:
    struct Impl;
    std::unique_ptr<Impl> d;
};
// Seconds into the file at which its picture starts; 0 if there is none.
double pictureStart(AVFormatContext* f);
}  // namespace roto
