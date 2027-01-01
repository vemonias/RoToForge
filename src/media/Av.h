// RAII helpers around libav.
#pragma once
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/channel_layout.h>
#include <libavutil/display.h>
#include <libavutil/hwcontext.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}
#include <QString>
#include <memory>
#include <stdexcept>

namespace roto {
struct AvDel {
    void operator()(AVFormatContext* p) const { avformat_close_input(&p); }
    void operator()(AVCodecContext* p) const { avcodec_free_context(&p); }
    void operator()(AVFrame* p) const { av_frame_free(&p); }
    void operator()(AVPacket* p) const { av_packet_free(&p); }
    void operator()(SwsContext* p) const { sws_freeContext(p); }
    void operator()(AVBufferRef* p) const { av_buffer_unref(&p); }
};
template <class T> using AvPtr = std::unique_ptr<T, AvDel>;

struct MediaError : std::runtime_error { using std::runtime_error::runtime_error; };
inline std::string avErr(int e) {
    char b[AV_ERROR_MAX_STRING_SIZE] = {};
    av_strerror(e, b, sizeof b);
    return b;
}
inline int avCheck(int r, const char* what) {
    if (r < 0) throw MediaError(std::string(what) + ": " + avErr(r));
    return r;
}
// Applies the stream's matrix and range on the YUV side; RGB is always full range.
void setSwsColors(SwsContext* s, int cspace, int height, bool srcFull, bool dstFull);
}  // namespace roto
