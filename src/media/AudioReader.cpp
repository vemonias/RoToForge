#include "media/AudioReader.h"
#include <algorithm>
#include <cmath>
#include <vector>
#include "media/Av.h"
extern "C" {
#include <libswresample/swresample.h>
}

namespace roto {
double pictureStart(AVFormatContext* f) {
    const int v = av_find_best_stream(f, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (v < 0 || f->streams[v]->start_time == AV_NOPTS_VALUE) return 0;
    return f->streams[v]->start_time * av_q2d(f->streams[v]->time_base);
}

struct SwrDel { void operator()(SwrContext* p) const { swr_free(&p); } };

struct AudioReader::Impl {
    AvPtr<AVFormatContext> fmt;
    AvPtr<AVCodecContext> dec;
    AvPtr<AVPacket> pkt{av_packet_alloc()};
    AvPtr<AVFrame> frame{av_frame_alloc()};
    std::unique_ptr<SwrContext, SwrDel> swr;
    int index = -1, rate = 48000;
    double origin = 0;
    std::vector<float> buf;  // decoded, not yet handed out
    size_t pos = 0;
    bool eof = false, aligned = false;
    double target = 0;  // stream seconds the next sample should have, until aligned
    int64_t skip = 0;   // samples still to drop; negative: silence to add first

    void openSwr() {
        SwrContext* s = nullptr;
        AVChannelLayout out = AV_CHANNEL_LAYOUT_STEREO, in{};
        if (dec->ch_layout.order == AV_CHANNEL_ORDER_UNSPEC) av_channel_layout_default(&in, dec->ch_layout.nb_channels);
        else av_channel_layout_copy(&in, &dec->ch_layout);
        const int r = swr_alloc_set_opts2(&s, &out, AV_SAMPLE_FMT_FLT, rate, &in, dec->sample_fmt, dec->sample_rate, 0, nullptr);
        av_channel_layout_uninit(&in);
        swr.reset(s);
        avCheck(r, "Could not convert the sound");
        avCheck(swr_init(s), "Could not convert the sound");
    }
    void convert(const AVFrame* f) {
        const int cap = swr_get_out_samples(swr.get(), f ? f->nb_samples : 0);
        if (cap <= 0) return;
        const size_t at = buf.size();
        buf.resize(at + size_t(cap) * 2);
        auto* o = reinterpret_cast<uint8_t*>(buf.data() + at);
        const int n = swr_convert(swr.get(), &o, cap, f ? const_cast<const uint8_t**>(f->extended_data) : nullptr, f ? f->nb_samples : 0);
        buf.resize(at + size_t(std::max(0, n)) * 2);
    }
    void align(const AVFrame* f) {  // drop what precedes the target, or fill a gap before the sound begins
        if (aligned) return;
        const int64_t ts = f->best_effort_timestamp;
        const double start = ts == AV_NOPTS_VALUE ? target : ts * av_q2d(fmt->streams[index]->time_base);
        if (start + double(f->nb_samples) / f->sample_rate <= target) return;  // wholly before: skipped by the caller
        skip = std::llround((target - start) * rate);
        aligned = true;
    }
    bool more() {  // decodes until there is something to hand out
        while (!eof) {
            const int r = avcodec_receive_frame(dec.get(), frame.get());
            if (r == 0) {
                align(frame.get());
                if (!aligned) continue;
                const size_t before = buf.size();
                if (skip < 0) buf.insert(buf.end(), size_t(-skip) * 2, 0.f), skip = 0;
                const size_t mid = buf.size();
                convert(frame.get());
                if (skip > 0) {
                    const size_t n = std::min(size_t(skip) * 2, buf.size() - mid);
                    buf.erase(buf.begin() + std::ptrdiff_t(mid), buf.begin() + std::ptrdiff_t(mid + n));
                    skip -= int64_t(n / 2);
                }
                if (buf.size() > before) return true;
            } else if (r == AVERROR(EAGAIN)) {
                const int e = av_read_frame(fmt.get(), pkt.get());
                if (e < 0) avcodec_send_packet(dec.get(), nullptr);
                else {
                    if (pkt->stream_index == index) avcodec_send_packet(dec.get(), pkt.get());  // a damaged packet is skipped
                    av_packet_unref(pkt.get());
                }
            } else {
                eof = true;
                const size_t before = buf.size();
                if (aligned) convert(nullptr);
                return buf.size() > before;
            }
        }
        return false;
    }
};

AudioReader::AudioReader(const QString& path, int sampleRate) : d(std::make_unique<Impl>()) {
    d->rate = sampleRate;
    AVFormatContext* f = nullptr;
    avCheck(avformat_open_input(&f, path.toUtf8().constData(), nullptr, nullptr), "Could not open file");
    d->fmt.reset(f);
    avCheck(avformat_find_stream_info(f, nullptr), "Could not read streams");
    const AVCodec* codec = nullptr;
    d->index = avCheck(av_find_best_stream(f, AVMEDIA_TYPE_AUDIO, -1, -1, &codec, 0), "No sound");
    d->origin = pictureStart(f);
    for (unsigned i = 0; i < f->nb_streams; ++i)
        if (int(i) != d->index) f->streams[i]->discard = AVDISCARD_ALL;  // no need to read the picture
    d->dec.reset(avcodec_alloc_context3(codec));
    avCheck(avcodec_parameters_to_context(d->dec.get(), f->streams[d->index]->codecpar), "Bad stream parameters");
    d->dec->pkt_timebase = f->streams[d->index]->time_base;
    avCheck(avcodec_open2(d->dec.get(), codec, nullptr), "Could not open decoder");
    seek(0);
}
AudioReader::~AudioReader() = default;

void AudioReader::seek(double s) {
    const AVStream* st = d->fmt->streams[d->index];
    d->target = d->origin + s;
    // Start a little early: some codecs need a few packets before their output is right.
    av_seek_frame(d->fmt.get(), d->index, int64_t((d->target - 0.1) / av_q2d(st->time_base)), AVSEEK_FLAG_BACKWARD);
    avcodec_flush_buffers(d->dec.get());
    d->openSwr();
    d->buf.clear();
    d->pos = 0;
    d->skip = 0;
    d->eof = d->aligned = false;
}
int AudioReader::read(float* out, int n) {
    int done = 0;
    while (done < n) {
        const size_t have = (d->buf.size() - d->pos) / 2;
        if (!have) {
            d->buf.clear();
            d->pos = 0;
            if (!d->more()) break;
            continue;
        }
        const size_t k = std::min(have, size_t(n - done));
        std::copy_n(d->buf.data() + d->pos, k * 2, out + size_t(done) * 2);
        d->pos += k * 2;
        done += int(k);
    }
    return done;
}
}  // namespace roto
