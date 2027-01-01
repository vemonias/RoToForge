#include "media/VideoWriter.h"
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <cmath>
#include <mutex>
#include "media/AudioReader.h"
#include "media/Av.h"

namespace roto {
namespace {
struct Codec {
    const char *id, *label, *ext, *encoder;
    bool seq, alpha;
    std::vector<std::pair<int, AVPixelFormat>> fmts;  // bit depth -> pixel format
    const char* note;
};
const std::vector<Codec>& table() {
    static const std::vector<Codec> t = {
        {"prores4444", "ProRes 4444 (alpha)", "mov", "prores_ks", false, true, {{10, AV_PIX_FMT_YUVA444P10LE}}, "Best choice for editing apps"},
        {"prores422", "ProRes 422 HQ", "mov", "prores_ks", false, false, {{10, AV_PIX_FMT_YUV422P10LE}}, "No transparency"},
        {"qtrle", "QuickTime Animation (alpha)", "mov", "qtrle", false, true, {{8, AV_PIX_FMT_ARGB}}, "Lossless, large files"},
        {"pngmov", "PNG in MOV (alpha)", "mov", "png", false, true, {{8, AV_PIX_FMT_RGBA}, {16, AV_PIX_FMT_RGBA64BE}}, "Lossless"},
        {"vp9", "WebM VP9 (alpha)", "webm", "libvpx-vp9", false, true, {{8, AV_PIX_FMT_YUVA420P}}, "For web playback"},
        {"ffv1", "FFV1 in MKV (alpha)", "mkv", "ffv1", false, true, {{8, AV_PIX_FMT_BGRA}, {16, AV_PIX_FMT_GBRAP16LE}}, "Lossless archive"},
        {"h264", "H.264 MP4", "mp4", "libx264", false, false, {{8, AV_PIX_FMT_YUV420P}}, "No transparency"},
        {"h265", "H.265 MP4", "mp4", "libx265", false, false, {{8, AV_PIX_FMT_YUV420P}, {10, AV_PIX_FMT_YUV420P10LE}}, "No transparency"},
        {"h264_nvenc", "H.264 MP4 (NVIDIA)", "mp4", "h264_nvenc", false, false, {{8, AV_PIX_FMT_YUV420P}}, "GPU encoded, no transparency"},
        {"hevc_nvenc", "H.265 MP4 (NVIDIA)", "mp4", "hevc_nvenc", false, false, {{8, AV_PIX_FMT_YUV420P}, {10, AV_PIX_FMT_P010LE}}, "GPU encoded, no transparency"},
        {"h264_amf", "H.264 MP4 (AMD)", "mp4", "h264_amf", false, false, {{8, AV_PIX_FMT_YUV420P}}, "GPU encoded, no transparency"},
        {"h264_qsv", "H.264 MP4 (Intel)", "mp4", "h264_qsv", false, false, {{8, AV_PIX_FMT_NV12}}, "GPU encoded, no transparency"},
        {"h264_videotoolbox", "H.264 MP4 (Apple)", "mp4", "h264_videotoolbox", false, false, {{8, AV_PIX_FMT_YUV420P}}, "GPU encoded, no transparency"},
        {"png", "PNG sequence (alpha)", "png", "png", true, true, {{8, AV_PIX_FMT_RGBA}, {16, AV_PIX_FMT_RGBA64BE}}, ""},
        {"tiff", "TIFF sequence (alpha)", "tif", "tiff", true, true, {{8, AV_PIX_FMT_RGBA}, {16, AV_PIX_FMT_RGBA64LE}}, ""},
        {"exr", "OpenEXR sequence (alpha)", "exr", "exr", true, true, {{16, AV_PIX_FMT_GBRAPF32LE}, {32, AV_PIX_FMT_GBRAPF32LE}}, "Linear light, half or full float"},
        {"jpeg", "JPEG sequence", "jpg", "mjpeg", true, false, {{8, AV_PIX_FMT_YUVJ444P}}, "No transparency"},
    };
    return t;
}
const Codec* codec(const QString& id) {
    for (auto& c : table())
        if (id == c.id) return &c;
    return nullptr;
}
void setOpts(AVCodecContext* c, const Codec& k, int q, int bits) {
    const QByteArray id = k.id;
    auto set = [&](const char* n, const char* v) { av_opt_set(c->priv_data, n, v, 0); };
    auto crf = [&](int best, int worst) { return QByteArray::number(worst - (worst - best) * q / 100); };
    if (id == "prores4444") { set("profile", "4444"); set("alpha_bits", "16"); set("vendor", "apl0"); }
    else if (id == "prores422") { set("profile", "hq"); set("vendor", "apl0"); }
    else if (id == "vp9") { c->bit_rate = 0; set("crf", crf(8, 50)); set("row-mt", "1"); set("cpu-used", "4"); set("auto-alt-ref", "0"); }
    else if (id == "h264" || id == "h265") { set("crf", crf(8, 36)); set("preset", "medium"); if (id == "h265") { c->codec_tag = MKTAG('h', 'v', 'c', '1'); set("x265-params", "log-level=error"); } }
    else if (id.endsWith("nvenc")) { set("preset", "p5"); set("rc", "vbr"); set("cq", crf(12, 38)); c->bit_rate = 0; }
    else if (id == "h264_amf" || id == "h264_qsv" || id == "h264_videotoolbox") { c->bit_rate = int64_t(c->width) * c->height * 30 * q / 400; }
    else if (id == "exr") { set("compression", "zip16"); set("format", bits == 16 ? "half" : "float"); }
    else if (id == "png" || id == "pngmov") { c->compression_level = 3; }
    else if (id == "tiff") { set("compression_algo", "deflate"); }
    else if (id == "jpeg") { c->flags |= AV_CODEC_FLAG_QSCALE; c->global_quality = FF_QP2LAMBDA * (1 + (100 - q) * 30 / 100); }
}
bool works(const Codec& k) {
    const AVCodec* e = avcodec_find_encoder_by_name(k.encoder);
    if (!e) return false;
    if (!(e->capabilities & (AV_CODEC_CAP_HARDWARE | AV_CODEC_CAP_HYBRID)) && !strstr(k.encoder, "nvenc") && !strstr(k.encoder, "amf") && !strstr(k.encoder, "qsv"))
        return true;
    AvPtr<AVCodecContext> c(avcodec_alloc_context3(e));  // a GPU encoder counts only if it opens here
    c->width = c->height = 256;
    c->pix_fmt = k.fmts[0].second;
    c->time_base = {1, 25};
    c->framerate = {25, 1};
    c->bit_rate = 1000000;
    const int lvl = av_log_get_level();
    av_log_set_level(AV_LOG_QUIET);
    const bool ok = avcodec_open2(c.get(), e, nullptr) >= 0;
    av_log_set_level(lvl);
    return ok;
}
}  // namespace

const QVector<OutputFormat>& outputFormats() {
    static const QVector<OutputFormat> v = [] {
        QVector<OutputFormat> r;
        for (auto& k : table()) {
            if (!works(k)) continue;
            QVector<int> bits;
            for (auto& f : k.fmts) bits << f.first;
            r.push_back({k.id, k.label, k.ext, k.seq, k.alpha, bits, k.note});
        }
        return r;
    }();
    return v;
}
const OutputFormat* findFormat(const QString& id) {
    for (auto& f : outputFormats())
        if (f.id == id) return &f;
    return nullptr;
}

struct VideoWriter::Impl {
    WriterConfig c;
    const Codec* k;
    AvPtr<AVCodecContext> enc;
    AVFormatContext* fmt = nullptr;
    AVStream* st = nullptr;
    AVPixelFormat pix;
    std::mutex m;
    std::vector<AvPtr<SwsContext>> idle;  // converters not in use; each serves one thread at a time
    AvPtr<AVPacket> pkt{av_packet_alloc()};
    int n = 0;
    bool headerWritten = false, finished = false;
    AvPtr<AVFormatContext> audioIn;
    int audioIdx = -1;
    AVStream* audioOut = nullptr;
    AvPtr<AVPacket> audioPkt;
    bool audioDone = false;
    QString audioNote;
    int64_t lastPts = -1;

    ~Impl() {
        if (!fmt) return;
        if (headerWritten && !finished) av_write_trailer(fmt);  // crashes on a file that never opened
        if (!(fmt->oformat->flags & AVFMT_NOFILE)) avio_closep(&fmt->pb);
        avformat_free_context(fmt);
    }
    AvPtr<AVCodecContext> makeEncoder() const {
        const AVCodec* e = avcodec_find_encoder_by_name(k->encoder);
        AvPtr<AVCodecContext> enc(avcodec_alloc_context3(e));
        enc->width = c.width;
        enc->height = c.height;
        enc->pix_fmt = pix;
        enc->framerate = {c.fpsNum, c.fpsDen};
        // A fine clock represents variable frame timing exactly enough; constant rate stays exact.
        enc->time_base = c.times.isEmpty() || k->seq ? AVRational{c.fpsDen, c.fpsNum} : AVRational{1, 90000};
        enc->thread_count = k->seq ? 1 : 0;
        const auto* d = av_pix_fmt_desc_get(pix);
        if (!(d->flags & AV_PIX_FMT_FLAG_RGB)) {
            enc->colorspace = c.height >= 720 ? AVCOL_SPC_BT709 : AVCOL_SPC_SMPTE170M;
            enc->color_primaries = c.height >= 720 ? AVCOL_PRI_BT709 : AVCOL_PRI_SMPTE170M;
            enc->color_trc = AVCOL_TRC_BT709;
            enc->color_range = pix == AV_PIX_FMT_YUVJ444P ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
        }
        setOpts(enc.get(), *k, c.quality, c.bitDepth);
        if (fmt && fmt->oformat->flags & AVFMT_GLOBALHEADER) enc->flags |= AV_CODEC_FLAG_GLOBAL_HEADER;
        avCheck(avcodec_open2(enc.get(), e, nullptr), "Could not start the encoder");
        return enc;
    }
    void open() {
        k = codec(c.formatId);
        if (!k || !findFormat(c.formatId)) throw MediaError("This output format is not available on this computer");
        pix = k->fmts[0].second;
        for (auto& f : k->fmts)
            if (f.first == c.bitDepth) pix = f.second;
        const auto* d = av_pix_fmt_desc_get(pix);
        if ((d->log2_chroma_w && c.width % 2) || (d->log2_chroma_h && c.height % 2))
            throw MediaError(std::string(k->label) + " needs even frame dimensions");
        QDir().mkpath(QFileInfo(c.path).absolutePath());
        if (!k->seq) {
            avCheck(avformat_alloc_output_context2(&fmt, nullptr, nullptr, c.path.toUtf8().constData()), "Unknown container");
            enc = makeEncoder();
            st = avformat_new_stream(fmt, nullptr);
            avCheck(avcodec_parameters_from_context(st->codecpar, enc.get()), "Stream setup failed");
            st->time_base = enc->time_base;
            st->avg_frame_rate = enc->framerate;
            if (QByteArray(k->id) == "vp9") av_dict_set(&st->metadata, "alpha_mode", "1", 0);
            openAudio();
            avCheck(avio_open(&fmt->pb, c.path.toUtf8().constData(), AVIO_FLAG_WRITE), "Could not create the output file");
            avCheck(avformat_write_header(fmt, nullptr), "Could not write the file header");
            headerWritten = true;
        } else {
            makeEncoder();  // still-image encoders are flushed after every frame; this one only shows that it works
        }
    }
    void openAudio() {
        if (c.audio.path.isEmpty()) return;
        AVFormatContext* in = nullptr;
        if (avformat_open_input(&in, c.audio.path.toUtf8().constData(), nullptr, nullptr) < 0) return;
        audioIn.reset(in);
        avformat_find_stream_info(in, nullptr);
        audioIdx = av_find_best_stream(in, AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0);
        if (audioIdx < 0) return audioIn.reset();
        auto* par = in->streams[audioIdx]->codecpar;
        if (avformat_query_codec(fmt->oformat, par->codec_id, FF_COMPLIANCE_NORMAL) != 1) {
            audioNote = QString("Audio (%1) cannot be stored in a .%2 file and was left out.").arg(avcodec_get_name(par->codec_id), k->ext);
            return audioIn.reset();
        }
        audioOut = avformat_new_stream(fmt, nullptr);
        avcodec_parameters_copy(audioOut->codecpar, par);
        audioOut->codecpar->codec_tag = 0;
        audioOut->time_base = in->streams[audioIdx]->time_base;
    }
    // Copies audio packets that start before `until` seconds of output, keeping the file interleaved.
    void copyAudio(double until) {
        if (!audioOut || audioDone) return;
        AVStream* in = audioIn->streams[audioIdx];
        const double tb = av_q2d(in->time_base);
        const int64_t base = int64_t(pictureStart(audioIn.get()) / tb);  // the sound may start later than the picture
        const int64_t a = base + int64_t(c.audio.start / tb), b = base + int64_t(c.audio.end / tb);
        if (!audioPkt) {
            audioPkt.reset(av_packet_alloc());
            av_seek_frame(audioIn.get(), audioIdx, a, AVSEEK_FLAG_BACKWARD);
        }
        for (;;) {
            if (!audioPkt->data && av_read_frame(audioIn.get(), audioPkt.get()) < 0) { audioDone = true; return; }
            const int64_t t = audioPkt->pts;
            if (audioPkt->stream_index == audioIdx && t != AV_NOPTS_VALUE) {
                if (t >= b) { audioDone = true; return; }
                if ((t - a) * tb > until) return;  // keep it for a later call
                if (t >= a) {
                    audioPkt->pts = t - a;
                    audioPkt->dts = audioPkt->dts == AV_NOPTS_VALUE ? audioPkt->pts : audioPkt->dts - a;
                    av_packet_rescale_ts(audioPkt.get(), in->time_base, audioOut->time_base);
                    audioPkt->stream_index = audioOut->index;
                    audioPkt->pos = -1;
                    avCheck(av_interleaved_write_frame(fmt, audioPkt.get()), "Could not write audio");
                }
            }
            av_packet_unref(audioPkt.get());
        }
    }
    std::shared_ptr<AVFrame> convert(const cv::Mat& m) {
        std::shared_ptr<AVFrame> frame(av_frame_alloc(), AvDel());
        frame->format = pix;
        frame->width = c.width;
        frame->height = c.height;
        avCheck(av_frame_get_buffer(frame.get(), 0), "Out of memory");
        if (av_pix_fmt_desc_get(pix)->flags & AV_PIX_FMT_FLAG_FLOAT) {
            if (m.type() != CV_32FC4) throw MediaError("Float output needs float input");
            static const int plane[4] = {2, 0, 1, 3};  // RGBA into G,B,R,A planes
            std::vector<cv::Mat> ch;
            cv::split(m, ch);
            for (int i = 0; i < 4; ++i) {
                cv::Mat dst(m.rows, m.cols, CV_32F, frame->data[plane[i]], frame->linesize[plane[i]]);
                ch[i].copyTo(dst);
            }
            return frame;
        }
        const AVPixelFormat sf = m.type() == CV_8UC4 ? AV_PIX_FMT_RGBA : AV_PIX_FMT_RGBA64LE;
        if (m.type() != CV_8UC4 && m.type() != CV_16UC4) throw MediaError("Unsupported frame type");
        AvPtr<SwsContext> sws;
        {
            std::lock_guard g(this->m);
            if (!idle.empty()) sws = std::move(idle.back()), idle.pop_back();
        }
        if (!sws) {
            sws.reset(sws_getContext(m.cols, m.rows, sf, c.width, c.height, pix, SWS_BICUBIC | SWS_ACCURATE_RND | SWS_FULL_CHR_H_INT, nullptr, nullptr, nullptr));
            if (!sws) throw MediaError("Unsupported pixel conversion");
            const bool full = pix == AV_PIX_FMT_YUVJ444P || av_pix_fmt_desc_get(pix)->flags & AV_PIX_FMT_FLAG_RGB;
            setSwsColors(sws.get(), AVCOL_SPC_UNSPECIFIED, c.height, true, full);
        }
        const uint8_t* sp[4] = {m.data};
        int ss[4] = {int(m.step)};
        sws_scale(sws.get(), sp, ss, 0, m.rows, frame->data, frame->linesize);
        std::lock_guard g(this->m);
        idle.push_back(std::move(sws));
        return frame;
    }
    QByteArray encodeImage(AVFrame* frame) const {
        const auto enc = makeEncoder();
        const AvPtr<AVPacket> pkt(av_packet_alloc());
        frame->quality = enc->global_quality;
        avCheck(avcodec_send_frame(enc.get(), frame), "Encoding failed");
        avcodec_send_frame(enc.get(), nullptr);
        QByteArray file;
        for (;;) {
            const int r = avcodec_receive_packet(enc.get(), pkt.get());
            if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) return file;
            avCheck(r, "Encoding failed");
            file.append(reinterpret_cast<char*>(pkt->data), pkt->size);
            av_packet_unref(pkt.get());
        }
    }
    void drain() {
        for (;;) {
            const int r = avcodec_receive_packet(enc.get(), pkt.get());
            if (r == AVERROR(EAGAIN) || r == AVERROR_EOF) return;
            avCheck(r, "Encoding failed");
            av_packet_rescale_ts(pkt.get(), enc->time_base, st->time_base);
            pkt->stream_index = st->index;
            avCheck(av_interleaved_write_frame(fmt, pkt.get()), "Could not write to the file");
        }
    }
};

QString VideoWriter::sequencePath(const QString& path, const QString& extension, int number) {
    const QFileInfo fi(path);
    QString base = fi.completeBaseName();
    int a = base.indexOf('#'), pad = 0;
    if (a < 0) { base += ".####"; a = base.indexOf('#'); }
    while (a + pad < base.size() && base[a + pad] == '#') ++pad;
    base.replace(a, pad, QString("%1").arg(number, pad, 10, QChar('0')));
    return fi.dir().filePath(base + "." + extension);
}

VideoWriter::VideoWriter(const WriterConfig& c) : d(std::make_unique<Impl>()) {
    d->c = c;
    d->open();
}
VideoWriter::~VideoWriter() = default;
QString VideoWriter::audioNote() const { return d->audioNote; }

VideoWriter::Prepared VideoWriter::prepare(const cv::Mat& m) const {
    Prepared p{d->convert(m), {}};
    if (d->k->seq) p = {nullptr, d->encodeImage(p.frame.get())};
    return p;
}
void VideoWriter::write(const Prepared& p) {
    if (d->k->seq) {
        QFile f(sequencePath(d->c.path, d->k->ext, d->c.startNumber + d->n));
        if (!f.open(QIODevice::WriteOnly)) throw MediaError("Could not create " + f.fileName().toStdString());
        if (f.write(p.file) != p.file.size()) throw MediaError("Could not write the image (disk full?)");
        ++d->n;
        return;
    }
    int64_t pts = d->n;
    if (!d->c.times.isEmpty()) pts = std::llround(d->c.times.value(d->n) / av_q2d(d->enc->time_base));
    d->lastPts = p.frame->pts = std::max(pts, d->lastPts + 1);
    avCheck(avcodec_send_frame(d->enc.get(), p.frame.get()), "Encoding failed");
    d->drain();
    d->copyAudio(d->lastPts * av_q2d(d->enc->time_base));
    ++d->n;
}
void VideoWriter::finish() {
    if (d->finished) return;
    if (!d->k->seq) {
        avcodec_send_frame(d->enc.get(), nullptr);
        d->drain();
        d->copyAudio(1e12);
        d->finished = true;
        avCheck(av_write_trailer(d->fmt), "Could not finish the file");
    }
    d->finished = true;
}
}  // namespace roto
