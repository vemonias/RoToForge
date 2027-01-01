#include "media/VideoReader.h"
#include <QDir>
#include <QCryptographicHash>
#include <QDateTime>
#include <QFileInfo>
#include <QRegularExpression>
#include <algorithm>
#include <opencv2/imgproc.hpp>
#include "media/Av.h"

namespace roto {

void setSwsColors(SwsContext* s, int cspace, int height, bool srcFull, bool dstFull) {
    if (cspace == AVCOL_SPC_UNSPECIFIED || cspace == AVCOL_SPC_RGB) cspace = height >= 720 ? AVCOL_SPC_BT709 : AVCOL_SPC_SMPTE170M;
    const int* c = sws_getCoefficients(cspace);
    sws_setColorspaceDetails(s, c, srcFull, c, dstFull, 0, 1 << 16, 1 << 16);
}

namespace {
struct Stream {  // one opened file and its decoder
    AvPtr<AVFormatContext> fmt;
    AvPtr<AVCodecContext> dec;
    AvPtr<AVBufferRef> hw;
    AVPixelFormat hwFmt = AV_PIX_FMT_NONE;
    const char* hwName = nullptr;
    int index = -1;
    AVStream* st() const { return fmt->streams[index]; }

    static AVPixelFormat pick(AVCodecContext* c, const AVPixelFormat* f) {
        const auto want = static_cast<Stream*>(c->opaque)->hwFmt;
        for (auto p = f; *p != AV_PIX_FMT_NONE; ++p)
            if (*p == want) return *p;
        for (auto p = f; *p != AV_PIX_FMT_NONE; ++p)
            if (!(av_pix_fmt_desc_get(*p)->flags & AV_PIX_FMT_FLAG_HWACCEL)) return *p;
        return AV_PIX_FMT_NONE;
    }

    void open(const QString& path, bool useHw) {
        AVFormatContext* f = nullptr;
        avCheck(avformat_open_input(&f, path.toUtf8().constData(), nullptr, nullptr), "Could not open file");
        fmt.reset(f);
        avCheck(avformat_find_stream_info(f, nullptr), "Could not read streams");
        const AVCodec* codec = nullptr;
        index = avCheck(av_find_best_stream(f, AVMEDIA_TYPE_VIDEO, -1, -1, &codec, 0), "No video stream");
        // The native VP8/VP9 decoders drop the alpha layer; libvpx keeps it.
        if (av_dict_get(st()->metadata, "alpha_mode", nullptr, 0))
            if (auto* c = avcodec_find_decoder_by_name(codec->id == AV_CODEC_ID_VP9 ? "libvpx-vp9" : "libvpx")) codec = c, useHw = false;
        if (useHw && tryHw(codec)) return;
        openDecoder(codec);
    }
    void openDecoder(const AVCodec* codec) {
        dec.reset(avcodec_alloc_context3(codec));
        avCheck(avcodec_parameters_to_context(dec.get(), st()->codecpar), "Bad stream parameters");
        dec->pkt_timebase = st()->time_base;
        dec->thread_count = 0;
        dec->opaque = this;
        if (hw) {
            dec->hw_device_ctx = av_buffer_ref(hw.get());
            dec->get_format = pick;
        }
        avCheck(avcodec_open2(dec.get(), codec, nullptr), "Could not open decoder");
    }
    bool tryHw(const AVCodec* codec) {
        static const AVHWDeviceType order[] = {AV_HWDEVICE_TYPE_CUDA, AV_HWDEVICE_TYPE_D3D11VA, AV_HWDEVICE_TYPE_VIDEOTOOLBOX,
                                               AV_HWDEVICE_TYPE_VAAPI, AV_HWDEVICE_TYPE_QSV};
        for (auto type : order)
            for (int i = 0;; ++i) {
                const AVCodecHWConfig* c = avcodec_get_hw_config(codec, i);
                if (!c) break;
                if (c->device_type != type || !(c->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX)) continue;
                AVBufferRef* dev = nullptr;
                const int lvl = av_log_get_level();
                av_log_set_level(AV_LOG_QUIET);  // probing absent hardware is expected to fail
                const int r = av_hwdevice_ctx_create(&dev, type, nullptr, nullptr, 0);
                av_log_set_level(lvl);
                if (r < 0) break;
                hw.reset(dev);
                hwFmt = c->pix_fmt;
                hwName = av_hwdevice_get_type_name(type);
                try {
                    openDecoder(codec);
                    return true;
                } catch (const MediaError&) {
                    hw.reset();
                    hwFmt = AV_PIX_FMT_NONE;
                    hwName = nullptr;
                }
            }
        return false;
    }
};
}  // namespace

struct VideoReader::Impl {
    MediaInfo info;
    bool hwDecode;
    QStringList files;  // image sequence
    std::unique_ptr<Stream> s;
    std::vector<int64_t> pts;  // sorted presentation times, index = frame number
    bool usesDts = false;
    int next = -1;  // frame the decoder returns next, -1 after a seek
    bool eof = false;
    AvPtr<AVFrame> frame{av_frame_alloc()}, sw{av_frame_alloc()};
    AvPtr<AVPacket> pkt{av_packet_alloc()};
    AvPtr<SwsContext> sws;

    void open() {
        av_log_set_level(AV_LOG_ERROR);
        files = findSequence(info.path);
        s = std::make_unique<Stream>();
        s->open(files.isEmpty() ? info.path : files.first(), hwDecode && files.isEmpty());
        AVStream* st = s->st();
        const auto* par = st->codecpar;
        info.width = par->width;
        info.height = par->height;
        info.codec = avcodec_get_name(par->codec_id);
        info.isSequence = !files.isEmpty();
        if (auto* d = av_pix_fmt_desc_get(AVPixelFormat(par->format))) {
            info.bitDepth = d->comp[0].depth;
            info.hasAlpha = d->flags & AV_PIX_FMT_FLAG_ALPHA;
            info.isFloat = d->flags & AV_PIX_FMT_FLAG_FLOAT;
        }
        if (av_dict_get(st->metadata, "alpha_mode", nullptr, 0)) info.hasAlpha = true;
        if (info.isSequence) {
            info.frameCount = files.size();
            return;
        }
        info.hasAudio = av_find_best_stream(s->fmt.get(), AVMEDIA_TYPE_AUDIO, -1, -1, nullptr, 0) >= 0;
        AVRational r = st->avg_frame_rate.num ? st->avg_frame_rate : st->r_frame_rate;
        if (r.num <= 0 || r.den <= 0) r = {25, 1};
        info.fpsNum = r.num;
        info.fpsDen = r.den;
        setRotation(storedRotation(st));
        buildIndex();
        info.frameCount = int(pts.size());
        if (pts.empty()) throw MediaError("The file contains no video frames");
    }

    // Phones store portrait video sideways, with a matrix that says how to turn it.
    static int storedRotation(const AVStream* st) {
        const int32_t* m = nullptr;
#if LIBAVCODEC_VERSION_INT >= AV_VERSION_INT(60, 31, 100)
        const auto* par = st->codecpar;
        if (auto* d = av_packet_side_data_get(par->coded_side_data, par->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX)) m = reinterpret_cast<const int32_t*>(d->data);
#else
        m = reinterpret_cast<const int32_t*>(av_stream_get_side_data(st, AV_PKT_DATA_DISPLAYMATRIX, nullptr));
#endif
        // shortcut: mirrored pictures are shown as stored, until someone has such a clip
        if (!m || double(m[0]) * m[4] - double(m[1]) * m[3] <= 0) return 0;
        return int(std::lround(-av_display_rotation_get(m) / 90)) & 3;
    }
    void setRotation(int r) {
        if ((r ^ info.rotation) & 1) std::swap(info.width, info.height);
        info.rotation = r;
    }
    cv::Mat picture(PixelKind kind, int div) {
        cv::Mat m = convert(kind, div);
        static const int turns[] = {cv::ROTATE_90_CLOCKWISE, cv::ROTATE_180, cv::ROTATE_90_COUNTERCLOCKWISE};
        if (info.rotation) cv::rotate(m, m, turns[info.rotation - 1]);
        return m;
    }

    // Reads packet headers only (no decoding), so frame numbers are exact even with variable
    // frame rate, edit lists or containers that misreport their length.
    void buildIndex() {
        std::vector<int64_t> dts;
        bool noPts = false;
        while (av_read_frame(s->fmt.get(), pkt.get()) >= 0) {
            if (pkt->stream_index == s->index && !(pkt->flags & AV_PKT_FLAG_DISCARD)) {
                if (pkt->pts == AV_NOPTS_VALUE) noPts = true; else pts.push_back(pkt->pts);
                dts.push_back(pkt->dts);
            }
            av_packet_unref(pkt.get());
        }
        if (noPts) pts = dts, usesDts = true;
        std::sort(pts.begin(), pts.end());
        pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
        seek(0);
    }
    void seek(int f) {
        av_seek_frame(s->fmt.get(), s->index, pts[f], AVSEEK_FLAG_BACKWARD);
        avcodec_flush_buffers(s->dec.get());
        next = -1;
        eof = false;
    }
    void useCpu() {
        av_frame_unref(frame.get());
        s = std::make_unique<Stream>();
        s->open(info.path, false);
        next = -1;
        eof = false;
    }
    int64_t stamp() const {
        if (usesDts && frame->pkt_dts != AV_NOPTS_VALUE) return frame->pkt_dts;
        return frame->best_effort_timestamp;
    }
    bool decodeNext() {
        for (;;) {
            const int r = avcodec_receive_frame(s->dec.get(), frame.get());
            if (r == 0) {
                const int64_t t = stamp();
                auto it = std::lower_bound(pts.begin(), pts.end(), t);
                next = t == AV_NOPTS_VALUE ? next + 1 : int(it - pts.begin());
                return true;
            }
            if (r == AVERROR_EOF || eof) return false;
            if (r != AVERROR(EAGAIN)) avCheck(r, "Decoding failed");
            const int e = av_read_frame(s->fmt.get(), pkt.get());
            if (e < 0) {
                eof = true;
                avcodec_send_packet(s->dec.get(), nullptr);
                continue;
            }
            const int sent = pkt->stream_index == s->index ? avcodec_send_packet(s->dec.get(), pkt.get()) : 0;
            av_packet_unref(pkt.get());
            // The CPU decoder skips damaged packets. On the GPU an error more often means the driver cannot handle the clip.
            if (sent < 0 && s->hwName) avCheck(sent, "GPU decoding failed");
        }
    }
    void locate(int f) {
        if (next == f && frame->buf[0]) return;  // still holding it
        const bool ahead = next >= 0 && f > next && f - next <= 48;
        if (!ahead) seek(f);
        for (int attempt = 0; attempt < 2; ++attempt) {
            while (decodeNext())
                if (next >= f) return;  // >= tolerates a frame lost to corruption
            if (attempt == 0) {  // some containers seek late; restart from the top
                av_seek_frame(s->fmt.get(), s->index, pts[0], AVSEEK_FLAG_BACKWARD);
                avcodec_flush_buffers(s->dec.get());
                next = -1;
                eof = false;
            }
        }
        throw MediaError("Frame " + std::to_string(f) + " could not be decoded");
    }
    cv::Mat convert(PixelKind kind, int div) {
        AVFrame* src = frame.get();
        if (s->hwFmt != AV_PIX_FMT_NONE && src->format == s->hwFmt) {
            av_frame_unref(sw.get());
            avCheck(av_hwframe_transfer_data(sw.get(), src, 0), "GPU frame download failed");
            sw->colorspace = src->colorspace;
            sw->color_range = src->color_range;
            src = sw.get();
        }
        const auto sf = AVPixelFormat(src->format);
        const auto* desc = av_pix_fmt_desc_get(sf);
        const bool flt = desc->flags & AV_PIX_FMT_FLAG_FLOAT;
        const cv::Size out = scaledSize({src->width, src->height}, div);
        if (flt) return convertFloat(src, kind, out);
        const bool deep = kind != PixelKind::Rgba8;
        cv::Mat m(out, deep ? CV_16UC4 : CV_8UC4);
        const AVPixelFormat df = deep ? AV_PIX_FMT_RGBA64LE : AV_PIX_FMT_RGBA;
        const int flags = (div > 1 ? SWS_AREA : SWS_BICUBIC | SWS_FULL_CHR_H_INP) | SWS_ACCURATE_RND;
        sws.reset(sws_getCachedContext(sws.release(), src->width, src->height, sf, out.width, out.height, df, flags, nullptr, nullptr, nullptr));
        if (!sws) throw MediaError("Unsupported pixel format");
        const bool yuvj = sf == AV_PIX_FMT_YUVJ420P || sf == AV_PIX_FMT_YUVJ422P || sf == AV_PIX_FMT_YUVJ444P;
        const bool full = src->color_range == AVCOL_RANGE_JPEG || yuvj || (desc->flags & AV_PIX_FMT_FLAG_RGB);
        setSwsColors(sws.get(), src->colorspace, src->height, full, true);
        uint8_t* dp[4] = {m.data};
        int ds[4] = {int(m.step)};
        sws_scale(sws.get(), src->data, src->linesize, 0, src->height, dp, ds);
        if (kind == PixelKind::RgbaF32) {
            cv::Mat f;
            m.convertTo(f, CV_32F, 1 / 65535.0);
            return f;
        }
        return m;
    }
    // EXR: planar float, scene-linear. Integer outputs get an sRGB curve for display.
    cv::Mat convertFloat(AVFrame* src, PixelKind kind, cv::Size out) {
        const auto* desc = av_pix_fmt_desc_get(AVPixelFormat(src->format));
        const int n = desc->nb_components;
        if (!(desc->flags & AV_PIX_FMT_FLAG_PLANAR) && n > 1) throw MediaError("Unsupported float pixel layout");
        std::vector<cv::Mat> ch;
        for (int c = 0; c < 4; ++c) {
            if (n == 1 && c < 3) ch.emplace_back(src->height, src->width, CV_32F, src->data[0], src->linesize[0]);
            else if (c < n) ch.emplace_back(src->height, src->width, CV_32F, src->data[desc->comp[c].plane], src->linesize[desc->comp[c].plane]);
            else ch.push_back(cv::Mat(src->height, src->width, CV_32F, cv::Scalar(1)));
        }
        cv::Mat f;
        cv::merge(ch, f);
        if (out != f.size()) cv::resize(f, f, out, 0, 0, cv::INTER_AREA);
        if (kind == PixelKind::RgbaF32) return f;
        const bool deep = kind == PixelKind::Rgba16;
        const float maxv = deep ? 65535.f : 255.f;
        cv::Mat r(out, deep ? CV_16UC4 : CV_8UC4);
        cv::parallel_for_({0, out.height}, [&](const cv::Range& rg) {
            for (int y = rg.start; y < rg.end; ++y) {
                const float* p = f.ptr<float>(y);
                for (int x = 0; x < out.width * 4; ++x) {
                    float v = std::clamp(p[x], 0.f, 1.f);  // also maps NaN to 0 or 1
                    if (x % 4 != 3) v = v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1 / 2.4f) - 0.055f;
                    if (deep) r.ptr<ushort>(y)[x] = ushort(v * maxv + 0.5f); else r.ptr<uchar>(y)[x] = uchar(v * maxv + 0.5f);
                }
            }
        });
        return r;
    }
};

VideoReader::VideoReader(const QString& path, bool hw) : d(std::make_unique<Impl>()) {
    d->info.path = path;
    d->hwDecode = hw;
    d->info.version = fileVersion(path);
    d->open();
}
VideoReader::VideoReader(const MediaInfo& i, bool hw) : VideoReader(i.path, hw) {
    // The user can override a sequence's frame rate, which the files do not store.
    if (i.isSequence) d->info.fpsNum = i.fpsNum, d->info.fpsDen = i.fpsDen;
    else d->setRotation(i.rotation);
}
VideoReader::~VideoReader() = default;
const MediaInfo& VideoReader::info() const { return d->info; }

double VideoReader::timeOf(int f) const {
    if (d->pts.empty()) return f / d->info.fps();
    f = std::clamp(f, 0, int(d->pts.size()) - 1);
    return double(d->pts[f] - d->pts[0]) * av_q2d(d->s->st()->time_base);
}
QString VideoReader::decoderName() const {
    QString n = d->info.codec;
    if (d->s && d->s->hwName) n += QString(" (%1)").arg(d->s->hwName);
    return n;
}
cv::Size VideoReader::scaledSize(QSize f, int div) {
    return {std::max(1, (f.width() + div - 1) / div), std::max(1, (f.height() + div - 1) / div)};
}
cv::Mat VideoReader::read(int f, PixelKind kind, int div) {
    if (f < 0 || f >= d->info.frameCount) throw MediaError("Frame number out of range");
    if (d->info.isSequence) {
        d->s = std::make_unique<Stream>();
        d->s->open(d->files[f], false);
        d->eof = false;
        av_frame_unref(d->frame.get());
        if (!d->decodeNext()) throw MediaError("Could not decode " + d->files[f].toStdString());
        if (d->frame->width != d->info.width || d->frame->height != d->info.height)
            throw MediaError("Frame size differs from the rest of the sequence: " + d->files[f].toStdString());
    } else if (d->s->hwName) {
        try {
            d->locate(f);
            if (d->next == f) return d->picture(kind, div);
        } catch (const MediaError&) {
        }
        d->useCpu();  // for the rest of this clip
        d->locate(f);
    } else {
        d->locate(f);
    }
    return d->picture(kind, div);
}

QString VideoReader::fileVersion(const QString& path) {
    const QStringList images = findSequence(path);
    QCryptographicHash h(QCryptographicHash::Sha1);
    for (auto& p : images.isEmpty() ? QStringList{path} : images) {
        const QFileInfo i(p);
        h.addData(QString("%1 %2\n").arg(i.size()).arg(i.lastModified().toMSecsSinceEpoch()).toLatin1());
    }
    return h.result().toHex();
}
QString VideoReader::missingImages(const QStringList& files) {
    static const QRegularExpression re("(\\d+)$");
    QStringList gaps;
    qlonglong last = -1;
    for (auto& f : files) {
        const auto m = re.match(QFileInfo(f).completeBaseName());
        if (!m.hasMatch()) return {};
        const qlonglong n = m.captured(1).toLongLong();
        if (last >= 0 && n > last + 1) gaps << (n == last + 2 ? QString::number(n - 1) : QString("%1-%2").arg(last + 1).arg(n - 1));
        last = n;
    }
    const int more = int(gaps.size()) - 5;
    return gaps.mid(0, 5).join(", ") + (more > 0 ? QString(" and %1 more gaps").arg(more) : QString());
}
QStringList VideoReader::findSequence(const QString& path) {
    static const QStringList exts = {"png", "exr", "jpg", "jpeg", "tif", "tiff", "dpx", "bmp"};
    const QFileInfo fi(path);
    if (!exts.contains(fi.suffix().toLower())) return {};
    static const QRegularExpression re("^(.*?)(\\d+)$");
    const auto m = re.match(fi.completeBaseName());
    if (!m.hasMatch()) return {path};
    const QString stem = m.captured(1);
    const QRegularExpression match("^" + QRegularExpression::escape(stem) + "(\\d+)\\." + QRegularExpression::escape(fi.suffix()) + "$");
    std::vector<std::pair<qlonglong, QString>> found;
    for (const QString& n : fi.dir().entryList(QDir::Files))
        if (auto k = match.match(n); k.hasMatch()) found.push_back({k.captured(1).toLongLong(), fi.dir().filePath(n)});
    std::sort(found.begin(), found.end());
    QStringList r;
    for (auto& p : found) r << p.second;
    return r;
}
}  // namespace roto
