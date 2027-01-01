// SAM 2 video segmentation on ONNX Runtime. The memory bank lives here in C++; the five graphs
// from tools/export_sam2.py hold only the network layers.
#include <onnxruntime_cxx_api.h>
#include <QCryptographicHash>
#include <QDir>
#include <QDirIterator>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QSaveFile>
#include <QDateTime>
#include <array>
#include <opencv2/imgproc.hpp>
#include <thread>
#include "ai/Backend.h"
#include "core/Lru.h"
#include "mask/Render.h"

namespace roto {
namespace {

constexpr float kFieldPerLogit = 12.f;  // logit 0 is the boundary (128); +-10 saturates

Ort::Env& env() {
    static Ort::Env e(ORT_LOGGING_LEVEL_ERROR, "rotoforge");
    return e;
}
struct Provider { const char *label, *ort; };
constexpr Provider kProviders[] = {{"TensorRT", "TensorrtExecutionProvider"}, {"CUDA", "CUDAExecutionProvider"},
                                   {"MIGraphX", "MIGraphXExecutionProvider"}, {"DirectML", "DmlExecutionProvider"},
                                   {"CoreML", "CoreMLExecutionProvider"}};

Ort::SessionOptions makeOptions(const QString& provider, const QString& cacheDir) {
    Ort::SessionOptions o;
    o.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
    // Leave a core free so the interface and the decoder stay responsive during inference.
    o.SetIntraOpNumThreads(std::max(1, int(std::thread::hardware_concurrency()) - 1));
    o.AddConfigEntry("session.intra_op.allow_spinning", "0");
    if (provider == "CUDA" || provider == "TensorRT") {
        if (provider == "TensorRT") {
            OrtTensorRTProviderOptions t{};
            t.trt_max_partition_iterations = 1000;
            t.trt_min_subgraph_size = 5;
            t.trt_fp16_enable = 1;
            static QByteArray dir;
            dir = (cacheDir.isEmpty() ? QDir::tempPath() : cacheDir).toUtf8();
            t.trt_engine_cache_enable = 1;  // compiling engines takes minutes; do it once
            t.trt_engine_cache_path = dir.constData();
            o.AppendExecutionProvider_TensorRT(t);
        }
        OrtCUDAProviderOptions c{};
        c.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
        c.do_copy_in_default_stream = 1;
        o.AppendExecutionProvider_CUDA(c);
    } else if (provider == "DirectML") {
        o.DisableMemPattern();  // DirectML requires both of these
        o.SetExecutionMode(ORT_SEQUENTIAL);
        o.AppendExecutionProvider("DML", {{"device_id", "0"}});
    } else if (provider == "MIGraphX") {
        OrtMIGraphXProviderOptions m{};
        o.AppendExecutionProvider_MIGraphX(m);
    } else if (provider == "CoreML") {
        o.AppendExecutionProvider("CoreML", {{"ModelFormat", "MLProgram"}, {"MLComputeUnits", "ALL"}});
    }
    return o;
}

struct Net {
    std::unique_ptr<Ort::Session> s;
    std::vector<std::string> in, out;
    void load(const QString& path, const Ort::SessionOptions& o) {
#ifdef _WIN32
        s = std::make_unique<Ort::Session>(env(), path.toStdWString().c_str(), o);
#else
        s = std::make_unique<Ort::Session>(env(), path.toUtf8().constData(), o);
#endif
        Ort::AllocatorWithDefaultOptions a;
        for (size_t i = 0; i < s->GetInputCount(); ++i) in.emplace_back(s->GetInputNameAllocated(i, a).get());
        for (size_t i = 0; i < s->GetOutputCount(); ++i) out.emplace_back(s->GetOutputNameAllocated(i, a).get());
    }
    std::vector<Ort::Value> run(const std::vector<Ort::Value>& v) const {
        std::vector<const char*> i, o;
        for (auto& n : in) i.push_back(n.c_str());
        for (auto& n : out) o.push_back(n.c_str());
        return s->Run(Ort::RunOptions{nullptr}, i.data(), v.data(), v.size(), o.data(), o.size());
    }
};

// Tensors wrap caller-owned memory, which must outlive the run.
template <class T>
Ort::Value tensor(const T* d, size_t n, std::initializer_list<int64_t> shape) {
    static const auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<int64_t> s(shape);
    return Ort::Value::CreateTensor<T>(mem, const_cast<T*>(d), n, s.data(), s.size());
}

struct Features {  // encoder outputs for one frame
    std::vector<float> s0, s1, vision, nomem;
    size_t bytes() const { return (s0.size() + s1.size() + vision.size() + nomem.size()) * 4; }
};
using FeaturesPtr = std::shared_ptr<const Features>;

struct Memory {
    std::vector<float> spatial;  // 64 x H x W
    std::array<float, 256> pointer{};
};

struct State : ObjectState {
    std::map<int, Memory> cond, recent;
};

// On-disk store of encoder features (half precision), so corrections and reopened projects skip
// the most expensive network. Oldest files go first when over budget.
class DiskCache {
public:
    DiskCache(const QString& dir, size_t budget) : m_budget(budget) {
        if (dir.isEmpty()) return;
        m_dir = dir + "/features";
        QDir().mkpath(m_dir);
        prune();
    }
    QString file(const QString& key) const {
        return m_dir + "/" + QCryptographicHash::hash(key.toUtf8(), QCryptographicHash::Sha1).toHex() + ".feat";
    }
    bool has(const QString& k) const { return !m_dir.isEmpty() && QFile::exists(file(k)); }
    FeaturesPtr load(const QString& k, const std::array<size_t, 4>& sizes) const {
        QFile f(file(k));
        if (m_dir.isEmpty() || !f.open(QIODevice::ReadOnly)) return {};
        if (size_t(f.size()) != (sizes[0] + sizes[1] + sizes[2] + sizes[3]) * 2) return {};
        auto r = std::make_shared<Features>();
        std::vector<float>* v[] = {&r->s0, &r->s1, &r->vision, &r->nomem};
        for (int i = 0; i < 4; ++i) {
            const QByteArray b = f.read(qint64(sizes[i] * 2));
            if (size_t(b.size()) != sizes[i] * 2) return {};
            v[i]->resize(sizes[i]);
            cv::Mat dst(1, int(sizes[i]), CV_32F, v[i]->data());
            cv::Mat(1, int(sizes[i]), CV_16F, const_cast<char*>(b.data())).convertTo(dst, CV_32F);
        }
        return r;
    }
    void store(const QString& k, const Features& f) {
        if (m_dir.isEmpty()) return;
        QSaveFile out(file(k));
        if (!out.open(QIODevice::WriteOnly)) return;
        for (auto* v : {&f.s0, &f.s1, &f.vision, &f.nomem}) {
            cv::Mat h;
            cv::Mat(1, int(v->size()), CV_32F, const_cast<float*>(v->data())).convertTo(h, CV_16F);
            out.write(reinterpret_cast<char*>(h.data), qint64(v->size() * 2));
            m_used += v->size() * 2;
        }
        out.commit();
        if (m_used > m_budget) prune();
    }

private:
    void prune() {
        QFileInfoList l = QDir(m_dir).entryInfoList({"*.feat"}, QDir::Files, QDir::Time);  // newest first
        m_used = 0;
        for (auto& i : l) {
            if (m_used + size_t(i.size()) > m_budget * 9 / 10) QFile::remove(i.filePath());
            else m_used += size_t(i.size());
        }
    }
    QString m_dir;
    size_t m_budget, m_used = 0;
};

class Sam2 : public SegmentationBackend {
public:
    explicit Sam2(const AiOptions& o) : m_cache(o.memoryBudget), m_disk(o.cacheDir, o.diskBudget) {
        QFile f(o.modelDir + "/model.json");
        f.open(QIODevice::ReadOnly);
        const auto j = QJsonDocument::fromJson(f.readAll()).object();
        m_name = j["name"].toString();
        m_dir = o.modelDir;
        S = j["input_size"].toInt(1024);
        M = j["mask_size"].toInt(256);
        G = S / 16;
        m_maxMem = std::clamp(o.memoryFrames, 1, j["num_maskmem"].toInt(7));
        m_maxPtr = j["max_object_pointers"].toInt(16);
        for (int i = 0; i < 3; ++i) mean[i] = float(j["mean"][i].toDouble()), sd[i] = float(j["std"][i].toDouble());
        // Identifies this export, so replacing the model never reuses old features.
        const QFileInfo enc(m_dir + "/encoder.onnx");
        m_modelKey = m_dir + QString::number(enc.size()) + enc.lastModified().toString(Qt::ISODate);

        QStringList tryOrder;
        if (o.provider == "Auto") tryOrder = availableProviders();
        else tryOrder = {o.provider, "CPU"};
        QString err;
        for (const QString& p : tryOrder) {
            try {
                load(makeOptions(p, o.cacheDir));
                m_device = p;
                return;
            } catch (const Ort::Exception& e) {
                err = e.what();
                for (Net* n : {&nEnc, &nDec, &nAtt, &nMem, &nPrompt}) *n = Net{};
            }
        }
        throw std::runtime_error("Could not load the model: " + err.toStdString());
    }

    QString name() const override { return m_name; }
    QString device() const override { return m_device; }
    std::unique_ptr<ObjectState> newObject() const override { return std::make_unique<State>(); }
    size_t cacheBytes() const override { return m_cache.bytes(); }
    bool needsPixels(const AiFrame& f) const override {
        const QString k = key(f);
        return !m_cache.contains(k) && !m_disk.has(k);
    }

    void prepare(AiFrame& f) const override {
        if (f.rgba.empty() || f.input) return;
        cv::Mat r;
        cv::resize(f.rgba, r, {S, S}, 0, 0, f.rgba.cols > S ? cv::INTER_AREA : cv::INTER_LINEAR);
        auto v = std::make_shared<std::vector<float>>(size_t(3) * S * S);
        cv::parallel_for_({0, S}, [&](const cv::Range& rg) {
            for (int y = rg.start; y < rg.end; ++y) {
                const uchar* p = r.ptr<uchar>(y);
                for (int c = 0; c < 3; ++c) {
                    float* o = v->data() + (size_t(c) * S + y) * S;
                    const float a = 1 / (255.f * sd[c]), b = -mean[c] / sd[c];
                    for (int x = 0; x < S; ++x) o[x] = p[x * 4 + c] * a + b;
                }
            }
        });
        f.input = v;
    }

    cv::Mat segment(const AiFrame& f, ObjectState& os, const FramePrompts& p) override {
        auto& st = static_cast<State&>(os);
        const auto feat = features(f);
        cv::Mat field;
        Memory mem;
        float score = 10;
        cv::Mat logits;
        if (p.hasModelHints()) {
            std::vector<float> pts;
            std::vector<int64_t> lab;
            auto add = [&](QPointF q, int l) {
                pts.push_back(float(q.x() / f.fullSize.width() * S));
                pts.push_back(float(q.y() / f.fullSize.height() * S));
                lab.push_back(l);
            };
            if (!p.box.isNull()) { add(p.box.topLeft(), 2); add(p.box.bottomRight(), 3); }
            for (auto& q : promptPoints(p, 8)) add(q.pos, q.positive);
            const cv::Mat prior = p.base ? fieldToLogits(p.base->field) : cv::Mat();
            logits = decode(*feat, feat->nomem, pts, lab, prior, lab.size() <= 1, mem.pointer, score);
            field = logitsToField(logits);
        } else if (p.base) {
            cv::resize(p.base->field, field, {M, M}, 0, 0, cv::INTER_LINEAR);
        } else {
            field = cv::Mat::zeros(M, M, CV_8U);
        }
        if (p.hasPaint()) {
            // Painted pixels are ground truth: keep them at a higher resolution than the network's.
            cv::Mat big;
            const double s = std::min(1.0, 1024.0 / std::max(f.fullSize.width(), f.fullSize.height()));
            cv::resize(field, big, {int(f.fullSize.width() * s), int(f.fullSize.height() * s)}, 0, 0, cv::INTER_CUBIC);
            MaskRenderer::applyPaint(big, p.strokes, f.fullSize);
            field = big;
            logits = referenceFromMask(*feat, field, mem, score);
        }
        mem.spatial = encodeMemory(*feat, logits, score, true);
        st.cond[f.index] = std::move(mem);
        return field;
    }
    void forget(ObjectState& os, int frame) override { static_cast<State&>(os).cond.erase(frame); }

    void begin(const AiFrame& f, ObjectState& os, const cv::Mat& field, bool prompted) override {
        auto& st = static_cast<State&>(os);
        st.recent.clear();
        if (prompted) return;  // already in the reference memories
        const auto feat = features(f);
        Memory mem;
        float score;
        const cv::Mat logits = referenceFromMask(*feat, field, mem, score);
        mem.spatial = encodeMemory(*feat, logits, score, true);
        st.recent[f.index] = std::move(mem);
    }

    cv::Mat track(const AiFrame& f, ObjectState& os, int dir) override {
        auto& st = static_cast<State&>(os);
        const auto feat = features(f);
        std::vector<float> spatial, ptrs, ptrOff;
        std::vector<int64_t> off;
        const float norm = float(std::max(1, std::min(f.frameCount, m_maxPtr) - 1));
        // Nearest prompted frames first; four keep the cost bounded however many corrections exist.
        std::vector<std::pair<int, const Memory*>> cond;
        for (auto& [i, m] : st.cond) cond.push_back({i, &m});
        std::sort(cond.begin(), cond.end(), [&](auto& a, auto& b) { return std::abs(a.first - f.index) < std::abs(b.first - f.index); });
        if (cond.size() > 4) cond.resize(4);
        auto addPtr = [&](const Memory& m, int d) {
            ptrs.insert(ptrs.end(), m.pointer.begin(), m.pointer.end());
            ptrOff.push_back(d / norm);
        };
        for (auto& [i, m] : cond) {
            spatial.insert(spatial.end(), m->spatial.begin(), m->spatial.end());
            off.push_back(0);
            if ((f.index - i) * dir >= 0) addPtr(*m, (f.index - i) * dir);
        }
        for (int k = m_maxMem - 1; k >= 1; --k)
            if (auto it = st.recent.find(f.index - dir * k); it != st.recent.end()) {
                spatial.insert(spatial.end(), it->second.spatial.begin(), it->second.spatial.end());
                off.push_back(k);
            }
        for (int k = 1; k < m_maxPtr; ++k)
            if (auto it = st.recent.find(f.index - dir * k); it != st.recent.end()) addPtr(it->second, k);
        if (off.empty()) throw std::runtime_error("There is no reference mask to track from");
        if (ptrOff.empty()) addPtr(*cond.front().second, 0);

        const int64_t m = int64_t(off.size()), n = int64_t(ptrOff.size());
        std::vector<Ort::Value> in;
        in.push_back(tensor(feat->vision.data(), feat->vision.size(), {1, 256, G, G}));
        in.push_back(tensor(spatial.data(), spatial.size(), {m, 64, G, G}));
        in.push_back(tensor(off.data(), off.size(), {m}));
        in.push_back(tensor(ptrs.data(), ptrs.size(), {n, 256}));
        in.push_back(tensor(ptrOff.data(), ptrOff.size(), {n}));
        const auto out = nAtt.run(in);
        const float* c = out[0].GetTensorData<float>();
        const std::vector<float> vision(c, c + feat->vision.size());

        Memory mem;
        float score;
        const cv::Mat logits = decode(*feat, vision, {0, 0}, {-1}, {}, true, mem.pointer, score);
        mem.spatial = encodeMemory(*feat, logits, score, false);
        st.recent[f.index] = std::move(mem);
        // Only pointers are needed beyond the spatial window, and nothing beyond the pointer window.
        std::erase_if(st.recent, [&](auto& e) { return std::abs(e.first - f.index) >= m_maxPtr; });
        return logitsToField(logits);
    }

private:
    void load(const Ort::SessionOptions& o) {
        nEnc.load(m_dir + "/encoder.onnx", o);
        nDec.load(m_dir + "/decoder.onnx", o);
        nAtt.load(m_dir + "/memory_attention.onnx", o);
        nMem.load(m_dir + "/memory_encoder.onnx", o);
        nPrompt.load(m_dir + "/mask_prompt.onnx", o);
    }
    QString key(const AiFrame& f) const { return m_modelKey + "|" + f.source + "|" + QString::number(f.index); }

    FeaturesPtr features(const AiFrame& f) {
        const QString k = key(f);
        if (auto c = m_cache.get(k)) return *c;
        const size_t q = M, h = S / 8, g = G;
        FeaturesPtr r = m_disk.load(k, {32 * q * q, 64 * h * h, 256 * g * g, 256 * g * g});
        if (!r) {
            AiFrame p = f;
            prepare(p);
            if (!p.input) throw std::runtime_error("The frame could not be read");
            std::vector<Ort::Value> in;
            in.push_back(tensor(p.input->data(), p.input->size(), {1, 3, S, S}));
            const auto out = nEnc.run(in);
            auto v = std::make_shared<Features>();
            std::vector<float>* dst[] = {&v->s0, &v->s1, &v->vision, &v->nomem};
            for (int i = 0; i < 4; ++i) {
                const float* d = out[i].GetTensorData<float>();
                dst[i]->assign(d, d + out[i].GetTensorTypeAndShapeInfo().GetElementCount());
            }
            m_disk.store(k, *v);
            r = v;
        }
        m_cache.put(k, r, r->bytes());
        return r;
    }

    cv::Mat decode(const Features& f, const std::vector<float>& vision, const std::vector<float>& pts,
                   const std::vector<int64_t>& lab, const cv::Mat& prior, bool multi, std::array<float, 256>& ptr, float& score) {
        const cv::Mat mask = prior.empty() ? cv::Mat::zeros(M, M, CV_32F) : prior;
        const float hasMask = !prior.empty(), multimask = multi;
        const int64_t n = int64_t(lab.size());
        std::vector<Ort::Value> in;
        in.push_back(tensor(f.s0.data(), f.s0.size(), {1, 32, M, M}));
        in.push_back(tensor(f.s1.data(), f.s1.size(), {1, 64, S / 8, S / 8}));
        in.push_back(tensor(vision.data(), vision.size(), {1, 256, G, G}));
        in.push_back(tensor(pts.data(), pts.size(), {1, n, 2}));
        in.push_back(tensor(lab.data(), lab.size(), {1, n}));
        in.push_back(tensor(mask.ptr<float>(), size_t(M) * M, {1, 1, M, M}));
        in.push_back(tensor(&hasMask, 1, {1}));
        in.push_back(tensor(&multimask, 1, {1}));
        const auto out = nDec.run(in);
        std::copy_n(out[2].GetTensorData<float>(), 256, ptr.begin());
        score = out[3].GetTensorData<float>()[0];
        return cv::Mat(M, M, CV_32F, const_cast<float*>(out[0].GetTensorData<float>())).clone();
    }

    // Uses a finished mask as if the network had produced it, and derives its object pointer.
    cv::Mat referenceFromMask(const Features& f, const cv::Mat& field, Memory& mem, float& score) {
        cv::Mat big, bin;
        cv::resize(field, big, {S, S}, 0, 0, cv::INTER_LINEAR);
        cv::Mat(big >= 128).convertTo(bin, CV_32F, 1 / 255.0);
        std::vector<Ort::Value> in;
        in.push_back(tensor(bin.ptr<float>(), bin.total(), {1, 1, S, S}));
        const auto out = nPrompt.run(in);
        const cv::Mat prompt(M, M, CV_32F, const_cast<float*>(out[0].GetTensorData<float>()));
        float unused;
        decode(f, f.vision, {0, 0}, {-1}, prompt, true, mem.pointer, unused);
        score = cv::countNonZero(bin) ? 10.f : -10.f;
        cv::Mat small;
        cv::resize(bin, small, {M, M}, 0, 0, cv::INTER_AREA);
        small.convertTo(small, CV_32F, 20, -10);
        return small;
    }

    std::vector<float> encodeMemory(const Features& f, const cv::Mat& logits, float score, bool binarize) {
        const float b = binarize;
        std::vector<Ort::Value> in;
        in.push_back(tensor(f.vision.data(), f.vision.size(), {1, 256, G, G}));
        in.push_back(tensor(logits.ptr<float>(), logits.total(), {1, 1, M, M}));
        in.push_back(tensor(&score, 1, {1, 1}));
        in.push_back(tensor(&b, 1, {1}));
        const auto out = nMem.run(in);
        const float* d = out[0].GetTensorData<float>();
        return {d, d + size_t(64) * G * G};
    }
    static cv::Mat logitsToField(const cv::Mat& l) {
        cv::Mat f;
        l.convertTo(f, CV_8U, kFieldPerLogit, 128);
        confineSoftness(f);
        return f;
    }
    cv::Mat fieldToLogits(const cv::Mat& f) const {
        cv::Mat s, l;
        cv::resize(f, s, {M, M}, 0, 0, f.cols > M ? cv::INTER_AREA : cv::INTER_LINEAR);
        s.convertTo(l, CV_32F, 1 / kFieldPerLogit, -128 / kFieldPerLogit);
        return l;
    }

    QString m_name, m_dir, m_device, m_modelKey;
    int S, M, G, m_maxMem, m_maxPtr;
    float mean[3], sd[3];
    Net nEnc, nDec, nAtt, nMem, nPrompt;
    mutable Lru<QString, FeaturesPtr> m_cache;
    DiskCache m_disk;
};
}  // namespace

QStringList availableProviders() {
    QStringList r;
    const auto have = Ort::GetAvailableProviders();
    for (auto& p : kProviders)
        if (std::find(have.begin(), have.end(), p.ort) != have.end()) r << p.label;
    return r << "CPU";
}
std::unique_ptr<SegmentationBackend> createSam2(const AiOptions& o) { return std::make_unique<Sam2>(o); }
}  // namespace roto
