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
#include <mutex>
#include <thread>
#include "ai/Backend.h"
#include "core/Lru.h"
#include "mask/Render.h"

namespace roto {
#ifdef ROTO_DIRECTML
void useSoftwareDirectML(Ort::SessionOptions& o);  // SoftwareGpu.cpp
#endif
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
    } else if (provider.startsWith("DirectML")) {
        o.DisableMemPattern();  // DirectML requires both of these
        o.SetExecutionMode(ORT_SEQUENTIAL);
#ifdef ROTO_DIRECTML
        if (provider == "DirectML (software)") {  // for tests; never offered to the user
            useSoftwareDirectML(o);
            return o;
        }
#endif
        // By preference, not by number: on a laptop with two GPUs the first one is usually the slow one.
        o.AppendExecutionProvider("DML", {{"performance_preference", "high_performance"}, {"device_filter", "gpu"}});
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
        m_batch = j["batch"].toBool();  // older exports take one object at a time
        m_maxMem = std::clamp(o.memoryFrames, 1, j["num_maskmem"].toInt(7));
        m_maxPtr = j["max_object_pointers"].toInt(16);
        for (int i = 0; i < 3; ++i) mean[i] = float(j["mean"][i].toDouble()), sd[i] = float(j["std"][i].toDouble());
        // Identifies this export, so replacing the model never reuses old features. Not by folder: an AppImage has a new one on every start.
        const QFileInfo enc(m_dir + "/encoder.onnx");
        m_modelKey = m_name + "|" + QString::number(S) + "|" + QString::number(enc.size()) + enc.lastModified().toString(Qt::ISODate);

        // Two threads that look for a DirectML device at the same time corrupt memory inside ONNX Runtime.
        static std::mutex oneAtATime;
        const std::lock_guard lock(oneAtATime);
        QStringList tryOrder;
        if (o.provider == "Auto") tryOrder = availableProviders();
        else tryOrder = {o.provider, "CPU"};
        QString err;
        for (const QString& p : tryOrder) {
            try {
                load(makeOptions(p, o.cacheDir));
                if (p != "CPU") tryOut();
                m_device = p;
                return;
            } catch (const std::exception& e) {
                err = e.what();
                m_problem += QString("%1 could not be used: %2\n").arg(p, err.trimmed());
                for (Net* n : {&nEnc, &nDec, &nAtt, &nMem, &nPrompt}) *n = Net{};
            }
        }
        throw std::runtime_error("Could not load the model: " + err.toStdString());
    }

    QString name() const override { return m_name; }
    QString device() const override { return m_device; }
    QString problem() const override { return m_problem; }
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

    cv::Mat track(const AiFrame& f, ObjectState& os, int dir) override { return trackMany(f, {&os}, dir)[0]; }

    std::vector<cv::Mat> trackMany(const AiFrame& f, const std::vector<ObjectState*>& objs, int dir) override {
        const auto feat = features(f);
        std::vector<References> refs;
        for (auto* o : objs) refs.push_back(references(static_cast<State&>(*o), f, dir));
        // Objects whose memories lie at the same distances can share one network run.
        std::vector<cv::Mat> out(objs.size());
        std::vector<bool> done(objs.size());
        const size_t most = m_batch ? 8 : 1;
        for (size_t i = 0; i < objs.size(); ++i) {
            if (done[i]) continue;
            std::vector<size_t> group;
            for (size_t k = i; k < objs.size() && group.size() < most; ++k)
                if (!done[k] && refs[k].off == refs[i].off && refs[k].ptrOff == refs[i].ptrOff) group.push_back(k), done[k] = true;
            trackGroup(f, *feat, objs, refs, group, out);
        }
        return out;
    }

private:
    struct References {  // what one object is compared with on a frame
        std::vector<float> spatial, ptrs, ptrOff;
        std::vector<int64_t> off;
    };
    References references(const State& st, const AiFrame& f, int dir) const {
        References r;
        const float norm = float(std::max(1, std::min(f.frameCount, m_maxPtr) - 1));
        // Nearest prompted frames first; four keep the cost bounded however many corrections exist.
        std::vector<std::pair<int, const Memory*>> cond;
        for (auto& [i, m] : st.cond) cond.push_back({i, &m});
        std::sort(cond.begin(), cond.end(), [&](auto& a, auto& b) { return std::abs(a.first - f.index) < std::abs(b.first - f.index); });
        if (cond.size() > 4) cond.resize(4);
        auto addPtr = [&](const Memory& m, int d) {
            r.ptrs.insert(r.ptrs.end(), m.pointer.begin(), m.pointer.end());
            r.ptrOff.push_back(d / norm);
        };
        for (auto& [i, m] : cond) {
            r.spatial.insert(r.spatial.end(), m->spatial.begin(), m->spatial.end());
            r.off.push_back(0);
            if ((f.index - i) * dir >= 0) addPtr(*m, (f.index - i) * dir);
        }
        for (int k = m_maxMem - 1; k >= 1; --k)
            if (auto it = st.recent.find(f.index - dir * k); it != st.recent.end()) {
                r.spatial.insert(r.spatial.end(), it->second.spatial.begin(), it->second.spatial.end());
                r.off.push_back(k);
            }
        for (int k = 1; k < m_maxPtr; ++k)
            if (auto it = st.recent.find(f.index - dir * k); it != st.recent.end()) addPtr(it->second, k);
        if (r.off.empty()) throw std::runtime_error("There is no reference mask to track from");
        if (r.ptrOff.empty()) addPtr(*cond.front().second, 0);
        return r;
    }
    void trackGroup(const AiFrame& f, const Features& feat, const std::vector<ObjectState*>& objs, const std::vector<References>& refs,
                    const std::vector<size_t>& group, std::vector<cv::Mat>& result) {
        const int64_t b = int64_t(group.size());
        const References& first = refs[group[0]];
        const int64_t m = int64_t(first.off.size()), n = int64_t(first.ptrOff.size());
        std::vector<float> spatial, ptrs;
        for (size_t g : group) {
            spatial.insert(spatial.end(), refs[g].spatial.begin(), refs[g].spatial.end());
            ptrs.insert(ptrs.end(), refs[g].ptrs.begin(), refs[g].ptrs.end());
        }
        std::vector<Ort::Value> in;
        in.push_back(tensor(feat.vision.data(), feat.vision.size(), {1, 256, G, G}));
        in.push_back(m_batch ? tensor(spatial.data(), spatial.size(), {b, m, 64, G, G}) : tensor(spatial.data(), spatial.size(), {m, 64, G, G}));
        in.push_back(tensor(first.off.data(), first.off.size(), {m}));
        in.push_back(m_batch ? tensor(ptrs.data(), ptrs.size(), {b, n, 256}) : tensor(ptrs.data(), ptrs.size(), {n, 256}));
        in.push_back(tensor(first.ptrOff.data(), first.ptrOff.size(), {n}));
        const auto vision = nAtt.run(in);

        const size_t B = size_t(b);
        const std::vector<float> noPoint(B * 2, 0.f), noMask(B * size_t(M) * size_t(M), 0.f), no(B, 0.f), yes(B, 1.f);
        const std::vector<int64_t> noLabel(B, -1);
        in.clear();
        in.push_back(tensor(feat.s0.data(), feat.s0.size(), {1, 32, M, M}));
        in.push_back(tensor(feat.s1.data(), feat.s1.size(), {1, 64, S / 8, S / 8}));
        in.push_back(tensor(vision[0].GetTensorData<float>(), feat.vision.size() * B, {b, 256, G, G}));
        in.push_back(tensor(noPoint.data(), noPoint.size(), {b, 1, 2}));
        in.push_back(tensor(noLabel.data(), noLabel.size(), {b, 1}));
        in.push_back(tensor(noMask.data(), noMask.size(), {b, 1, M, M}));
        in.push_back(tensor(no.data(), B, {b}));
        in.push_back(tensor(yes.data(), B, {b}));
        const auto dec = nDec.run(in);

        in.clear();
        in.push_back(tensor(feat.vision.data(), feat.vision.size(), {1, 256, G, G}));
        in.push_back(tensor(dec[0].GetTensorData<float>(), noMask.size(), {b, 1, M, M}));
        in.push_back(tensor(dec[3].GetTensorData<float>(), B, {b, 1}));
        in.push_back(tensor(no.data(), B, {b}));
        const auto mem = nMem.run(in);

        const size_t spatialSize = size_t(64) * size_t(G) * size_t(G), maskSize = size_t(M) * size_t(M);
        for (size_t k = 0; k < B; ++k) {
            auto& st = static_cast<State&>(*objs[group[k]]);
            Memory r;
            std::copy_n(dec[2].GetTensorData<float>() + k * 256, 256, r.pointer.begin());
            const float* d = mem[0].GetTensorData<float>() + k * spatialSize;
            r.spatial.assign(d, d + spatialSize);
            st.recent[f.index] = std::move(r);
            // Only pointers are needed beyond the spatial window, and nothing beyond the pointer window.
            std::erase_if(st.recent, [&](auto& e) { return std::abs(e.first - f.index) >= m_maxPtr; });
            const cv::Mat logits(M, M, CV_32F, const_cast<float*>(dec[0].GetTensorData<float>()) + k * maskSize);
            // How little the outline moves with the threshold, and how sure the network is that the object is there.
            const int wide = cv::countNonZero(logits > -1), tight = cv::countNonZero(logits > 1);
            objs[group[k]]->confidence = wide ? std::min(float(tight) / wide, 1 / (1 + std::exp(-dec[3].GetTensorData<float>()[k]))) : 1;
            result[group[k]] = logitsToField(logits);
        }
    }

    // Runs every network once, with as many memories as tracking one object normally builds up. A GPU may accept
    // the model and still fail to run it, for lack of memory for example; now there is still time to use another device.
    void tryOut() {
        const auto feat = encode(std::vector<float>(size_t(3) * S * S));
        Memory mem;
        float score;
        const cv::Mat logits = referenceFromMask(*feat, cv::Mat(M, M, CV_8U, cv::Scalar(255)), mem, score);
        mem.spatial = encodeMemory(*feat, logits, score, true);
        State st;
        AiFrame f;
        f.index = f.frameCount = m_maxPtr;
        for (int i = 0; i < f.index; ++i) (i ? st.recent : st.cond)[i] = mem;
        std::vector<cv::Mat> out(1);
        trackGroup(f, *feat, {&st}, {references(st, f, 1)}, {0}, out);
    }
    void load(const Ort::SessionOptions& o) {
        nEnc.load(m_dir + "/encoder.onnx", o);
        nDec.load(m_dir + "/decoder.onnx", o);
        nAtt.load(m_dir + "/memory_attention.onnx", o);
        nMem.load(m_dir + "/memory_encoder.onnx", o);
        nPrompt.load(m_dir + "/mask_prompt.onnx", o);
    }
    QString key(const AiFrame& f) const { return m_modelKey + "|" + f.source + "|" + QString::number(f.index); }

    FeaturesPtr encode(const std::vector<float>& input) {
        std::vector<Ort::Value> in;
        in.push_back(tensor(input.data(), input.size(), {1, 3, S, S}));
        const auto out = nEnc.run(in);
        auto v = std::make_shared<Features>();
        std::vector<float>* dst[] = {&v->s0, &v->s1, &v->vision, &v->nomem};
        for (int i = 0; i < 4; ++i) {
            const float* d = out[i].GetTensorData<float>();
            dst[i]->assign(d, d + out[i].GetTensorTypeAndShapeInfo().GetElementCount());
        }
        return v;
    }
    FeaturesPtr features(const AiFrame& f) {
        const QString k = key(f);
        if (auto c = m_cache.get(k)) return *c;
        const size_t q = M, h = S / 8, g = G;
        FeaturesPtr r = m_disk.load(k, {32 * q * q, 64 * h * h, 256 * g * g, 256 * g * g});
        if (!r) {
            AiFrame p = f;
            prepare(p);
            if (!p.input) throw std::runtime_error("The frame could not be read");
            r = encode(*p.input);
            m_disk.store(k, *r);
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

    QString m_name, m_dir, m_device, m_problem, m_modelKey;
    int S, M, G, m_maxMem, m_maxPtr;
    bool m_batch = false;
    float mean[3], sd[3];
    Net nEnc, nDec, nAtt, nMem, nPrompt;
    mutable Lru<QString, FeaturesPtr> m_cache;
    DiskCache m_disk;
};
}  // namespace

QStringList availableProviders() {
    QStringList r;
    const auto have = Ort::GetAvailableProviders();
    for (auto& p : kProviders) {
#ifdef ROTO_DIRECTML
        if (QString(p.label) == "TensorRT") continue;  // the CUDA library names it, but its part is not downloaded
#endif
        if (std::find(have.begin(), have.end(), p.ort) != have.end()) r << p.label;
    }
    return r << "CPU";
}
std::unique_ptr<SegmentationBackend> createSam2(const AiOptions& o) { return std::make_unique<Sam2>(o); }
}  // namespace roto
