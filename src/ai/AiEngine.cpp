#include "ai/AiEngine.h"
#include <future>
#include <opencv2/imgproc.hpp>
#include "mask/Check.h"

namespace roto {

struct AiEngine::Run {
    quint64 id;
    TrackRequest r;
    struct Obj { int layer; bool active = true; int same = 0; };
    std::vector<int> dirs;
    size_t pass = 0;
    int cursor = 0;
    bool started = false;
    std::vector<Obj> objs;
    int done = 0, total = 0;
    QElapsedTimer clock;
    std::future<AiFrame> next;
    int nextIndex = -1;
    ~Run() { if (next.valid()) next.wait(); }

    int end(int dir) const { return dir > 0 ? r.last : r.first; }
};

AiEngine::AiEngine(FrameCache& c) : m_frames(c) {
    qRegisterMetaType<roto::MaskPtr>();
    m_thread = std::thread([this] { loop(); });
}
AiEngine::~AiEngine() {
    {
        std::lock_guard g(m);
        m_quit = true;
    }
    cv.notify_all();
    m_thread.join();
}
void AiEngine::setOptions(const AiOptions& o) {
    {
        std::lock_guard g(m);
        m_opts = o;
        m_reload = true;
    }
    cv.notify_all();
}
void AiEngine::segment(const QString& clip, const MediaInfo& media, const Layer& l, int frame) {
    {
        std::lock_guard g(m);
        // Only the latest prompts matter: replace a waiting request for the same object and frame.
        std::erase_if(m_segments, [&](auto& j) { return j.layer.id == l.id && j.frame == frame; });
        m_segments.push_back({clip, media, l, frame});
    }
    cv.notify_all();
}
quint64 AiEngine::track(const TrackRequest& r) {
    quint64 id;
    {
        std::lock_guard g(m);
        id = m_nextId++;
        m_tracks.push_back({id, r});
        m_tracking = true;
    }
    cv.notify_all();
    return id;
}
void AiEngine::cancelTrack(quint64 id) {
    {
        std::lock_guard g(m);
        m_cancelled.insert(id);
    }
    cv.notify_all();
}
QString AiEngine::backendName() const { std::lock_guard g(m); return m_name; }
QString AiEngine::device() const { std::lock_guard g(m); return m_device; }
QString AiEngine::problem() const { std::lock_guard g(m); return m_problem; }

CachedReader& AiEngine::reader(const MediaInfo& mi) {
    if (!m_reader || m_reader->info().cacheKey() != mi.cacheKey()) m_reader = std::make_unique<CachedReader>(mi, m_frames, m_hw);
    return *m_reader;
}
int AiEngine::decodeDiv(const MediaInfo& mi) {
    // The network sees about 1024 px, so decoding 4K frames at full size would be wasted work.
    int div = 1;
    while (std::max(mi.width, mi.height) / (div * 2) >= 1024) div *= 2;
    return div;
}
AiFrame AiEngine::load(const MediaInfo& mi, int frame, int dir) {
    AiFrame f;
    f.index = frame;
    f.source = mi.cacheKey();
    f.fullSize = mi.size();
    f.frameCount = mi.frameCount;
    if (std::exchange(m_picturesOf, f.source) != f.source) m_pictures.clear();
    const bool needed = m_backend->needsPixels(f);
    if (needed || !m_pictures.contains(frame)) f.rgba = reader(mi).get(frame, decodeDiv(mi), dir);
    if (!m_pictures.contains(frame)) m_pictures[frame] = pictureOf(f.rgba);
    f.picture = m_pictures[frame];
    if (needed) m_backend->prepare(f);
    return f;
}
ObjectState& AiEngine::state(const QString& id) {
    auto& s = m_states[id];
    if (!s) s = m_backend->newObject();
    return *s;
}

// Brings an object's reference memories in line with its prompts, redoing only what changed.
void AiEngine::condition(const MediaInfo& mi, const Layer& l) {
    ObjectState& s = state(l.id);
    for (int f : s.conditioned.keys())
        if (!l.prompts.contains(f)) {
            m_backend->forget(s, f);
            s.conditioned.remove(f);
        }
    for (auto it = l.prompts.begin(); it != l.prompts.end(); ++it) {
        const size_t h = qHashMulti(0, it.value().hash(), mi.cacheKey());
        auto c = s.conditioned.find(it.key());
        if (c != s.conditioned.end() && c->promptHash == h) continue;
        const AiFrame f = load(mi, it.key(), 1);
        s.conditioned[it.key()] = {h, makeMask(m_backend->segment(f, s, it.value()), 1, f.picture)};
    }
}

void AiEngine::doSegment(const SegJob& j) {
    emit busyChanged(true);
    try {
        Layer only = j.layer;
        if (!only.prompts.contains(j.frame)) {
            emit busyChanged(false);
            return;
        }
        QElapsedTimer t;
        t.start();
        // Just this frame: other prompted frames are brought up to date when tracking starts.
        ObjectState& s = state(j.layer.id);
        const FramePrompts p = only.prompts[j.frame];
        const size_t h = qHashMulti(0, p.hash(), j.media.cacheKey());
        auto c = s.conditioned.find(j.frame);
        if (c == s.conditioned.end() || c->promptHash != h) {
            const AiFrame f = load(j.media, j.frame, 1);
            s.conditioned[j.frame] = {h, makeMask(m_backend->segment(f, s, p), 1, f.picture)};
            m_ms = t.nsecsElapsed() / 1e6;
        }
        emit maskReady(j.clip, j.layer.id, j.frame, s.conditioned[j.frame].mask, j.layer.promptsHash(), j.layer.trackGeneration, true);
    } catch (const std::exception& e) {
        emit segmentFailed(QString::fromUtf8(e.what()));
    }
    emit busyChanged(false);
}

static bool nearlyEqual(const cv::Mat& a, const cv::Mat& b) {
    if (a.size() != b.size()) return false;
    const cv::Mat x = a >= 128, y = b >= 128;
    const int u = cv::countNonZero(x | y), i = cv::countNonZero(x & y);
    return u == 0 || double(i) / u > 0.995;
}

bool AiEngine::step(Run& r) {
    const TrackRequest& q = r.r;
    if (r.total == 0) {
        r.clock.start();
        if (q.forward) r.dirs.push_back(1), r.total += std::max(0, q.last - q.start);
        if (q.backward) r.dirs.push_back(-1), r.total += std::max(0, q.start - q.first);
        if (r.total == 0) return false;
        for (auto& l : q.layers) condition(q.media, l);
        emit trackProgress(r.id, 0, r.total, 0, 0, q.start);
    }
    while (r.pass < r.dirs.size()) {
        const int dir = r.dirs[r.pass], end = r.end(dir);
        if (!r.started) {
            r.started = true;
            if (r.next.valid()) r.next.get();  // one reader: never decode from two threads at once
            r.cursor = q.start;
            r.objs.clear();
            const AiFrame f = load(q.media, q.start, dir);
            for (int i = 0; i < q.layers.size(); ++i) {
                const Layer& l = q.layers[i];
                const bool prompted = l.prompts.contains(q.start);
                const MaskPtr seed = prompted ? state(l.id).conditioned[q.start].mask : l.masks.value(q.start);
                if (!seed) throw std::runtime_error(("\"" + l.name + "\" has no mask on the starting frame").toStdString());
                // Re-read pixels if only features were cached; the classical backend needs them.
                m_backend->begin(f, state(l.id), seed->field, prompted);
                r.objs.push_back({i});
            }
        }
        const bool any = std::any_of(r.objs.begin(), r.objs.end(), [](auto& o) { return o.active; });
        if (r.cursor == end || !any) {
            r.done += std::abs(end - r.cursor);  // frames skipped because nothing changed there
            ++r.pass;
            r.started = false;
            continue;
        }
        QElapsedTimer t;
        t.start();
        const int f = r.cursor += dir;
        AiFrame frame;
        if (r.next.valid()) {
            frame = r.next.get();
            if (r.nextIndex != f) frame = load(q.media, f, dir);
        } else {
            frame = load(q.media, f, dir);
        }
        if (f != end) {  // decode and preprocess the next frame while this one is inferred
            r.nextIndex = f + dir;
            r.next = std::async(std::launch::async, [this, &q, f, dir] { return load(q.media, f + dir, dir); });
        }
        std::vector<ObjectState*> states;
        std::vector<Run::Obj*> tracked;
        for (auto& o : r.objs) {
            if (!o.active) continue;
            const Layer& l = q.layers[o.layer];
            ObjectState& s = state(l.id);
            if (l.prompts.contains(f)) {
                if (q.correction) { o.active = false; continue; }
                const MaskPtr k = s.conditioned[f].mask;
                m_backend->begin(frame, s, k->field, true);
                emit maskReady(q.clipId, l.id, f, k, l.promptsHash(), l.trackGeneration, false);
                continue;
            }
            if (q.correction && !q.extend && !l.masks.value(f)) { o.active = false; continue; }
            states.push_back(&s);
            tracked.push_back(&o);
        }
        const auto fields = states.empty() ? std::vector<cv::Mat>() : m_backend->trackMany(frame, states, dir);
        for (size_t i = 0; i < fields.size(); ++i) {
            auto& o = *tracked[i];
            const Layer& l = q.layers[o.layer];
            const MaskPtr old = l.masks.value(f);
            if (q.correction && old) {
                o.same = nearlyEqual(fields[i], old->field) ? o.same + 1 : 0;
                if (o.same >= 4) o.active = false;
            }
            emit maskReady(q.clipId, l.id, f, makeMask(fields[i], states[i]->confidence, frame.picture), l.promptsHash(), l.trackGeneration, false);
        }
        m_ms = t.nsecsElapsed() / 1e6;
        m_cacheBytes = m_backend->cacheBytes();
        ++r.done;
        const double fps = r.done / std::max(1e-3, r.clock.elapsed() / 1000.0);
        emit trackProgress(r.id, r.done, r.total, fps, (r.total - r.done) / fps, f);
        return true;
    }
    return false;
}

void AiEngine::loop() {
    std::unique_ptr<Run> run;
    auto finish = [&](const QString& err, bool cancelled) {
        const quint64 id = run->id;
        run.reset();
        {
            std::lock_guard g(m);
            m_cancelled.erase(id);
            m_tracking = !m_tracks.empty();
        }
        emit trackFinished(id, err, cancelled);
    };
    for (;;) {
        std::unique_lock l(m);
        cv.wait(l, [&] { return m_quit || m_reload || !m_segments.empty() || !m_tracks.empty() || run; });
        if (m_quit) { l.unlock(); run.reset(); return; }
        if (m_reload) {
            m_reload = false;
            const AiOptions o = m_opts;
            l.unlock();
            if (run) finish("The model was changed", true);
            m_states.clear();
            m_backend.reset();
            QString err;
            try {
                m_backend = createBackend(o);
            } catch (const std::exception& e) {
                err = QString::fromUtf8(e.what());
                m_backend = createClassic();
            }
            {
                std::lock_guard g(m);
                m_name = m_backend->name();
                m_device = m_backend->device();
                m_problem = m_backend->problem();
            }
            emit modelChanged(m_backend->name(), m_backend->device(), err);
            continue;
        }
        if (!m_segments.empty()) {
            SegJob j = std::move(m_segments.front());
            m_segments.pop_front();
            l.unlock();
            if (run && run->next.valid()) run->next.wait();  // the reader is shared with the prefetch
            doSegment(j);
            continue;
        }
        if (!run) {
            run = std::make_unique<Run>();
            run->id = m_tracks.front().first;
            run->r = std::move(m_tracks.front().second);
            m_tracks.pop_front();
        }
        const bool stop = m_cancelled.count(run->id);
        l.unlock();
        if (stop) { finish({}, true); continue; }
        try {
            if (!step(*run)) finish({}, false);
        } catch (const std::exception& e) {
            finish(QString::fromUtf8(e.what()), false);
        }
    }
}
}  // namespace roto
