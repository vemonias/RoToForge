#include "ui/App.h"
#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QStandardPaths>
#include <QThread>
#include <opencv2/imgproc.hpp>
#include "mask/Shape.h"
#include "project/ProjectFile.h"
#include "mask/Check.h"
#include "ui/ModelStore.h"
#include "ui/Theme.h"

namespace roto {

App::App(const QString& dataDir, QObject* parent)
    : QObject(parent), settings(dataDir + "/settings.ini", QSettings::IniFormat),
      frames(size_t(settings.value("frameCacheMB", 2048).toInt()) << 20), ai(frames.cache()), tracker(frames.cache()),
      m_mattes(size_t(settings.value("matteCacheMB", 1024).toInt()) << 20) {
    qRegisterMetaType<cv::Mat>();
    qRegisterMetaType<roto::MattePtr>();
    settings.setValue("dataDir", dataDir);
    if (!settings.contains("cacheDir")) settings.setValue("cacheDir", dataDir + "/cache");
    if (settings.value("provider").toString() == "CUDA")
        if (const QString d = cudaDir(); !d.isEmpty()) useCuda(d);
    recovery = std::make_unique<Recovery>(doc, dataDir + "/recovery");
    recovery->setInterval(settings.value("autosaveSeconds", 60).toInt());
    connect(recovery.get(), &Recovery::saved, this, [this](bool ok, QString e) { if (!ok) emit message("Autosave failed: " + e, true); });
    m_pool.setMaxThreadCount(std::clamp(QThread::idealThreadCount() / 2, 2, 6));
    const bool hw = settings.value("hwDecode", true).toBool();
    frames.setHardwareDecode(hw);
    ai.setHardwareDecode(hw);
    tracker.setHardwareDecode(hw);
    m_audio.setMuted(!settings.value("sound", true).toBool());
    autoUpdate = settings.value("autoUpdate", true).toBool();

    m_tick.setTimerType(Qt::PreciseTimer);
    m_tick.setInterval(4);
    connect(&m_tick, &QTimer::timeout, this, &App::tick);
    connect(&frames, &FrameServer::frameReady, this, [this](int f, int) { if (f == m_frame) show(); });
    connect(&frames, &FrameServer::failed, this, [this](QString e) { pause(); emit message(e, true); });

    connect(&doc, &Document::activeClipChanged, this, [this] {
        pause();
        cancelTracking();
        m_suspects.clear();
        m_checkTimer.start();
        ++m_epoch;
        m_rendering.clear();
        m_shown = -1;
        m_selected.clear();
        selectedPoints.clear();
        if (auto* c = doc.clip()) {
            frames.setSource(c->media);
            m_frame = std::clamp(m_frame, 0, c->media.frameCount - 1);
            if (!c->layers.isEmpty()) m_selected = c->layers.last().id;
        } else {
            frames.clearSource();
            m_frame = 0;
            emit presented(0, {}, {});
        }
        emit selectionChanged();
        emit frameChanged(m_frame);
        refresh();
        const bool update = std::exchange(m_updateAfterScan, false);
        if (auto* c = doc.clip(); c && (update || c->checkedVersion != c->media.version)) startScan(update);
    });
    connect(&doc, &Document::layersChanged, this, [this] {
        if (!m_selected.isEmpty() && !doc.layer(m_selected)) {
            auto* c = doc.clip();
            m_selected = c && !c->layers.isEmpty() ? c->layers.last().id : QString();
            selectedPoints.clear();
            emit selectionChanged();
        }
        if (auto* l = selectedLayer()) {
            const int n = l->spline.points.size();
            selectedPoints.removeIf([n](int i) { return i >= n; });
        }
        m_checkTimer.start();
        refresh();
    });
    m_checkTimer.setSingleShot(true);
    m_checkTimer.setInterval(300);
    connect(&m_checkTimer, &QTimer::timeout, this, &App::startCheck);
    connect(&doc, &Document::frameDataChanged, this, [this] { m_checkTimer.start(); });
    connect(&doc, &Document::frameDataChanged, this, [this](int f) { if (f < 0 || std::abs(f - m_frame) <= 1) refresh(); });
    connect(&doc, &Document::aboutToSwapLayers, this, [this] { cancelTracking(); m_correctionTimer.stop(); });

    connect(&ai, &AiEngine::maskReady, this, &App::onMask);
    connect(&ai, &AiEngine::busyChanged, this, &App::aiBusy);
    connect(&ai, &AiEngine::segmentFailed, this, [this](QString e) { emit message(e, true); });
    connect(&ai, &AiEngine::trackProgress, this, [this](quint64 id, int done, int total, double fps, double eta, int f) {
        if (id != m_trackId) return;
        if (m_updating) return emit progress("Updating changed frames", m_updateDone + done, m_updateTotal, QString("Frame %1").arg(f));
        if (!m_trackIsCorrection) follow(f);
        emit progress(m_trackIsCorrection ? "Updating nearby frames" : "Tracking", done, total,
                      fps > 0 ? QString("%1 frames/s, %2 s left").arg(fps, 0, 'f', fps < 10 ? 1 : 0).arg(std::ceil(eta)) : QString("Preparing"));
    });
    connect(&ai, &AiEngine::trackFinished, this, [this](quint64 id, QString e, bool cancelled) {
        if (id != m_trackId) return;
        m_trackId = 0;
        // It stops early once masks no longer change: the frames it did not visit are fine as they are.
        if (m_trackIsCorrection && e.isEmpty() && !cancelled) doc.setStale(m_trackRequest.clipId, m_trackRequest.layers[0].id, m_staleFirst, m_staleLast, false);
        m_checkTimer.start();
        if (m_updating && e.isEmpty() && !cancelled) {
            m_updateDone += m_trackRequest.last - m_trackRequest.first;
            if (!m_updates.isEmpty()) return startUpdate();
        }
        m_updates.clear();
        m_updating = false;
        emit progress({}, 0, 0, {});
        if (!e.isEmpty()) emit message(e, true);
    });
    m_correctionTimer.setSingleShot(true);
    m_correctionTimer.setInterval(500);  // lets several quick clicks settle into one update
    connect(&m_correctionTimer, &QTimer::timeout, this, &App::startCorrection);

    connect(&tracker, &MotionTracker::progress, this, [this](int d, int t) { if (m_motionRun) emit progress("Tracking motion", d, t, QString("Frame %1 of %2").arg(d).arg(t)); });
    connect(&tracker, &MotionTracker::finished, this, [this](QString m, quint64 run) {
        if (run != m_motionRun) return;  // cancelled, or a newer run has replaced it
        if (!m.isEmpty()) emit message(m, false);
        if (m_motionBackTo >= 0 && doc.layer(m_motionRequest.layerId)) {  // second half of a two-way track
            m_motionRequest.end = std::exchange(m_motionBackTo, -1);
            m_motionRequest.layers = doc.clip(m_motionRequest.clipId)->layers;
            m_followAt = -1;
            m_motionRun = tracker.start(m_motionRequest);
            return;
        }
        m_motionRun = 0;
        emit progress({}, 0, 0, {});
        refresh();
    });
    connect(&tracker, &MotionTracker::transformReady, this, [this](QString c, QString l, int f, QTransform t, double, quint64 run) {
        if (run != m_motionRun) return;
        doc.applyBackground(c, l, f, [&](Layer& x) { x.track[f] = t; });
        follow(f);
    });
    connect(&tracker, &MotionTracker::pointsReady, this, [this](QString c, QString id, int f, QVector<QPointF> p, quint64 run) {
        if (run != m_motionRun) return;
        doc.applyBackground(c, id, f, [&](Layer& l) {
            QVector<TrackPoint> used;
            const int s = m_motionStart;
            for (int i = 0; i < l.trackers.size() && i < p.size(); ++i) {
                if (std::isnan(p[i].x())) continue;
                l.trackers[i].pos[f] = p[i];
                used.push_back({l.trackers[i].id, {{s, l.trackers[i].pos.value(s)}, {f, p[i]}}});
            }
            const auto solved = solveTrackers(used, s);
            if (solved.contains(f)) l.track[f] = l.ownTrackAt(s) * solved[f];
        });
        follow(f);
    });
    connect(&tracker, &MotionTracker::shapeReady, this, [this](QString c, QString id, int f, QVector<QPointF> p, quint64 run) {
        if (run != m_motionRun) return;
        auto* clip = doc.clip(c);
        auto* cur = clip ? clip->layer(id) : nullptr;
        if (!cur || cur->spline.points.size() != p.size()) return tracker.cancel();
        const QTransform inv = effectiveTrack(clip->layers, *cur, f).inverted();
        doc.applyBackground(c, id, f, [&](Layer& l) {
            const int n = p.size(), prev = f > m_motionStart ? f - 1 : f + 1;
            const auto before = l.spline.at(prev);
            QVector<QPointF> q;
            for (auto& x : p) q << inv.map(x);
            for (int i = 0; i < n; ++i) {  // tangents turn and scale with the chord between neighbours
                const QPointF a = before[(i + 1) % n].p - before[(i + n - 1) % n].p, b = q[(i + 1) % n] - q[(i + n - 1) % n];
                const double d = std::max(1e-6, QPointF::dotProduct(a, a));
                const double re = QPointF::dotProduct(a, b) / d, im = (a.x() * b.y() - a.y() * b.x()) / d;
                auto turn = [&](QPointF v) { return QPointF(v.x() * re - v.y() * im, v.x() * im + v.y() * re); };
                l.spline.points[i].keys[f] = BezPoint{q[i], turn(before[i].in), turn(before[i].out), Interp::Linear, before[i].feather};
            }
        });
        follow(f);
    });
    applyAiSettings();
}

App::~App() {
    ++m_epoch;
    ++m_scan;
    m_pool.clear();
    tracker.stop();
    m_pool.waitForDone();
}

// ---- project ------------------------------------------------------------------------------------
void App::newProject() { cancelTracking(); doc.reset({}, {}); }

bool App::openProject(const QString& path, QString* error, bool recovered) {
    Project p;
    if (!ProjectFile::load(path, p, error)) return false;
    cancelTracking();
    QStringList missing;
    for (auto& c : p.clips)
        if (!QFile::exists(c.media.path)) missing << c.media.path;
    doc.reset(std::move(p), recovered ? QString() : path);
    if (recovered) {
        doc.markModified();
    } else {
        QStringList r = recentProjects();
        r.removeAll(path);
        r.prepend(path);
        settings.setValue("recent", r.mid(0, 10));
    }
    if (!missing.isEmpty()) emit message("Media not found: " + missing.join(", ") + ". Right-click the clip to relink it.", true);
    return true;
}
bool App::saveProject(const QString& path, QString* error) {
    if (!ProjectFile::save(doc.project(), path, error)) return false;
    doc.setSaved(path);
    recovery->clear();  // older than the file just saved
    QStringList r = recentProjects();
    r.removeAll(path);
    r.prepend(path);
    settings.setValue("recent", r.mid(0, 10));
    return true;
}
QStringList App::recentProjects() const { return settings.value("recent").toStringList(); }

bool App::importMedia(const QString& path, QString* error) {
    try {
        const VideoReader r(path, false);
        const QString id = doc.addClip(r.info());
        m_frame = 0;
        doc.setActiveClip(id);
        return true;
    } catch (const std::exception& e) {
        if (error) *error = QString::fromUtf8(e.what());
        return false;
    }
}

// ---- viewing and playback -------------------------------------------------------------------------
int App::effectiveDiv() const {
    if (m_proxy) return m_proxy;
    auto* c = doc.clip();
    if (!c) return 1;
    int div = 1;  // the smallest picture that still fills the screen pixels it is drawn on
    while (div < 8 && m_pixelRatio >= div * 2) div *= 2;
    return div;
}
void App::setViewerPixels(double r) {
    const int before = effectiveDiv();
    m_pixelRatio = r;
    if (effectiveDiv() != before) refresh();
}
void App::setProxy(int d) {
    m_proxy = d;
    refresh();
    emit viewChanged();
}

void App::setFrame(int f) {
    auto* c = doc.clip();
    if (!c) return;
    f = std::clamp(f, 0, c->media.frameCount - 1);
    if (f == m_frame) return;
    m_dir = f < m_frame ? -1 : 1;
    m_frame = f;
    emit frameChanged(f);
    refresh();
}
void App::follow(int f) {
    if (m_playing || m_frame != m_followAt || !doc.clip()) return;
    m_followAt = std::clamp(f, 0, doc.clip()->media.frameCount - 1);
    setFrame(m_followAt);
}
void App::stepKey(int dir) {
    auto* l = selectedLayer();
    if (!l) return;
    pause();
    QSet<int> keys = l->spline.keyFrames();
    for (int f : l->prompts.keys()) keys.insert(f);
    int best = -1;
    for (int k : keys)
        if ((k - m_frame) * dir > 0 && (best < 0 || std::abs(k - m_frame) < std::abs(best - m_frame))) best = k;
    if (best >= 0) setFrame(best);
}

// True when both picture and matte for a frame are in memory. With `schedule`, starts whatever is missing.
bool App::ready(int f, cv::Mat* img, MattePtr* matte, bool schedule) {
    auto* c = doc.clip();
    if (!c) return false;
    const int div = effectiveDiv();
    const cv::Mat i = frames.cached(f, div);
    if (i.empty()) return false;
    const QSize size(i.cols, i.rows);
    const size_t k = qHashMulti(0, MaskRenderer::key(c->layers, f, size), c->media.cacheKey());
    auto m = m_mattes.get(k);
    if (!m) {
        if (schedule && !m_rendering.contains(k)) {
            m_rendering.insert(k);
            const double scale = double(i.cols) / c->media.width;
            const quint64 epoch = m_epoch;
            m_pool.start([this, ls = c->layers, f, size, scale, i, k, epoch] {
                if (epoch != m_epoch) return;
                QElapsedTimer t;
                t.start();
                const MattePtr r = MaskRenderer::render(ls, f, size, scale, [&] { return i; }, true);
                m_matteMs = m_matteMs * 0.8 + t.nsecsElapsed() / 1e6 * 0.2;
                m_mattes.put(k, r, r->alpha.total() * 4 + r->tint.total() * 3);
                QMetaObject::invokeMethod(this, [this, k, f] {
                    m_rendering.remove(k);
                    // Not only for frame f: a still shape has one matte for every frame, and the playhead may have moved.
                    show();
                }, Qt::QueuedConnection);
            });
        }
        return false;
    }
    if (img) *img = i;
    if (matte) *matte = *m;
    return true;
}

// Draws the current frame if its parts are ready. Never requests frames: frameReady calls this, and
// a request here would be answered by another frameReady, forever.
void App::show() {
    if (!doc.clip() || m_playing) return;
    cv::Mat img;
    MattePtr m;
    if (ready(m_frame, &img, &m, true)) {
        m_shown = m_frame;
        emit presented(m_frame, img, m);
    }
}
void App::refresh() {
    auto* c = doc.clip();
    if (!c || m_playing) return;
    show();
    const bool inRange = m_frame >= c->inFrame && m_frame <= c->outFrame;
    frames.request(m_frame, effectiveDiv(), m_dir, inRange ? c->inFrame : 0, inRange ? c->outFrame : c->media.frameCount - 1);
}

void App::togglePlay() { 
    if (m_playing) return pause();
    auto* c = doc.clip();
    if (!c) return;
    if (m_frame >= c->outFrame || m_frame < c->inFrame) setFrame(c->inFrame);
    m_playing = true;
    m_playFrom = m_frame;
    m_playClock.start();
    m_fpsClock.start();
    m_fpsCount = 0;
    frames.request(m_frame, effectiveDiv(), 1, c->inFrame, c->outFrame);
    m_tick.start();
    startSound();
    emit playStateChanged(true);
}
void App::startSound() {
    auto* c = doc.clip();
    if (c && c->media.hasAudio && sound()) m_audio.play(c->media.path, m_playFrom / c->media.fps());
    m_audioCheck.start();
}
void App::setSound(bool on) {
    m_audio.setMuted(!on);
    settings.setValue("sound", on);
    if (!m_playing) return;
    if (!on) return m_audio.stop();
    auto* c = doc.clip();
    if (c && c->media.hasAudio) m_audio.play(c->media.path, m_playFrom / c->media.fps() + m_playClock.elapsed() / 1000.0);
}
void App::pause() {
    if (!m_playing) return;
    m_playing = false;
    m_tick.stop();
    m_audio.stop();
    emit playStateChanged(false);
    refresh();
}
void App::tick() {
    auto* c = doc.clip();
    if (!c) return pause();
    int target = m_playFrom + int(m_playClock.elapsed() / 1000.0 * c->media.fps());
    if (target > c->outFrame) {  // loop the work range
        m_playFrom = c->inFrame;
        m_playClock.restart();
        m_frame = c->inFrame - 1;
        target = c->inFrame;
        frames.request(target, effectiveDiv(), 1, c->inFrame, c->outFrame);
        startSound();
    }
    if (m_audioCheck.elapsed() > 500) m_audio.keepInStep(), m_audioCheck.start();
    // Show the newest frame that is ready. Falling behind drops frames rather than slowing time.
    for (int f = target; f > m_frame && f >= c->inFrame; --f) {
        cv::Mat img;
        MattePtr m;
        if (!ready(f, &img, &m, f == target)) {
            if (target - f > 12) break;
            continue;
        }
        m_frame = m_shown = f;
        emit presented(f, img, m);
        emit frameChanged(f);
        frames.request(f, effectiveDiv(), 1, c->inFrame, c->outFrame);
        if (++m_fpsCount >= 10) {
            m_fps = m_fpsCount * 1000.0 / std::max<qint64>(1, m_fpsClock.restart());
            m_fpsCount = 0;
        }
        break;
    }
    if (m_rendering.size() < 12)
        for (int f = target; f <= std::min(target + 8, c->outFrame); ++f) ready(f, nullptr, nullptr, true);
}

// ---- editor state -----------------------------------------------------------------------------------
void App::setMode(Mode m) {
    if (m == m_mode) return;
    m_mode = m;
    std::swap(m_tool, m_otherTool);
    emit modeChanged();
    emit toolChanged();
}
void App::setTool(Tool t) {
    m_tool = t;
    emit toolChanged();
}
void App::select(const QString& id) {
    if (id == m_selected) return;
    m_selected = id;
    selectedPoints.clear();
    emit selectionChanged();
}
bool App::requireLayer(const Layer*& l, const char* what) {
    l = selectedLayer();
    if (!l) emit message(QString("Select a layer to %1").arg(what), false);
    else if (l->locked) emit message(QString("\"%1\" is locked").arg(l->name), false);
    return l && !l->locked;
}
void App::nameLayer(Layer& l, const QString& base, const Clip& c) const {
    int n = 1;
    auto taken = [&](const QString& s) { return std::any_of(c.layers.begin(), c.layers.end(), [&](auto& x) { return x.name == s; }); };
    while (taken(QString("%1 %2").arg(base).arg(n))) ++n;
    l.name = QString("%1 %2").arg(base).arg(n);
    l.color = theme::layerColor(c.layers.size());
}

// ---- objects --------------------------------------------------------------------------------------------
QString App::addObject() {
    if (!doc.clip()) return {};
    Layer l;
    l.kind = LayerKind::Object;
    nameLayer(l, "Object", *doc.clip());
    doc.edit("Add object", [&](Clip& c) { c.layers.push_back(l); });
    select(l.id);
    return l.id;
}

void App::editPrompts(const QString& text, const std::function<void(FramePrompts&)>& fn) {
    auto* c = doc.clip();
    if (!c) return;
    pause();
    const Layer* l = selectedLayer();
    if (!l || l->kind != LayerKind::Object) {
        addObject();  // the first click simply makes an object
        l = selectedLayer();
    }
    if (l->locked) return emit message(QString("\"%1\" is locked").arg(l->name), false);
    const int f = m_frame;
    const QString id = l->id;
    // A correction made while this object is being tracked pauses that track; it resumes from here.
    bool resume = false;
    if (m_trackId)
        for (auto& t : m_trackRequest.layers) resume |= t.id == id;
    if (resume) {
        const int first = m_trackRequest.first, last = m_trackRequest.last;
        cancelTracking();
        m_correction = {id, f, true, true, true, first, last};
    } else if (m_correction.layer != id || m_correction.frame != f || !m_correctionTimer.isActive()) {
        m_correction = {id, f, false, true, true, c->inFrame, c->outFrame};
    }
    cancelOpinion();
    m_correctionTimer.stop();
    doc.edit(text, [&](Clip& k) {
        Layer& x = *k.layer(id);
        FramePrompts& p = x.prompts[f];
        if (p.isEmpty() && x.masks.contains(f)) p.base = x.masks[f];
        fn(p);
    });
    l = doc.layer(id);
    ai.segment(c->id, c->media, *l, f);
}

void App::onMask(const QString& clip, const QString& layer, int f, const MaskPtr& m, quint64 hash, int gen, bool interactive) {
    if (!doc.applyMask(clip, layer, f, m, hash, gen) || !interactive || !autoUpdate) return;
    auto* l = doc.layer(layer);
    if (!l || m_correction.layer != layer || m_correction.frame != f) return;
    bool others = m_correction.extend;
    for (int k : l->masks.keys()) others |= k != f && !l->prompts.contains(k);
    if (others) m_correctionTimer.start();
}

void App::startCorrection() {
    auto* c = doc.clip();
    auto* l = doc.layer(m_correction.layer);
    if (!c || !l || !l->masks.contains(m_correction.frame)) return;
    if (m_trackId) return m_correctionTimer.start();  // another object is tracking; go next
    TrackRequest r;
    r.clipId = c->id;
    r.media = c->media;
    r.layers = {*l};
    r.start = m_correction.frame;
    r.first = std::min(m_correction.first, r.start);
    r.last = std::max(m_correction.last, r.start);
    r.correction = true;
    r.extend = m_correction.extend;
    int lo = r.first, hi = r.last;
    for (int k : l->prompts.keys()) {
        if (k < r.start) lo = std::max(lo, k);
        if (k > r.start) hi = std::min(hi, k);
    }
    doc.setStale(c->id, l->id, lo, hi, true);
    m_staleFirst = lo;
    m_staleLast = hi;
    m_trackIsCorrection = true;
    m_trackRequest = r;
    m_trackId = ai.track(r);
    emit progress("Updating nearby frames", 0, 1, {});
}

void App::trackObjects(bool fwd, bool back) {
    auto* c = doc.clip();
    if (!c) return;
    // The selected object, or every object when something else is selected.
    const Layer* s = selectedLayer();
    const bool one = s && s->kind == LayerKind::Object && !s->prompts.isEmpty();
    if (one && !requireLayer(s, "track")) return;
    pause();
    m_correctionTimer.stop();
    cancelTracking();
    QStringList ids;
    if (one) ids << s->id;
    else
        for (auto& l : c->layers)
            if (l.kind == LayerKind::Object && !l.prompts.isEmpty() && !l.locked) ids << l.id;
    if (ids.isEmpty()) return emit message("Click an object in the viewer first", false);
    int start = m_frame;
    for (auto& id : ids) {  // start where a mask exists: here, or at the nearest prompted frame
        const Layer* l = doc.layer(id);
        if (l->masks.contains(start)) continue;
        int best = -1;
        for (int k : l->prompts.keys())
            if (l->masks.contains(k) && (best < 0 || std::abs(k - m_frame) < std::abs(best - m_frame))) best = k;
        if (best < 0) return emit message(QString("\"%1\" has no mask yet").arg(l->name), false);
        if (ids.size() == 1) start = best;
        else return emit message(QString("\"%1\" has no mask on this frame. Go to a frame where every object is selected, or track one object at a time.").arg(l->name), false);
    }
    doc.edit("Track objects", [&](Clip& k) { for (auto& id : ids) ++k.layer(id)->trackGeneration; });
    c = doc.clip();
    TrackRequest r;
    r.clipId = c->id;
    r.media = c->media;
    for (auto& id : ids) r.layers << *c->layer(id);
    r.start = start;
    r.first = std::min(c->inFrame, start);
    r.last = std::max(c->outFrame, start);
    r.forward = fwd;
    r.backward = back;
    m_trackIsCorrection = false;
    m_trackRequest = r;
    m_followAt = m_frame;
    m_trackId = ai.track(r);
    emit progress("Tracking", 0, 1, "Preparing");
}
void App::cancelTracking() {
    cancelOpinion();
    if (std::exchange(m_scanning, false)) {
        ++m_scan;
        emit progress({}, 0, 0, {});
        emit message("Stopped comparing frames. Right-click the clip and choose \"Check for a new render\" to start again.", false);
    }
    m_updates.clear();
    m_updating = false;
    if (m_trackId) {
        ai.cancelTrack(m_trackId);
        m_trackId = 0;
        emit progress({}, 0, 0, {});
    }
    cancelMotion();
}
void App::cancelMotion() {
    m_motionBackTo = -1;
    tracker.cancel();
    if (!std::exchange(m_motionRun, 0)) return;  // from here on its queued results are ignored
    emit progress({}, 0, 0, {});
    emit message("Tracking stopped", false);
}
void App::clearPromptsOnFrame() {
    const Layer* l;
    if (!requireLayer(l, "clear") || !l->prompts.contains(m_frame)) return;
    cancelTracking();
    editLayer("Clear selection on frame", [f = m_frame](Layer& x) {
        const auto p = x.prompts.take(f);
        if (p.base) x.masks[f] = p.base; else x.masks.remove(f);
    });
}
void App::clearObject() {
    const Layer* l;
    if (!requireLayer(l, "clear") || l->kind != LayerKind::Object) return;
    cancelTracking();
    editLayer("Clear object", [](Layer& x) { x.prompts.clear(); x.masks.clear(); x.stale.clear(); ++x.trackGeneration; });
}

QStringList App::modelRoots() const {
    const QString exe = QCoreApplication::applicationDirPath();
    QStringList r{settings.value("dataDir").toString() + "/models", exe + "/models", exe + "/../models", exe + "/../Resources/models", QDir::currentPath() + "/models"};
    if (const QString u = settings.value("modelFolder").toString(); !u.isEmpty()) r.prepend(u);
    return r;
}
QString App::cudaDir() const {
    const QString folder = settings.value("dataDir").toString() + "/cuda";
    const auto pack = ModelStore::cuda();
    return ModelStore({pack}, folder).isInstalled(pack) ? folder + "/" + pack.id : QString();
}
AiOptions App::aiOptions(bool classic) const {
    AiOptions o;
    const auto models = findModels(modelRoots());
    const QString want = settings.value("model").toString();
    if (!classic) {
        for (auto& m : models)
            if (m.dir == want) o.modelDir = m.dir;
        for (auto& m : models)  // an AppImage has its own model in another place on every start
            if (o.modelDir.isEmpty() && QFileInfo(m.dir).fileName() == QFileInfo(want).fileName()) o.modelDir = m.dir;
        if (o.modelDir.isEmpty() && !models.isEmpty()) o.modelDir = models.first().dir;
    }
    o.provider = settings.value("provider", "Auto").toString();
#ifdef ROTO_DIRECTML
    // Another library takes a restart; until then, use what the loaded one can do.
    if (o.provider == "CUDA" && !usingCuda()) o.provider = "Auto";
    if (o.provider == "DirectML" && usingCuda()) o.provider = "CUDA";
#endif
    o.memoryFrames = settings.value("memoryFrames", 7).toInt();
    o.cacheDir = settings.value("diskCache", true).toBool() ? settings.value("cacheDir").toString() : QString();
    o.memoryBudget = size_t(settings.value("aiCacheMB", 1024).toInt()) << 20;
    o.diskBudget = size_t(settings.value("diskCacheGB", 20).toInt()) << 30;
    return o;
}
void App::applyAiSettings() {
    cancelTracking();
    m_second.reset();
    ai.setOptions(aiOptions(settings.value("model").toString() == "classic"));
}

// ---- changed frames -----------------------------------------------------------------------------------------
void App::replaceMedia(const QString& id, const MediaInfo& info) {
    if (!doc.clip(id)) return;
    doc.setActiveClip(id);
    m_updateAfterScan = true;
    doc.relink(id, info);  // the clip is loaded again, which starts the comparison
}

void App::startScan(bool update) {
    auto* c = doc.clip();
    if (!QFile::exists(c->media.path)) return;
    QHash<QString, QMap<int, MaskPtr>> masks;
    QSet<int> wanted;
    bool unknown = false;
    for (auto& l : c->layers) {
        if (l.kind != LayerKind::Object) continue;
        for (auto it = l.masks.begin(); it != l.masks.end(); ++it) {
            if (it.value()->picture.isEmpty()) { unknown = true; continue; }
            if (it.key() >= c->media.frameCount) continue;
            masks[l.id][it.key()] = it.value();
            wanted.insert(it.key());
        }
    }
    if (unknown) emit message("Some masks come from an older version of the app, so changes to their frames cannot be found. Track them again if the picture changed.", false);
    if (wanted.isEmpty()) return doc.pictureChecked(c->id, {});
    QList<int> list = wanted.values();
    std::sort(list.begin(), list.end());
    m_scanning = true;
    const quint64 run = ++m_scan;
    emit progress("Comparing frames", 0, wanted.size(), {});
    m_pool.start([this, masks, frames = list, media = c->media, id = c->id, run, update, hw = settings.value("hwDecode", true).toBool()] {
        QHash<QString, QSet<int>> changed;
        QSet<int> all;
        QString error;
        try {
            CachedReader r(media, this->frames.cache(), hw);
            for (int i = 0; i < frames.size(); ++i) {
                if (run != m_scan) return;
                const int f = frames[i];
                const QByteArray now = pictureOf(r.get(f, AiEngine::decodeDiv(media)));
                for (auto it = masks.begin(); it != masks.end(); ++it)
                    if (const MaskPtr m = it->value(f); m && !samePicture(m->picture, now)) changed[it.key()].insert(f), all.insert(f);
                if (i % 10 == 0) QMetaObject::invokeMethod(this, [this, run, i, n = frames.size()] { if (run == m_scan && m_scanning) emit progress("Comparing frames", i, n, {}); }, Qt::QueuedConnection);
            }
        } catch (const std::exception& e) {
            error = QString::fromUtf8(e.what());
        }
        QMetaObject::invokeMethod(this, [this, changed, n = all.size(), id, run, update, error] {
            if (run != m_scan || !m_scanning) return;
            m_scanning = false;
            emit progress({}, 0, 0, {});
            if (!error.isEmpty()) return emit message("Could not compare the frames: " + error, true);
            doc.pictureChecked(id, changed);
            if (n && update) {
                emit message(QString("%1 frame%2 changed. Updating only those.").arg(n).arg(n == 1 ? "" : "s"), false);
                updateWaiting();
            }
            else if (n) emit message(QString("The clip's file has changed on %1 frame%2. Choose Track, Update waiting frames to track only those again.").arg(n).arg(n == 1 ? "" : "s"), false);
            else if (update) emit message("No frame with a mask has changed", false);
        }, Qt::QueuedConnection);
    });
}

void App::updateWaiting() {
    if (!doc.clip()) return;
    pause();
    cancelTracking();
    m_correctionTimer.stop();
    m_correction = {};
    QSet<QString> ids;
    for (auto& l : doc.clip()->layers)
        if (l.kind == LayerKind::Object && !l.locked && !l.stale.isEmpty()) ids << l.id;
    if (ids.isEmpty()) return emit message("No frames are waiting for an update", false);
    doc.edit("Update waiting frames", [&](Clip& k) { for (auto& id : ids) ++k.layer(id)->trackGeneration; });
    const Clip* c = doc.clip();
    int stuck = 0;
    m_updateDone = m_updateTotal = 0;
    for (auto& l : c->layers) {
        if (!ids.contains(l.id)) continue;
        QList<int> waiting = l.stale.values();
        std::sort(waiting.begin(), waiting.end());
        auto good = [&](int f) { return l.masks.contains(f) && !l.stale.contains(f); };
        for (qsizetype i = 0, j; i < waiting.size(); i = j) {
            for (j = i + 1; j < waiting.size() && waiting[j] == waiting[j - 1] + 1;) ++j;
            const int a = waiting[i], b = waiting[j - 1];
            if (b >= c->media.frameCount) continue;
            TrackRequest r;
            r.clipId = c->id;
            r.media = c->media;
            r.layers = {l};
            r.first = a;
            r.last = b;
            // From a mask that is still right next to these frames, otherwise from the user's own selection among them.
            if (good(a - 1)) r.start = r.first = a - 1;
            else if (good(b + 1)) r.start = r.last = b + 1;
            else if (const auto p = l.prompts.lowerBound(a); p != l.prompts.end() && p.key() <= b) r.start = p.key();
            else { stuck += b - a + 1; continue; }
            m_updateTotal += r.last - r.first;
            m_updates << r;
        }
    }
    if (stuck) emit message(QString("%1 waiting frames have nothing to start from. Click the object on one of them.").arg(stuck), false);
    if (!m_updates.isEmpty()) startUpdate();
}
void App::startUpdate() {
    const TrackRequest r = m_updates.takeFirst();
    const Layer& l = r.layers[0];
    if (l.stale.contains(r.start)) ai.segment(r.clipId, r.media, l, r.start);  // tracking itself does not report its first frame
    m_updating = true;
    m_trackIsCorrection = false;
    m_followAt = -1;
    m_trackRequest = r;
    m_trackId = ai.track(r);
    emit progress("Updating changed frames", m_updateDone, std::max(1, m_updateTotal), {});
}

// ---- mask check ----------------------------------------------------------------------------------------------
const QMap<int, QString>& App::suspects(const QString& id) const {
    static const QMap<int, QString> none;
    const auto it = m_suspects.constFind(id);
    return it == m_suspects.constEnd() ? none : *it;
}
void App::startCheck() {
    if (m_trackId) return;  // starts again when tracking ends
    if (m_checking) return m_checkTimer.start();
    auto* c = doc.clip();
    QVector<Layer> ls;
    if (c)
        for (auto& l : c->layers)
            if (l.kind == LayerKind::Object && l.masks.size() > 1) ls << l;
    m_checking = true;
    m_pool.start([this, ls, disputed = m_disputed, id = c ? c->id : QString()] {
        QHash<QString, QMap<int, QString>> found;
        for (auto& l : ls) found[l.id] = checkMasks(l, disputed.value(l.id));
        QMetaObject::invokeMethod(this, [this, found, id] {
            m_checking = false;
            if (!doc.clip() || doc.clip()->id != id || found == m_suspects) return;
            m_suspects = found;
            emit suspectsChanged();
        }, Qt::QueuedConnection);
    });
}
void App::stepSuspect(int dir) {
    const Layer* l = selectedLayer();
    if (!l || l->kind != LayerKind::Object) return emit message("Select an object first", false);
    const auto& s = suspects(l->id);
    int best = -1;
    for (int f : s.keys())  // only the first frame of each run
        if (!s.contains(f - 1) && (f - m_frame) * dir > 0 && (best < 0 || std::abs(f - m_frame) < std::abs(best - m_frame))) best = f;
    if (best < 0) return emit message(s.isEmpty() ? "No suspicious frames found" : dir > 0 ? "No more frames to check after this one" : "No more frames to check before this one", false);
    pause();
    setFrame(best);
    int end = best;
    while (s.contains(end + 1)) ++end;
    emit message(QString("Frame %1: %2").arg(end > best ? QString("%1 to %2").arg(best).arg(end) : QString::number(best), s[best]), false);
}

// ---- second opinion --------------------------------------------------------------------------------------------
void App::secondOpinion() {
    const Layer* l = selectedLayer();
    auto* c = doc.clip();
    if (!l || l->kind != LayerKind::Object || l->masks.size() < 2) return emit message("Select an object that has been tracked first", false);
    const bool sam = ai.backendName().startsWith("Classic");  // the one that is not in use
    const AiOptions o = aiOptions(!sam);
    if (sam && o.modelDir.isEmpty()) return emit message("A second opinion needs a SAM 2 model beside the classic engine. See Preferences.", true);
    pause();
    cancelTracking();
    if (!m_second) {
        m_second = std::make_unique<AiEngine>(frames.cache());
        m_second->setHardwareDecode(settings.value("hwDecode", true).toBool());
        m_second->setOptions(o);
        connect(m_second.get(), &AiEngine::modelChanged, this, [this](QString, QString, QString e) {
            if (e.isEmpty()) return;
            cancelOpinion();
            emit message(e, true);
        });
        connect(m_second.get(), &AiEngine::maskReady, this, [this](QString, QString id, int f, MaskPtr other) {
            const Layer* l = doc.layer(id);
            if (!m_opinion || !l || !l->masks.contains(f)) return;
            const MaskPtr mine = l->masks[f];
            if (masksDisagree(mine->field, other->field)) m_disputed[id][f] = mine;
            else m_disputed[id].remove(f);
            m_otherMask = other;
            m_otherFrame = f;
            emit progress("Getting a second opinion", std::min(++m_opinionDone, m_opinionTotal), m_opinionTotal, QString("Frame %1").arg(f));
        });
        connect(m_second.get(), &AiEngine::trackFinished, this, [this](quint64 id, QString e, bool) {
            if (id != m_opinion) return;
            m_opinion = 0;
            if (e.isEmpty() && !m_opinions.isEmpty()) return startOpinion();
            m_opinions.clear();
            emit progress({}, 0, 0, {});
            if (!e.isEmpty()) return emit message(e, true);
            int n = 0;
            for (auto& m : std::as_const(m_disputed)) n += m.size();
            emit message(n ? QString("The engines disagree on %1 frame%2. Press N to go through them.").arg(n).arg(n == 1 ? "" : "s") : QString("Both engines agree on every frame"), false);
            m_checkTimer.start();
        });
    }
    m_disputed.clear();
    m_opinionDone = m_opinionTotal = m_ownSeeds = 0;
    m_otherFrame = -1;
    TrackRequest r;
    r.clipId = c->id;
    r.media = c->media;
    r.layers = {*l};
    const QList<int> have = l->masks.keys();
    if (sam && !l->prompts.isEmpty()) {  // follows the object by itself, from the same selection
        r.start = l->prompts.firstKey();
        r.first = std::min(r.start, have.first());
        r.last = std::max(r.start, have.last());
        m_opinionTotal = r.last - r.first;
        m_opinions << r;
    } else {
        // The classic engine drifts on long runs, so it starts afresh from the mask in question every few
        // frames. What it then tests is whether the masks follow the motion in the picture.
        r.layers[0].prompts.clear();
        r.backward = false;
        for (qsizetype i = 0; i + 1 < have.size();) {
            qsizetype j = i;
            while (j + 1 < have.size() && have[j + 1] == have[j] + 1 && j - i < 5) ++j;
            if (j == i) { ++i; continue; }
            r.start = r.first = have[i];
            r.last = have[j];
            m_opinionTotal += r.last - r.first;
            m_opinions << r;
            i = j;
        }
    }
    if (m_opinions.isEmpty()) return;
    emit progress("Getting a second opinion", 0, m_opinionTotal, "Preparing");
    startOpinion();
}
void App::startOpinion() {
    TrackRequest r = m_opinions.takeFirst();
    Layer& l = r.layers[0];
    // Starting from a mask it just disagreed with would pass that mistake on to the good frames after it.
    // It goes on from its own mask instead, but only once in a row, in case it is the one that went wrong.
    if (m_otherFrame == r.start && m_disputed.value(l.id).contains(r.start) && ++m_ownSeeds <= 1) l.masks[r.start] = m_otherMask;
    else m_ownSeeds = 0;
    m_opinion = m_second->track(r);
}
void App::cancelOpinion() {
    if (!m_opinion) return;
    m_second->cancelTrack(std::exchange(m_opinion, 0));
    m_opinions.clear();
    emit progress({}, 0, 0, {});
}

// ---- splines and layers -----------------------------------------------------------------------------------
QString App::addSpline(Spline s, const QString& name) {
    if (!doc.clip()) return {};
    Layer l;
    l.spline = std::move(s);
    nameLayer(l, name, *doc.clip());
    if (const Layer* sel = selectedLayer()) l.parentId = sel->kind == LayerKind::Group ? sel->id : sel->parentId;
    doc.edit("Add " + name.toLower(), [&](Clip& c) { c.layers.push_back(l); });
    select(l.id);
    return l.id;
}
QString App::addGroup() {
    if (!doc.clip()) return {};
    Layer g;
    g.kind = LayerKind::Group;
    nameLayer(g, "Group", *doc.clip());
    const Layer* s = selectedLayer();
    const QString child = s ? s->id : QString();
    if (s) g.parentId = s->parentId;
    doc.edit("Group", [&](Clip& c) {
        const int i = c.indexOf(child);
        if (i >= 0) c.layers[i].parentId = g.id;
        c.layers.insert(i >= 0 ? i + 1 : c.layers.size(), g);
    });
    select(g.id);
    return g.id;
}
void App::editLayer(const QString& text, const std::function<void(Layer&)>& fn, const QString& key) {
    const Layer* l;
    if (!requireLayer(l, "edit")) return;
    const QString id = l->id;
    doc.edit(text, [&](Clip& c) { fn(*c.layer(id)); }, key.isEmpty() ? key : key + id);
}
void App::deleteSelected() {
    const Layer* l;
    if (!requireLayer(l, "delete")) return;
    if (!selectedPoints.isEmpty() && l->kind == LayerKind::Spline && l->spline.points.size() - selectedPoints.size() >= 2) {
        QList<int> idx = selectedPoints.values();
        std::sort(idx.rbegin(), idx.rend());
        selectedPoints.clear();
        editLayer("Delete points", [&](Layer& x) { for (int i : idx) shape::removePoint(x.spline, i); });
        emit selectionChanged();
        return;
    }
    cancelTracking();
    const QString id = l->id, parent = l->parentId;
    doc.edit("Delete " + l->name, [&](Clip& c) {
        for (auto& x : c.layers) {
            if (x.parentId == id) x.parentId = parent;  // a deleted group leaves its contents behind
            if (x.linkId == id) x.linkId.clear();
        }
        c.layers.removeAt(c.indexOf(id));
    });
}
static Layer freshCopy(const Layer& l) {
    Layer c = l;
    c.id = QUuid::createUuid().toString(QUuid::WithoutBraces);
    return c;
}
void App::duplicateLayer() {
    const Layer* l = selectedLayer();
    if (!l) return;
    Layer c = freshCopy(*l);
    c.name += " copy";
    const QString src = l->id;
    doc.edit("Duplicate", [&](Clip& k) {
        k.layers.insert(k.indexOf(src) + 1, c);
        if (c.kind != LayerKind::Group) return;
        // Duplicate the whole subtree, remapping parents as we go.
        QHash<QString, QString> map{{src, c.id}};
        const auto all = k.layers;
        for (bool more = true; more;) {
            more = false;
            for (auto& x : all)
                if (map.contains(x.parentId) && !map.contains(x.id) && x.id != c.id && !map.values().contains(x.id)) {
                    Layer y = freshCopy(x);
                    y.parentId = map[x.parentId];
                    map[x.id] = y.id;
                    k.layers.push_back(y);
                    more = true;
                }
        }
    });
    select(c.id);
}
void App::copyLayer() {
    if (const Layer* l = selectedLayer()) m_clipboard = *l, m_hasClipboard = true;
}
void App::pasteLayer() {
    if (!m_hasClipboard || !doc.clip()) return;
    Layer c = freshCopy(m_clipboard);
    if (!doc.layer(c.parentId)) c.parentId.clear();  // may come from another clip
    if (!doc.layer(c.linkId)) c.linkId.clear();
    doc.edit("Paste mask", [&](Clip& k) { k.layers.push_back(c); });
    select(c.id);
}
void App::convertToSpline() {
    auto* c = doc.clip();
    const Layer* l = selectedLayer();
    if (!c || !l || l->kind != LayerKind::Object || !l->masks.contains(m_frame)) return emit message("Select an object that has a mask on this frame", false);
    const QSize size = c->media.size();
    Layer plain = *l;
    plain.feather = plain.softness = 0;
    plain.invert = false;
    const cv::Mat img = frames.cached(m_frame, 1);
    const cv::Mat a = MaskRenderer::renderLayer(c->layers, plain, m_frame, size, 1, img.empty() ? GuideFn() : [&] { return img; });
    const auto shapes = shape::fromMask(a, std::max(1.0, size.width() / 960.0), m_frame);
    if (shapes.isEmpty()) return emit message("The mask is empty on this frame", false);
    const QString base = l->name, id = l->id;
    QString first;
    doc.edit("Convert to splines", [&](Clip& k) {
        for (int i = 0; i < std::min<int>(shapes.size(), 8); ++i) {
            Layer s;
            s.name = base + (i ? QString(" shape %1").arg(i + 1) : " shape");
            s.color = l->color;
            s.spline = shapes[i];
            s.parentId = l->parentId;
            k.layers.push_back(s);
            if (i == 0) first = s.id;
        }
        k.layer(id)->visible = false;
    });
    setMode(Mode::Advanced);
    select(first);
}
void App::setKey() {
    editLayer("Set keyframe", [f = m_frame](Layer& l) { shape::setKeyAll(l.spline, f); });
}
void App::removeKey() {
    editLayer("Remove keyframe", [f = m_frame](Layer& l) { shape::removeKey(l.spline, f); });
}

void App::trackMotionBothWays(TrackMethod m, PlanarModel model) {
    auto* c = doc.clip();
    if (!c) return;
    const int f = m_frame;
    if (f >= c->outFrame) return trackMotion(m, model, c->inFrame);
    const quint64 before = m_motionRun;
    trackMotion(m, model, c->outFrame);
    // Not isRunning(): a short forward half can be over already. Its finished() arrives after this.
    if (m_motionRun != before && f > c->inFrame) m_motionBackTo = c->inFrame;
}
void App::trackMotion(TrackMethod m, PlanarModel model, int end) {
    auto* c = doc.clip();
    const Layer* l;
    if (!c || !requireLayer(l, "track")) return;
    if (l->kind == LayerKind::Object) return trackObjects(end > m_frame, end < m_frame);
    if (tracker.isRunning()) return emit message("Motion is already being tracked", false);
    pause();
    end = std::clamp(end, 0, c->media.frameCount - 1);
    if (end == m_frame) return;
    const int f = m_frame;
    editLayer("Track motion", [&](Layer& x) {
        if (m == TrackMethod::Shape) shape::setKeyAll(x.spline, f);
        else if (x.track.isEmpty()) x.trackRef = f, x.track[f] = {};
        else x.track[f] = x.ownTrackAt(f);
    });
    m_motionStart = f;
    MotionRequest r;
    r.clipId = c->id;
    r.layerId = m_selected;
    r.media = c->media;
    r.layers = doc.clip()->layers;
    r.method = m;
    r.model = model;
    r.start = f;
    r.end = end;
    m_followAt = f;
    m_motionBackTo = -1;
    m_motionRequest = r;
    m_motionRun = tracker.start(r);
    emit progress("Tracking motion", 0, std::abs(end - f), "Preparing");
}
void App::setPointFeather(double px) {
    if (selectedPoints.isEmpty()) return;
    editLayer("Point feather", [this, px](Layer& l) {
        for (int i : selectedPoints) {
            BezPoint p = l.spline.points[i].at(m_frame);
            p.feather = px;
            shape::setPoint(l.spline, i, m_frame, p, autoKey);
        }
    }, QString("pointFeather%1/%2/").arg(m_frame).arg(qHash(selectedPoints)));
}
void App::clearTrack() {
    cancelMotion();
    tracker.stop();
    editLayer("Clear tracking", [f = m_frame](Layer& l) {
        // Keep the shape where it is on this frame.
        const QTransform t = l.ownTrackAt(f);
        for (auto& p : l.spline.points)
            for (auto& k : p.keys) {
                const QPointF q = t.map(k.p);
                k.in = t.map(k.p + k.in) - q;
                k.out = t.map(k.p + k.out) - q;
                k.p = q;
            }
        l.track.clear();
        l.trackers.clear();
    });
}
void App::smoothMotion(double s) {
    editLayer("Smooth tracking", [s](Layer& l) { l.track = smoothTrack(l.track, s, l.trackRef); });
}
void App::correctTracker(int i, QPointF pos) {
    doc.gesture([&, f = m_frame, id = m_selected](Clip& c) {
        Layer* l = c.layer(id);
        if (!l || i >= l->trackers.size()) return;
        l->trackers[i].pos[f] = pos;
        if (l->track.isEmpty() || f == l->trackRef) return;
        QVector<TrackPoint> pts;
        for (auto& t : l->trackers)
            if (t.pos.contains(f) && t.pos.contains(l->trackRef)) pts.push_back({t.id, {{l->trackRef, t.pos[l->trackRef]}, {f, t.pos[f]}}});
        const auto s = solveTrackers(pts, l->trackRef);
        if (s.contains(f)) l->track[f] = l->ownTrackAt(l->trackRef) * s[f];
    });
}
QString App::exportName() const {
    auto* c = doc.clip();
    return c ? QFileInfo(c->media.path).completeBaseName() + "_roto" : "roto";
}
}  // namespace roto
