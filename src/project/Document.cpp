#include "project/Document.h"
#include <QDateTime>
#include <QFileInfo>
#include <algorithm>

namespace roto {

class LayersCommand : public QUndoCommand {
public:
    LayersCommand(Document& d, QString clip, QVector<Layer> before, const QString& text, QString key)
        : QUndoCommand(text), m_doc(d), m_clip(std::move(clip)), m_other(std::move(before)), m_key(std::move(key)),
          m_time(QDateTime::currentMSecsSinceEpoch()) {}
    void undo() override { m_doc.swapLayers(m_clip, m_other); }
    void redo() override {
        if (m_first) m_first = false;  // the edit has already been made
        else m_doc.swapLayers(m_clip, m_other);
    }
    int id() const override { return 1; }
    bool mergeWith(const QUndoCommand* o) override {
        auto* c = static_cast<const LayersCommand*>(o);
        if (m_key.isEmpty() || c->m_key != m_key || c->m_clip != m_clip || c->m_time - m_time > 1500) return false;
        m_time = c->m_time;
        return true;
    }

private:
    Document& m_doc;
    QString m_clip;
    QVector<Layer> m_other;  // the state on the far side of this command
    QString m_key;
    qint64 m_time;
    bool m_first = true;
};

Document::Document(QObject* p) : QObject(p) { m_undo.setUndoLimit(300); }

const Clip* Document::clip() const { return clip(m_project.activeClip); }
const Clip* Document::clip(const QString& id) const {
    for (auto& c : m_project.clips)
        if (c.id == id) return &c;
    return nullptr;
}
Clip* Document::mutableClip(const QString& id) {
    for (auto& c : m_project.clips)
        if (c.id == id) return &c;
    return nullptr;
}
const Layer* Document::layer(const QString& id) const {
    auto* c = clip();
    return c ? c->layer(id) : nullptr;
}

void Document::markModified() {
    ++m_changes;
    if (!m_modified) {
        m_modified = true;
        emit modifiedChanged();
    }
}
void Document::reset(Project p, const QString& path) {
    m_undo.clear();
    m_gesture = false;
    m_project = std::move(p);
    m_path = path;
    m_modified = false;
    ++m_changes;
    emit projectReset();
    emit clipsChanged();
    emit activeClipChanged();
    emit layersChanged();
    emit versionsChanged();
    emit modifiedChanged();
}
void Document::setSaved(const QString& path) {
    m_path = path;
    m_modified = false;
    emit modifiedChanged();
}

QString Document::addClip(const MediaInfo& info) {
    Clip c;
    c.name = QFileInfo(info.path).fileName();
    c.media = info;
    c.outFrame = info.frameCount - 1;
    c.checkedVersion = info.version;
    m_project.clips.push_back(c);
    markModified();
    emit clipsChanged();
    return c.id;
}
void Document::removeClip(const QString& id) {
    m_undo.clear();  // commands refer to the clip by id
    const bool active = id == m_project.activeClip;
    m_project.clips.removeIf([&](const Clip& c) { return c.id == id; });
    markModified();
    emit clipsChanged();
    if (active) setActiveClip(m_project.clips.isEmpty() ? QString() : m_project.clips.first().id);
}
void Document::setActiveClip(const QString& id) {
    if (m_project.activeClip == id) return;
    m_project.activeClip = id;
    emit activeClipChanged();
    emit layersChanged();
    emit versionsChanged();
}
void Document::setClipRange(int in, int out) {
    auto* c = mutableClip(m_project.activeClip);
    if (!c) return;
    c->inFrame = std::clamp(in, 0, c->media.frameCount - 1);
    c->outFrame = std::clamp(out, c->inFrame, c->media.frameCount - 1);
    markModified();
    emit clipsChanged();
}
void Document::setSequenceFps(const QString& id, int num, int den) {
    if (auto* c = mutableClip(id); c && c->media.isSequence && num > 0 && den > 0) {
        c->media.fpsNum = num;
        c->media.fpsDen = den;
        markModified();
        emit clipsChanged();
    }
}
void Document::relink(const QString& id, const MediaInfo& info) {
    if (auto* c = mutableClip(id)) {
        c->media = info;
        c->outFrame = std::min(c->outFrame, info.frameCount - 1);
        c->inFrame = std::min(c->inFrame, c->outFrame);
        markModified();
        emit clipsChanged();
        if (id == m_project.activeClip) emit activeClipChanged();
    }
}

void Document::edit(const QString& text, const EditFn& fn, const QString& key) {
    Clip* c = mutableClip(m_project.activeClip);
    if (!c) return;
    if (m_gesture) endGesture();
    QVector<Layer> before = c->layers;
    fn(*c);
    m_undo.push(new LayersCommand(*this, c->id, std::move(before), text, key));
    markModified();
    emit layersChanged();
}
void Document::beginGesture(const QString& text) {
    if (m_gesture) endGesture();
    if (auto* c = clip()) {
        m_gesture = true;
        m_gestureText = text;
        m_gestureBefore = c->layers;
    }
}
void Document::gesture(const EditFn& fn) {
    if (Clip* c = m_gesture ? mutableClip(m_project.activeClip) : nullptr) {
        fn(*c);
        ++m_changes;
        emit layersChanged();
    }
}
void Document::endGesture() {
    if (!m_gesture) return;
    m_gesture = false;
    m_undo.push(new LayersCommand(*this, m_project.activeClip, std::move(m_gestureBefore), m_gestureText, {}));
    m_gestureBefore.clear();
    markModified();
}

void Document::cancelGesture() {
    m_gesture = false;
    m_gestureBefore.clear();
}

// Swapping, rather than storing both sides, means redo also restores results that arrived after
// the edit. Masks tracked from unchanged prompts are kept, so undoing an unrelated edit never
// throws away tracking work that finished in the meantime.
void Document::swapLayers(const QString& id, QVector<Layer>& other) {
    emit aboutToSwapLayers();
    Clip* c = mutableClip(id);
    if (!c) return;
    std::swap(c->layers, other);
    for (auto& l : c->layers) {
        if (l.kind != LayerKind::Object) continue;
        const int i = Clip::indexOf(other, l.id);
        if (i >= 0 && other[i].trackGeneration == l.trackGeneration && other[i].promptsHash() == l.promptsHash()) {
            l.masks = other[i].masks;
            l.stale = other[i].stale;
        }
    }
    markModified();
    if (id != m_project.activeClip) setActiveClip(id);
    else emit layersChanged();
}

bool Document::applyMask(const QString& clipId, const QString& layerId, int frame, const MaskPtr& mask, quint64 hash, int gen) {
    Clip* c = mutableClip(clipId);
    Layer* l = c ? c->layer(layerId) : nullptr;
    if (!l || l->trackGeneration != gen || l->promptsHash() != hash) return false;  // superseded
    l->masks[frame] = mask;
    l->stale.remove(frame);
    markModified();
    if (clipId == m_project.activeClip) emit frameDataChanged(frame);
    return true;
}
void Document::applyBackground(const QString& clipId, const QString& layerId, int frame, const std::function<void(Layer&)>& fn) {
    Clip* c = mutableClip(clipId);
    Layer* l = c ? c->layer(layerId) : nullptr;
    if (!l) return;
    fn(*l);
    markModified();
    if (clipId == m_project.activeClip) emit frameDataChanged(frame);
}
void Document::setStale(const QString& clipId, const QString& layerId, int first, int last, bool on) {
    Clip* c = mutableClip(clipId);
    Layer* l = c ? c->layer(layerId) : nullptr;
    if (!l) return;
    if (!on) l->stale.removeIf([&](int f) { return f >= first && f <= last; });
    else
        for (int f : l->masks.keys())
            if (f >= first && f <= last && !l->prompts.contains(f)) l->stale.insert(f);
    if (clipId == m_project.activeClip) emit frameDataChanged(-1);
}

void Document::pictureChecked(const QString& clipId, const QHash<QString, QSet<int>>& changed) {
    Clip* c = mutableClip(clipId);
    if (!c) return;
    c->checkedVersion = c->media.version;
    for (auto it = changed.begin(); it != changed.end(); ++it)
        if (Layer* l = c->layer(it.key())) l->stale.unite(it.value());
    markModified();
    if (clipId == m_project.activeClip) emit frameDataChanged(-1);
}

void Document::saveVersion(const QString& name) {
    if (auto* c = mutableClip(m_project.activeClip)) {
        c->versions.push_back({name, QDateTime::currentDateTime().toString("yyyy-MM-dd HH:mm"), c->layers});
        markModified();
        emit versionsChanged();
    }
}
void Document::restoreVersion(int i) {
    auto* c = clip();
    if (!c || i < 0 || i >= c->versions.size()) return;
    emit aboutToSwapLayers();
    const QVector<Layer> ls = c->versions[i].layers;
    edit("Restore version", [&](Clip& k) {
        k.layers = ls;
        for (auto& l : k.layers) ++l.trackGeneration;  // keeps undo from carrying masks across versions
    });
}
void Document::deleteVersion(int i) {
    auto* c = mutableClip(m_project.activeClip);
    if (!c || i < 0 || i >= c->versions.size()) return;
    c->versions.removeAt(i);
    markModified();
    emit versionsChanged();
}
}  // namespace roto
