// Owns the open project. Lives on the UI thread; every change to layers goes through edit() or a
// gesture, so everything is undoable. Results from background engines arrive through the apply*
// functions, which are part of the undo step that started the work.
#pragma once
#include <QObject>
#include <QUndoStack>
#include <functional>
#include "core/Model.h"

namespace roto {

class Document : public QObject {
    Q_OBJECT
public:
    explicit Document(QObject* parent = nullptr);
    using EditFn = std::function<void(Clip&)>;

    const Project& project() const { return m_project; }
    const Clip* clip() const;  // the active clip, or null
    const Clip* clip(const QString& id) const;
    const Layer* layer(const QString& id) const;
    const QString& path() const { return m_path; }
    bool isModified() const { return m_modified; }
    quint64 changeCount() const { return m_changes; }

    void reset(Project p, const QString& path);  // new or opened project
    void setSaved(const QString& path);
    void markModified();

    QString addClip(const MediaInfo& info);
    void removeClip(const QString& id);
    void setActiveClip(const QString& id);
    void setClipRange(int in, int out);
    void setSequenceFps(const QString& id, int num, int den);
    void relink(const QString& id, const MediaInfo& info);

    // Consecutive edits with the same non-empty mergeKey become one undo step.
    void edit(const QString& text, const EditFn& fn, const QString& mergeKey = {});
    void beginGesture(const QString& text);
    void gesture(const EditFn& fn);
    void endGesture();
    void cancelGesture();  // ends it without an undo step, for a click that moved nothing
    bool inGesture() const { return m_gesture; }

    bool applyMask(const QString& clip, const QString& layer, int frame, const MaskPtr& mask, quint64 promptsHash, int generation);
    void applyBackground(const QString& clip, const QString& layer, int frame, const std::function<void(Layer&)>& fn);
    void setStale(const QString& clip, const QString& layer, int first, int last, bool on);
    void pictureChecked(const QString& clip, const QHash<QString, QSet<int>>& changed);  // by layer: frames that wait for an update

    void saveVersion(const QString& name);
    void restoreVersion(int index);
    void deleteVersion(int index);

    QUndoStack& undo() { return m_undo; }

signals:
    void projectReset();
    void clipsChanged();
    void activeClipChanged();
    void layersChanged();             // any layer edit
    void frameDataChanged(int frame); // background result for one frame
    void versionsChanged();
    void modifiedChanged();
    void aboutToSwapLayers();         // undo or redo: running jobs must stop first

private:
    friend class LayersCommand;
    Clip* mutableClip(const QString& id);
    void swapLayers(const QString& clipId, QVector<Layer>& other);
    Project m_project;
    QString m_path;
    QUndoStack m_undo;
    bool m_modified = false, m_gesture = false;
    quint64 m_changes = 0;
    QString m_gestureText;
    QVector<Layer> m_gestureBefore;
};
}  // namespace roto
