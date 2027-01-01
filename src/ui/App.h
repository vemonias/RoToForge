// The application controller: owns the document and every engine, and holds editor state such as the
// current frame, mode, tool and selection. Widgets talk to this class, never to each other.
#pragma once
#include <QElapsedTimer>
#include <QObject>
#include <QSettings>
#include <QThreadPool>
#include <QTimer>
#include "ai/AiEngine.h"
#include "export/Exporter.h"
#include "mask/Render.h"
#include "media/FrameServer.h"
#include "project/Document.h"
#include "project/Recovery.h"
#include "track/Tracker.h"
#include "ui/AudioPlayer.h"

namespace roto {

enum class Mode { Simple, Advanced };
enum class Tool { Pan, Click, Brush, Box, Paint, Select, Pen, Rect, Ellipse, Transform, Tracker };
enum class ViewMode { Source, Overlay, Matte, Cutout, CutoutColor, Outline };

struct ViewState {
    ViewMode mode = ViewMode::Overlay;
    double overlayOpacity = 0.5, exposure = 0, gamma = 1;
    QColor background = QColor(0, 177, 64);
    bool onion = false;
    int onionFrames = 2;
    bool showShapes = true, showTrackers = true;
};

class App : public QObject {
    Q_OBJECT
public:
    explicit App(const QString& dataDir, QObject* parent = nullptr);
    ~App() override;

    Document doc;
    QSettings settings;
    FrameServer frames;
    AiEngine ai;
    MotionTracker tracker;
    Exporter exporter;
    std::unique_ptr<Recovery> recovery;

    // ---- project ----
    void newProject();
    bool openProject(const QString& path, QString* error, bool recovered = false);
    bool saveProject(const QString& path, QString* error);
    bool importMedia(const QString& path, QString* error);
    QStringList recentProjects() const;

    // ---- viewing and playback ----
    int frame() const { return m_frame; }
    int shownFrame() const { return m_shown; }
    void setFrame(int f);
    void step(int n) { pause(); setFrame(m_frame + n); }
    void stepKey(int direction);
    bool playing() const { return m_playing; }
    void togglePlay();
    void pause();
    bool sound() const { return !m_audio.muted(); }
    void setSound(bool on);
    void setProxy(int div);  // 0 chooses from the viewer's size
    int proxy() const { return m_proxy; }
    int effectiveDiv() const;
    void setViewerPixels(double imagePxPerScreenPx);
    ViewState view;
    void viewEdited() { emit viewChanged(); }
    double shownFps() const { return m_fps; }
    size_t matteBytes() const { return m_mattes.bytes(); }
    double matteMs() const { return m_matteMs; }

    // ---- editor state ----
    Mode mode() const { return m_mode; }
    void setMode(Mode m);
    Tool tool() const { return m_tool; }
    void setTool(Tool t);
    bool negative = false;  // object and brush tools remove instead of add
    double brushRadius = 24;
    bool autoKey = true, autoUpdate = true;
    const QString& selected() const { return m_selected; }
    const Layer* selectedLayer() const { return doc.layer(m_selected); }
    void select(const QString& id);
    QSet<int> selectedPoints;
    void pointsSelected() { emit selectionChanged(); }

    // ---- objects ----
    QString addObject();
    void editPrompts(const QString& text, const std::function<void(FramePrompts&)>& fn);
    void clearPromptsOnFrame();
    void clearObject();
    void trackObjects(bool forward, bool backward);
    void cancelTracking();
    bool aiTracking() const { return m_trackId != 0; }
    QStringList modelRoots() const;
    void applyAiSettings();

    // ---- splines and layers ----
    QString addSpline(Spline s, const QString& name);
    QString addGroup();
    void editLayer(const QString& text, const std::function<void(Layer&)>& fn, const QString& mergeKey = {});
    void deleteSelected();  // selected points if any, otherwise the layer
    void duplicateLayer();
    void copyLayer();
    void pasteLayer();
    void convertToSpline();
    void setKey();
    void removeKey();
    void trackMotion(TrackMethod m, PlanarModel model, int endFrame);
    void trackMotionBothWays(TrackMethod m, PlanarModel model);
    void clearTrack();
    void setPointFeather(double px);  // on the selected points
    void smoothMotion(double sigma);
    void correctTracker(int index, QPointF pos);
    QString exportName() const;

signals:
    void frameChanged(int frame);          // the playhead moved
    void presented(int frame, cv::Mat rgba, roto::MattePtr matte);
    void playStateChanged(bool playing);
    void viewChanged();
    void modeChanged();
    void toolChanged();
    void selectionChanged();
    void aiBusy(bool busy);
    void progress(QString what, int done, int total, QString detail);  // total 0: idle
    void message(QString text, bool isError);

private:
    void show();
    void refresh();
    bool ready(int f, cv::Mat* img, MattePtr* matte, bool schedule);
    void tick();
    void startSound();
    void nameLayer(Layer& l, const QString& base, const Clip& c) const;
    void startCorrection();
    void onMask(const QString& clip, const QString& layer, int frame, const MaskPtr& m, quint64 hash, int gen, bool interactive);
    void follow(int frame);  // moves the playhead along with tracking until the user moves it
    bool requireLayer(const Layer*& l, const char* what);

    Mode m_mode = Mode::Simple;
    Tool m_tool = Tool::Click;
    Tool m_otherTool = Tool::Select;  // last tool in the other mode
    QString m_selected;
    int m_frame = 0, m_shown = -1, m_dir = 1, m_proxy = 0;
    double m_pixelRatio = 1;
    bool m_playing = false;
    int m_playFrom = 0;
    AudioPlayer m_audio;
    QElapsedTimer m_audioCheck;
    QElapsedTimer m_playClock, m_fpsClock;
    int m_fpsCount = 0;
    double m_fps = 0;
    QTimer m_tick;

    Lru<size_t, MattePtr> m_mattes;
    QSet<size_t> m_rendering;
    QThreadPool m_pool;
    std::atomic<quint64> m_epoch{0};
    std::atomic<double> m_matteMs{0};

    quint64 m_trackId = 0;
    TrackRequest m_trackRequest;
    bool m_trackIsCorrection = false;
    int m_staleFirst = 0, m_staleLast = 0;  // frames the running correction may change
    struct Correction { QString layer; int frame = 0; bool extend = false, forward = true, backward = true; int first = 0, last = 0; } m_correction;
    QTimer m_correctionTimer;
    QVector<Layer> m_motionLayers;
    int m_motionStart = 0;
    MotionRequest m_motionRequest;
    void cancelMotion();
    quint64 m_motionRun = 0;  // 0 when no result is wanted
    int m_motionBackTo = -1;  // frame to track back to once the forward pass ends
    int m_followAt = -1;
    Layer m_clipboard;
    bool m_hasClipboard = false;
};
}  // namespace roto
Q_DECLARE_METATYPE(roto::MattePtr)
Q_DECLARE_METATYPE(cv::Mat)
