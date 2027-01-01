#include "ui/MainWindow.h"
#include <QLineEdit>
#include <QKeyEvent>
#include <QApplication>
#include <QAbstractSpinBox>
#include <QActionGroup>
#include <QButtonGroup>
#include <QCloseEvent>
#include <QComboBox>
#include <QCoreApplication>
#include <QDateTime>
#include <QDockWidget>
#include <QFileDialog>
#include <QLabel>
#include <QMenuBar>
#include <QMessageBox>
#include <QProcess>
#include <QProgressBar>
#include <QPushButton>
#include <QStatusBar>
#include <QToolBar>
#include <QToolButton>
#include "project/ProjectFile.h"
#include "ui/Dialogs.h"
#include "ui/Panels.h"
#include "ui/Theme.h"
#include "ui/Timeline.h"
#include "ui/Updater.h"
#include "ui/Viewer.h"

namespace roto {

static const QString kProjectFilter = QString("RotoForge projects (*.%1)").arg(ProjectFile::kExtension);
static constexpr int kLayoutVersion = 1;

MainWindow::MainWindow(App& a) : m_app(a) {
    setDockOptions(AnimatedDocks | AllowNestedDocks | AllowTabbedDocks);
    setCorner(Qt::BottomLeftCorner, Qt::BottomDockWidgetArea);
    setCorner(Qt::BottomRightCorner, Qt::BottomDockWidgetArea);
    resize(1600, 960);
    buildPanels();
    buildActions();
    qApp->installEventFilter(this);
    buildToolbars();
    buildStatus();
    rebuildTools();
    connect(&a, &App::modeChanged, this, &MainWindow::rebuildTools);
    connect(&a.doc, &Document::modifiedChanged, this, &MainWindow::syncTitle);
    connect(&a.doc, &Document::projectReset, this, &MainWindow::syncTitle);
    connect(&a.exporter, &Exporter::progress, this, [this](int d, int t, double fps) {
        emit m_app.progress("Exporting", d, t, QString("%1 frames/s").arg(fps, 0, 'f', 1));
    });
    connect(&a.exporter, &Exporter::finished, this, [this](bool ok, QString msg) {
        emit m_app.progress({}, 0, 0, {});
        if (ok) emit m_app.message("Exported to " + m_exportPath + (msg.isEmpty() ? "" : ". " + msg), false);
        else if (msg == "Export cancelled") emit m_app.message(msg, false);
        else QMessageBox::critical(this, "Export failed", msg);
    });
    syncTitle();
    resetLayout();
    if (m_app.settings.value("layoutVersion").toInt() == kLayoutVersion) {
        restoreGeometry(m_app.settings.value("geometry").toByteArray());
        restoreState(m_app.settings.value("state").toByteArray(), kLayoutVersion);
    }
}

void MainWindow::buildPanels() {
    auto* centre = new QWidget;
    auto* v = new QVBoxLayout(centre);
    v->setContentsMargins(0, 0, 0, 0);
    v->setSpacing(0);
    m_tools = new QToolBar;
    m_tools->setIconSize({18, 18});
    m_viewer = new Viewer(m_app);
    v->addWidget(m_tools);
    v->addWidget(m_viewer, 1);
    setCentralWidget(centre);

    auto dock = [&](const QString& name, QWidget* w, Qt::DockWidgetArea area) {
        auto* d = new QDockWidget(name);
        d->setObjectName(name);
        d->setWidget(w);
        d->setFeatures(QDockWidget::DockWidgetMovable | QDockWidget::DockWidgetClosable | QDockWidget::DockWidgetFloatable);
        addDockWidget(area, d);
        m_docks << d;
        return d;
    };
    auto* media = new MediaPanel(m_app);
    m_layers = new LayersPanel(m_app);
    m_inspector = new Inspector(m_app);
    m_perf = new PerformancePanel(m_app);
    dock("Project", media, Qt::LeftDockWidgetArea);
    dock("Masks", m_layers, Qt::LeftDockWidgetArea);
    dock("Versions", new VersionsPanel(m_app), Qt::LeftDockWidgetArea);
    dock("Inspector", m_inspector, Qt::RightDockWidgetArea);
    dock("Performance", m_perf, Qt::RightDockWidgetArea);

    auto* bottom = new QWidget;
    auto* bv = new QVBoxLayout(bottom);
    bv->setContentsMargins(0, 0, 0, 0);
    bv->setSpacing(0);
    auto* transport = new QToolBar;
    transport->setObjectName("transport");
    transport->setIconSize({16, 16});
    m_timeline = new Timeline(m_app);
    bv->addWidget(transport);
    bv->addWidget(m_timeline, 1);
    dock("Timeline", bottom, Qt::BottomDockWidgetArea);

    connect(media, &MediaPanel::importWanted, this, [this] { m_actions["import"]->trigger(); });
    connect(media, &MediaPanel::filesDropped, this, &MainWindow::importFiles);
    connect(m_viewer, &Viewer::filesDropped, this, &MainWindow::importFiles);
    connect(m_viewer, &Viewer::contextMenuWanted, this, [this](QPoint g) {
        std::unique_ptr<QMenu> m(m_layers->buildMenu(this));
        m->addSeparator();
        m->addAction(m_actions["fit"]);
        m->exec(g);
    });
}
void MainWindow::resetLayout() {
    for (auto* d : m_docks) {
        d->setFloating(false);
        d->show();
        addDockWidget(d->objectName() == "Timeline" ? Qt::BottomDockWidgetArea : d->objectName() == "Inspector" || d->objectName() == "Performance" ? Qt::RightDockWidgetArea : Qt::LeftDockWidgetArea, d);
    }
    auto f = [&](const char* n) { return findChild<QDockWidget*>(n); };
    tabifyDockWidget(f("Masks"), f("Versions"));
    tabifyDockWidget(f("Inspector"), f("Performance"));
    f("Masks")->raise();
    f("Inspector")->raise();
    resizeDocks({f("Project"), f("Inspector")}, {260, 320}, Qt::Horizontal);
    resizeDocks({f("Project"), f("Masks")}, {200, 400}, Qt::Vertical);
    resizeDocks({f("Timeline")}, {230}, Qt::Vertical);
}

// Return also finishes a spline; while typing in a field it has to confirm the field instead.
bool MainWindow::eventFilter(QObject* o, QEvent* e) {
    if (e->type() == QEvent::ShortcutOverride && (qobject_cast<QLineEdit*>(o) || qobject_cast<QAbstractSpinBox*>(o))) {
        const int k = static_cast<QKeyEvent*>(e)->key();
        if (k == Qt::Key_Return || k == Qt::Key_Enter) {
            e->accept();
            return true;
        }
    }
    return QMainWindow::eventFilter(o, e);
}

QAction* MainWindow::action(const QString& id, const QString& text, const QString& icon, const QKeySequence& key, const std::function<void()>& fn) {
    auto* a = new QAction(text, this);
    a->setObjectName(id);
    if (!icon.isEmpty()) a->setIcon(theme::icon(icon));
    const QString saved = "shortcuts/" + id;
    a->setShortcut(m_app.settings.contains(saved) ? QKeySequence(m_app.settings.value(saved).toString()) : key);
    connect(a, &QAction::triggered, this, [fn] { fn(); });
    addAction(a);
    m_actions[id] = a;
    m_ordered << a;
    return a;
}

void MainWindow::buildActions() {
    App& a = m_app;
    auto* file = menuBar()->addMenu("&File");
    file->addAction(action("new", "New project", "", QKeySequence::New, [this] { if (confirmDiscard()) m_app.newProject(); }));
    file->addAction(action("newWindow", "New window", "", QKeySequence("Ctrl+Shift+N"), [] { QProcess::startDetached(QCoreApplication::applicationFilePath(), {}); }));
    file->addAction(action("open", "Open project...", "folder", QKeySequence::Open, [this] { openDialog(); }));
    m_recent = file->addMenu("Open recent");
    connect(m_recent, &QMenu::aboutToShow, this, &MainWindow::rebuildRecent);
    file->addSeparator();
    file->addAction(action("save", "Save", "", QKeySequence::Save, [this] { save(false); }));
    file->addAction(action("saveAs", "Save as...", "", QKeySequence("Ctrl+Shift+S"), [this] { save(true); }));
    file->addSeparator();
    file->addAction(action("import", "Import media...", "film", QKeySequence("Ctrl+I"), [this] {
        const QStringList f = QFileDialog::getOpenFileNames(this, "Import media", m_app.settings.value("importDir").toString(),
            "Video and images (*.mp4 *.mov *.m4v *.mkv *.avi *.webm *.mxf *.png *.exr *.jpg *.jpeg *.tif *.tiff *.dpx);;All files (*)");
        importFiles(f);
    }));
    file->addAction(action("export", "Export...", "export", QKeySequence("Ctrl+E"), [this] { startExport(); }));
    file->addSeparator();
    file->addAction(action("quit", "Quit", "", QKeySequence::Quit, [this] { close(); }));

    auto* edit = menuBar()->addMenu("&Edit");
    auto* undo = action("undo", "Undo", "undo", QKeySequence::Undo, [&a] { a.doc.endGesture(); a.doc.undo().undo(); });
    auto* redo = action("redo", "Redo", "redo", QKeySequence::Redo, [&a] { a.doc.undo().redo(); });
    undo->setEnabled(false);
    redo->setEnabled(false);
    connect(&a.doc.undo(), &QUndoStack::canUndoChanged, undo, &QAction::setEnabled);
    connect(&a.doc.undo(), &QUndoStack::canRedoChanged, redo, &QAction::setEnabled);
    connect(&a.doc.undo(), &QUndoStack::undoTextChanged, undo, [undo](const QString& t) { undo->setText(t.isEmpty() ? "Undo" : "Undo " + t.toLower()); });
    connect(&a.doc.undo(), &QUndoStack::redoTextChanged, redo, [redo](const QString& t) { redo->setText(t.isEmpty() ? "Redo" : "Redo " + t.toLower()); });
    edit->addActions({undo, redo});
    edit->addSeparator();
    edit->addAction(action("copy", "Copy mask", "copy", QKeySequence::Copy, [&a] { a.copyLayer(); }));
    edit->addAction(action("paste", "Paste mask", "", QKeySequence::Paste, [&a] { a.pasteLayer(); }));
    edit->addAction(action("duplicate", "Duplicate mask", "", QKeySequence("Ctrl+D"), [&a] { a.duplicateLayer(); }));
    edit->addAction(action("delete", "Delete", "trash", QKeySequence::Delete, [&a] { a.deleteSelected(); }));
    edit->addAction(action("selectAll", "Select all points", "", QKeySequence::SelectAll, [&a] {
        if (auto* l = a.selectedLayer()) for (int i = 0; i < l->spline.points.size(); ++i) a.selectedPoints.insert(i);
        a.pointsSelected();
    }));
    edit->addSeparator();
    edit->addAction(action("prefs", "Preferences...", "gear", QKeySequence("Ctrl+,"), [this] { PreferencesDialog(m_app, m_ordered, this).exec(); }));

    auto* mask = menuBar()->addMenu("&Mask");
    mask->addAction(action("newObject", "New object", "object", QKeySequence("Ctrl+Shift+O"), [&a] { a.addObject(); }));
    mask->addAction(action("group", "Group", "folder", QKeySequence("Ctrl+G"), [&a] { a.addGroup(); }));
    mask->addAction(action("invert", "Invert", "", QKeySequence("Ctrl+Shift+I"), [&a] { a.editLayer("Invert", [](Layer& l) { l.invert ^= true; }); }));
    mask->addAction(action("toSpline", "Convert object to splines", "spline", QKeySequence("Ctrl+Shift+B"), [&a] { a.convertToSpline(); }));
    mask->addSeparator();
    mask->addAction(action("setKey", "Set keyframe", "key", QKeySequence("K"), [&a] { a.setKey(); }));
    mask->addAction(action("removeKey", "Remove keyframe", "", QKeySequence("Shift+K"), [&a] { a.removeKey(); }));

    auto* track = menuBar()->addMenu("&Track");
    auto motion = [this](int dir, bool one) {
        App& x = m_app;
        auto* c = x.doc.clip();
        auto* l = x.selectedLayer();
        if (!c) return;
        if (!l || l->kind == LayerKind::Object) return x.trackObjects(dir >= 0, dir <= 0);
        if (dir == 0) return x.trackMotionBothWays(m_inspector->method(), m_inspector->model());
        x.trackMotion(m_inspector->method(), m_inspector->model(), one ? x.frame() + dir : dir >= 0 ? c->outFrame : c->inFrame);
    };
    track->addAction(action("track", "Track", "trackboth", QKeySequence("T"), [motion] { motion(0, false); }));
    track->addAction(action("trackForward", "Track forward", "trackfwd", QKeySequence("Ctrl+T"), [motion] { motion(1, false); }));
    track->addAction(action("trackBackward", "Track backward", "trackback", QKeySequence("Shift+T"), [motion] { motion(-1, false); }));
    track->addAction(action("trackNext", "Track one frame forward", "", QKeySequence("Alt+Right"), [motion] { motion(1, true); }));
    track->addAction(action("trackPrev", "Track one frame backward", "", QKeySequence("Alt+Left"), [motion] { motion(-1, true); }));
    track->addSeparator();
    track->addAction(action("nextSuspect", "Next frame to check", "check", QKeySequence("N"), [&a] { a.stepSuspect(1); }));
    track->addAction(action("prevSuspect", "Previous frame to check", "", QKeySequence("Shift+N"), [&a] { a.stepSuspect(-1); }));
    track->addAction(action("secondOpinion", "Get a second opinion", "", {}, [&a] { a.secondOpinion(); }));
    track->addAction(action("updateWaiting", "Update waiting frames", "", QKeySequence("Ctrl+Shift+T"), [&a] { a.updateWaiting(); }));
    track->addSeparator();
    track->addAction(action("stop", "Stop tracking or cancel", "stop", QKeySequence("Esc"), [this] {
        if (m_viewer->penActive() || !m_app.selectedPoints.isEmpty()) m_viewer->cancelTool();
        else m_app.cancelTracking();
    }));

    auto* view = menuBar()->addMenu("&View");
    view->addAction(action("fit", "Fit to window", "fit", QKeySequence("F"), [this] { m_viewer->fit(); }));
    view->addAction(action("actual", "Actual size", "", QKeySequence("Ctrl+1"), [this] { m_viewer->setZoom(1 / devicePixelRatioF()); }));
    const char* modes[] = {"Original", "Overlay", "Matte", "Cut-out", "Cut-out on colour", "Focus"};
    for (int i = 0; i < 6; ++i)
        view->addAction(action(QString("view%1").arg(i), QString("Show %1").arg(QString(modes[i]).toLower()), "", QKeySequence(QString("Shift+%1").arg(i + 1)), [this, i] { m_app.view.mode = ViewMode(i); m_app.viewEdited(); }));
    view->addAction(action("onion", "Onion skin", "onion", QKeySequence("O"), [&a] { a.view.onion ^= true; a.viewEdited(); }));
    view->addAction(action("outlines", "Show shapes and outlines", "", QKeySequence("H"), [&a] { a.view.showShapes ^= true; a.viewEdited(); }));
    view->addSeparator();
    view->addAction(action("mode", "Switch between Simple and Advanced", "wand", QKeySequence("Tab"), [&a] { a.setMode(a.mode() == Mode::Simple ? Mode::Advanced : Mode::Simple); }));
    auto* panels = view->addMenu("Panels");
    for (auto* d : m_docks) panels->addAction(d->toggleViewAction());
    view->addAction(action("reset", "Reset workspace", "", {}, [this] { resetLayout(); }));

    auto* play = menuBar()->addMenu("&Playback");
    play->addAction(action("play", "Play or pause", "play", QKeySequence("Space"), [&a] { a.togglePlay(); }));
    play->addAction(action("next", "Next frame", "next", QKeySequence("Right"), [&a] { a.step(1); }));
    play->addAction(action("prev", "Previous frame", "prev", QKeySequence("Left"), [&a] { a.step(-1); }));
    play->addAction(action("next10", "Forward 10 frames", "", QKeySequence("Shift+Right"), [&a] { a.step(10); }));
    play->addAction(action("prev10", "Back 10 frames", "", QKeySequence("Shift+Left"), [&a] { a.step(-10); }));
    play->addAction(action("first", "Go to in point", "first", QKeySequence("Home"), [&a] { a.pause(); if (auto* c = a.doc.clip()) a.setFrame(c->inFrame); }));
    play->addAction(action("last", "Go to out point", "last", QKeySequence("End"), [&a] { a.pause(); if (auto* c = a.doc.clip()) a.setFrame(c->outFrame); }));
    play->addAction(action("nextKey", "Next keyframe", "nextkey", QKeySequence("."), [&a] { a.stepKey(1); }));
    play->addAction(action("prevKey", "Previous keyframe", "prevkey", QKeySequence(","), [&a] { a.stepKey(-1); }));
    auto* sound = action("sound", "Play sound", "sound", QKeySequence("M"), [this, &a] { a.setSound(m_actions["sound"]->isChecked()); });
    sound->setCheckable(true);
    sound->setChecked(a.sound());
    play->addAction(sound);
    play->addAction(action("in", "Set in point", "", QKeySequence("I"), [&a] { if (auto* c = a.doc.clip()) a.doc.setClipRange(a.frame(), std::max(a.frame(), c->outFrame)); }));
    play->addAction(action("out", "Set out point", "", QKeySequence("Shift+O"), [&a] { if (auto* c = a.doc.clip()) a.doc.setClipRange(std::min(a.frame(), c->inFrame), a.frame()); }));

    action("smaller", "Smaller brush", "", QKeySequence("["), [&a] { a.brushRadius = std::max(1.0, a.brushRadius / 1.15); emit a.viewChanged(); });
    action("larger", "Larger brush", "", QKeySequence("]"), [&a] { a.brushRadius = std::min(1000.0, a.brushRadius * 1.15); emit a.viewChanged(); });
    action("closePen", "Finish open spline", "", QKeySequence("Return"), [this] { m_viewer->finishPen(false); });
    action("sign", "Switch between keep and remove", "", QKeySequence("X"), [&a] { a.negative ^= true; emit a.toolChanged(); });

    struct T { Tool t; const char *id, *icon, *name, *key; };
    const QVector<T> simple = {{Tool::Click, "click", "click", "Click to select an object", "Q"}, {Tool::Brush, "brush", "brush", "Brush over an object as a hint", "B"},
                               {Tool::Box, "box", "box", "Draw a box around an object", "R"}, {Tool::Paint, "paint", "paint", "Paint or erase the mask directly", "P"},
                               {Tool::Pan, "pan", "hand", "Pan (or middle mouse button)", "G"}};
    const QVector<T> advanced = {{Tool::Select, "select", "select", "Select and edit points", "V"}, {Tool::Pen, "pen", "pen", "Draw a Bezier spline", "P"},
                                 {Tool::Rect, "rect", "rect", "Rectangle", "R"}, {Tool::Ellipse, "ellipse", "ellipse", "Ellipse", "E"},
                                 {Tool::Transform, "transform", "transform", "Move, scale and rotate", "W"}, {Tool::Tracker, "tracker", "tracker", "Place tracker points", "U"},
                                 {Tool::Pan, "pan", "hand", "Pan (or middle mouse button)", "G"}};
    auto tools = [&](const QVector<T>& list, const QString& mode, QList<QAction*>& out) {
        auto* group = new QActionGroup(this);
        for (auto& x : list) {
            auto* t = action("tool" + mode + "_" + x.id, x.name, x.icon, QKeySequence(x.key), [&a, k = x.t] { a.setTool(k); });
            t->setProperty("mode", mode);
            t->setCheckable(true);
            t->setChecked(a.tool() == x.t);
            group->addAction(t);
            auto tip = [t] { const QString k = t->shortcut().toString(QKeySequence::NativeText); t->setToolTip(k.isEmpty() ? t->text() : QString("%1 (%2)").arg(t->text(), k)); };
            tip();
            connect(t, &QAction::changed, t, [t, tip] { QSignalBlocker b(t); tip(); });
            connect(&a, &App::toolChanged, t, [&a, t, k = x.t] { t->setChecked(a.tool() == k); });
            out << t;
        }
    };
    tools(simple, "Simple", m_simpleTools);
    tools(advanced, "Advanced", m_advancedTools);

    auto* help = menuBar()->addMenu("&Help");
    help->addAction("Check for updates...", this, [this] { lookForUpdate(true); });
    help->addAction("About RotoForge", this, [this] {
        QMessageBox::about(this, "RotoForge", QString("<b>RotoForge %1</b><p>AI engine: %2 on %3<br>Display: %4</p>").arg(QCoreApplication::applicationVersion(), m_app.ai.backendName(), m_app.ai.device(), m_viewer->glRenderer()));
    });
}

void MainWindow::buildToolbars() {
    auto* top = new QToolBar("Main");
    top->setObjectName("main");
    top->setMovable(false);
    top->setIconSize({18, 18});
    addToolBar(top);
    top->addActions({m_actions["import"], m_actions["undo"], m_actions["redo"]});
    auto spacer = [] { auto* w = new QWidget; w->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred); return w; };
    top->addWidget(spacer());
    m_simple = new QPushButton("Simple");
    m_advanced = new QPushButton("Advanced");
    auto* g = new QButtonGroup(this);
    for (auto* b : {m_simple, m_advanced}) b->setObjectName("modeButton"), b->setCheckable(true), b->setFocusPolicy(Qt::NoFocus), g->addButton(b), top->addWidget(b);
    m_simple->setToolTip("AI object selection and tracking (Tab)");
    m_advanced->setToolTip("Bezier splines, keyframes and motion tracking (Tab)");
    connect(m_simple, &QPushButton::clicked, this, [this] { m_app.setMode(Mode::Simple); });
    connect(m_advanced, &QPushButton::clicked, this, [this] { m_app.setMode(Mode::Advanced); });
    top->addWidget(spacer());
    auto* ex = new QPushButton(theme::icon("export"), "Export");
    ex->setProperty("primary", true);
    ex->setFocusPolicy(Qt::NoFocus);
    connect(ex, &QPushButton::clicked, m_actions["export"], &QAction::trigger);
    top->addWidget(ex);

    auto* t = findChild<QToolBar*>("transport");
    t->addActions({m_actions["first"], m_actions["prevKey"], m_actions["prev"]});
    m_play = new QToolButton;
    m_play->setIcon(theme::icon("play"));
    m_play->setToolTip("Play or pause (Space)");
    connect(m_play, &QToolButton::clicked, m_actions["play"], &QAction::trigger);
    t->addWidget(m_play);
    t->addActions({m_actions["next"], m_actions["nextKey"], m_actions["last"]});
    connect(&m_app, &App::playStateChanged, this, [this](bool on) { m_play->setIcon(theme::icon(on ? "pause" : "play")); });
    t->addSeparator();
    t->addActions({m_actions["trackBackward"], m_actions["track"], m_actions["trackForward"], m_actions["stop"], m_actions["nextSuspect"]});
    t->addSeparator();
    t->addAction(m_actions["setKey"]);
    t->addAction(m_actions["onion"]);
    t->addAction(m_actions["sound"]);
}

// The tool strip above the viewer shows only the tools of the current mode.
void MainWindow::rebuildTools() {
    const bool simple = m_app.mode() == Mode::Simple;
    (simple ? m_simple : m_advanced)->setChecked(true);
    m_tools->clear();
    // Both modes reuse some keys. Disabled actions give theirs up.
    for (auto* x : m_simpleTools) x->setEnabled(simple);
    for (auto* x : m_advancedTools) x->setEnabled(!simple);
    m_tools->addActions(simple ? m_simpleTools : m_advancedTools);
    if (simple) {
        m_tools->addSeparator();
        m_sign = new QToolButton;
        m_sign->setToolButtonStyle(Qt::ToolButtonTextBesideIcon);
        m_sign->setToolTip("Whether tools add to the object or take away from it (X). Hold Alt to do the opposite.");
        auto sync = [this, b = m_sign] { b->setText(m_app.negative ? "Remove" : "Keep"); b->setIcon(theme::icon(m_app.negative ? "minus" : "plus", m_app.negative ? theme::bad : theme::good)); };
        sync();
        connect(m_sign, &QToolButton::clicked, m_actions["sign"], &QAction::trigger);
        connect(&m_app, &App::toolChanged, m_sign, sync);
        m_tools->addWidget(m_sign);
    }
    auto* sp = new QWidget;
    sp->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
    m_tools->addWidget(sp);
    m_view = new QComboBox;
    m_view->addItems({"Original", "Overlay", "Matte", "Cut-out", "Cut-out on colour", "Focus"});
    m_view->setCurrentIndex(int(m_app.view.mode));
    m_view->setFocusPolicy(Qt::NoFocus);
    connect(m_view, &QComboBox::activated, this, [this](int i) { m_app.view.mode = ViewMode(i); m_app.viewEdited(); });
    connect(&m_app, &App::viewChanged, m_view, [this, c = m_view] { c->setCurrentIndex(int(m_app.view.mode)); });
    m_tools->addWidget(m_view);
    m_proxy = new QComboBox;
    m_proxy->setToolTip("Preview resolution. Auto matches the viewer's size. Exports always use full resolution.");
    for (auto& [n, d] : {std::pair{"Auto", 0}, {"Full", 1}, {"Half", 2}, {"Quarter", 4}}) m_proxy->addItem(n, d);
    m_proxy->setCurrentIndex(m_proxy->findData(m_app.proxy()));
    m_proxy->setFocusPolicy(Qt::NoFocus);
    connect(m_proxy, &QComboBox::activated, this, [this, c = m_proxy](int i) { m_app.setProxy(c->itemData(i).toInt()); });
    m_tools->addWidget(m_proxy);
    m_zoom = new QToolButton;
    m_zoom->setToolTip("Fit to window (F)");
    m_zoom->setMinimumWidth(52);
    m_zoom->setText(QString("%1%").arg(std::lround(m_viewer->zoom() * 100)));
    connect(m_viewer, &Viewer::zoomChanged, m_zoom, [z = m_zoom](double x) { z->setText(QString("%1%").arg(std::lround(x * 100))); });
    connect(m_zoom, &QToolButton::clicked, m_viewer, &Viewer::fit);
    m_tools->addWidget(m_zoom);
}

void MainWindow::buildStatus() {
    auto* s = statusBar();
    s->setSizeGripEnabled(false);
    m_message = new QLabel;
    m_busy = new QLabel;
    m_progress = new QProgressBar;
    m_progress->setFixedWidth(260);
    m_cancel = new QPushButton("Cancel");
    m_cancel->setStyleSheet("padding: 2px 10px;");
    m_cursor = new QLabel;
    m_model = new QLabel("Loading AI engine");
    s->addWidget(m_message, 1);
    for (QWidget* w : {static_cast<QWidget*>(m_busy), static_cast<QWidget*>(m_progress), static_cast<QWidget*>(m_cancel), static_cast<QWidget*>(m_cursor), static_cast<QWidget*>(m_model)}) s->addPermanentWidget(w);
    m_progress->hide();
    m_cancel->hide();
    m_messageTimer.setSingleShot(true);
    connect(&m_messageTimer, &QTimer::timeout, m_message, &QLabel::clear);
    connect(&m_app, &App::message, this, [this](QString t, bool err) {
        m_message->setStyleSheet(err ? "color: #f05d5d;" : "color: #e3e5ea;");
        m_message->setText(t);
        m_message->setToolTip(t);
        m_messageTimer.start(err ? 15000 : 7000);
    });
    connect(&m_app, &App::progress, this, [this](QString what, int d, int t, QString detail) {
        m_progress->setVisible(t > 0);
        m_cancel->setVisible(t > 0);
        if (t <= 0) return;
        m_progress->setRange(0, t);
        m_progress->setValue(d);
        m_progress->setFormat(what + (detail.isEmpty() ? QString() : ": " + detail));
    });
    connect(m_cancel, &QPushButton::clicked, this, [this] { m_app.exporter.isRunning() ? m_app.exporter.cancel() : m_app.cancelTracking(); });
    connect(&m_app, &App::aiBusy, this, [this](bool on) { m_busy->setText(on ? "Selecting object" : QString()); });
    connect(&m_app.ai, &AiEngine::modelChanged, this, [this](QString n, QString d, QString e) {
        m_model->setText(n + " | " + d);
        if (!e.isEmpty()) emit m_app.message("The AI model could not be loaded: " + e, true);
    });
    if (!m_app.ai.backendName().isEmpty()) m_model->setText(m_app.ai.backendName() + " | " + m_app.ai.device());  // it may have loaded already
    connect(m_viewer, &Viewer::cursorAt, this, [this](QPointF p, QColor c, double a) {
        m_cursor->setText(QString("%1, %2   R %3 G %4 B %5   A %6").arg(int(p.x())).arg(int(p.y())).arg(c.red()).arg(c.green()).arg(c.blue()).arg(a, 0, 'f', 2));
    });
    auto* t = new QTimer(this);
    connect(t, &QTimer::timeout, this, [this, t] { if (!m_viewer->glRenderer().isEmpty()) m_perf->setRenderer(m_viewer->glRenderer()), t->stop(); });
    t->start(500);
}

// ---- files ---------------------------------------------------------------------------------------------------------
void MainWindow::syncTitle() {
    const QString n = m_app.doc.path().isEmpty() ? "Untitled" : QFileInfo(m_app.doc.path()).completeBaseName();
    setWindowTitle(n + "[*] - RotoForge");
    setWindowModified(m_app.doc.isModified());
}
void MainWindow::importFiles(const QStringList& paths) {
    QStringList failed, gaps;
    QSet<QString> seen;
    for (const QString& p : paths) {
        if (p.endsWith(QString(".") + ProjectFile::kExtension)) {
            if (confirmDiscard()) openPath(p);
            return;
        }
        const QStringList seq = VideoReader::findSequence(p);  // several files of one sequence import once
        const QString key = seq.isEmpty() ? p : seq.first();
        if (seen.contains(key)) continue;
        seen.insert(key);
        QString e;
        if (!m_app.importMedia(key, &e)) failed << QFileInfo(p).fileName() + ": " + e;
        else m_app.settings.setValue("importDir", QFileInfo(p).absolutePath());
        if (const QString g = VideoReader::missingImages(seq); e.isEmpty() && !g.isEmpty()) gaps << QFileInfo(key).fileName() + ": " + g;
    }
    if (!gaps.isEmpty()) QMessageBox::warning(this, "Import", "Some images are missing. The clip skips them, so later frames come too early:\n\n" + gaps.join("\n"));
    if (!failed.isEmpty()) QMessageBox::warning(this, "Import", "Some files could not be imported:\n\n" + failed.join("\n"));
}
void MainWindow::openPath(const QString& p) {
    QString e;
    if (!m_app.openProject(p, &e)) QMessageBox::critical(this, "Open project", QFileInfo(p).fileName() + " could not be opened: " + e);
}
void MainWindow::openDialog() {
    if (!confirmDiscard()) return;
    const QString f = QFileDialog::getOpenFileName(this, "Open project", {}, kProjectFilter);
    if (!f.isEmpty()) openPath(f);
}
void MainWindow::rebuildRecent() {
    m_recent->clear();
    for (const QString& p : m_app.recentProjects())
        if (QFile::exists(p)) m_recent->addAction(QFileInfo(p).completeBaseName(), this, [this, p] { if (confirmDiscard()) openPath(p); })->setToolTip(p);
    if (m_recent->isEmpty()) m_recent->addAction("No recent projects")->setEnabled(false);
}
bool MainWindow::save(bool as) {
    QString p = m_app.doc.path();
    if (p.isEmpty() || as) {
        p = QFileDialog::getSaveFileName(this, "Save project", p.isEmpty() ? "Untitled." + QString(ProjectFile::kExtension) : p, kProjectFilter);
        if (p.isEmpty()) return false;
        if (QFileInfo(p).suffix() != ProjectFile::kExtension) p += QString(".") + ProjectFile::kExtension;
    }
    QString e;
    QApplication::setOverrideCursor(Qt::WaitCursor);
    const bool ok = m_app.saveProject(p, &e);
    QApplication::restoreOverrideCursor();
    if (!ok) QMessageBox::critical(this, "Save project", "The project could not be saved: " + e);
    else emit m_app.message("Saved " + QFileInfo(p).fileName(), false);
    return ok;
}
bool MainWindow::confirmDiscard() {
    if (!m_app.doc.isModified()) return true;
    const auto r = QMessageBox::question(this, "Unsaved changes", "Save changes to this project?", QMessageBox::Save | QMessageBox::Discard | QMessageBox::Cancel, QMessageBox::Save);
    return r == QMessageBox::Save ? save(false) : r == QMessageBox::Discard;
}
bool MainWindow::offerRecovery() {
    for (const auto& o : m_app.recovery->orphans()) {
        const QString name = o.originalPath.isEmpty() ? "an unsaved project" : QFileInfo(o.originalPath).completeBaseName();
        QMessageBox b(QMessageBox::Question, "Recover work", QString("RotoForge did not close normally. Recover %1, autosaved %2?").arg(name, o.when), QMessageBox::NoButton, this);
        auto* yes = b.addButton("Recover", QMessageBox::AcceptRole);
        auto* no = b.addButton("Delete", QMessageBox::DestructiveRole);
        b.addButton("Decide later", QMessageBox::RejectRole);
        b.exec();
        if (b.clickedButton() == yes) {
            QString e;
            if (m_app.openProject(o.file, &e, true)) {
                m_app.recovery->saveNow();  // this session's own recovery file exists before the old one goes
                m_app.recovery->waitForSave();
                if (m_app.recovery->isCurrent()) Recovery::discard(o);
                return true;
            } else {
                QMessageBox::critical(this, "Recover work", "The recovery file could not be read: " + e);
            }
            return false;
        }
        if (b.clickedButton() == no) Recovery::discard(o);
    }
    return false;
}
void MainWindow::startExport() {
    if (!m_app.doc.clip()) return emit m_app.message("Import a clip first", false);
    if (m_app.exporter.isRunning()) return emit m_app.message("An export is already running", false);
    ExportDialog d(m_app, this);
    if (d.exec() != QDialog::Accepted) return;
    const ExportSettings s = d.settings();
    m_exportPath = s.path;
    emit m_app.progress("Exporting", 0, s.last - s.first + 1, {});
    m_app.exporter.start(*m_app.doc.clip(), s, m_app.settings.value("hwDecode", true).toBool());
}
void MainWindow::setUpdater(Updater* u) {
    m_updater = u;
    connect(u, &Updater::found, this, [this] {
        if (!std::exchange(m_askedForUpdate, false) && QApplication::activeModalWidget()) return;  // do not interrupt; tomorrow is soon enough
        UpdateDialog d(*m_updater, this);
        if (d.exec() != QDialog::Accepted || d.file.isEmpty()) return;
        update = d.file;
        if (!close()) update.clear();  // the user chose to stay
    });
    // While the dialog is open it shows download errors itself, and nothing is being checked.
    connect(u, &Updater::upToDate, this, [this] { if (std::exchange(m_askedForUpdate, false)) QMessageBox::information(this, "Update", "You have the newest version, " + QCoreApplication::applicationVersion() + "."); });
    connect(u, &Updater::failed, this, [this](QString why) { if (std::exchange(m_askedForUpdate, false)) QMessageBox::information(this, "Update", why); });
    const qint64 now = QDateTime::currentSecsSinceEpoch(), last = m_app.settings.value("lastUpdateCheck").toLongLong();
    if (m_app.settings.value("checkUpdates", true).toBool() && (now - last > 86400 || now < last)) lookForUpdate(false);
}
void MainWindow::lookForUpdate(bool asked) {
    if (!m_updater) return;
    m_askedForUpdate = asked;
    m_app.settings.setValue("lastUpdateCheck", QDateTime::currentSecsSinceEpoch());
    m_updater->check();
}

void MainWindow::closeEvent(QCloseEvent* e) {
    if (m_app.exporter.isRunning() && QMessageBox::question(this, "Export running", "An export is still running. Stop it and quit?") != QMessageBox::Yes) return e->ignore();
    if (!confirmDiscard()) return e->ignore();
    m_app.settings.setValue("geometry", saveGeometry());
    m_app.settings.setValue("state", saveState(kLayoutVersion));
    m_app.settings.setValue("layoutVersion", kLayoutVersion);
    e->accept();
}
}  // namespace roto
