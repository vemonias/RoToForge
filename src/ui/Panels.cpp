#include "ui/Panels.h"
#include <QColorDialog>
#include <QDragEnterEvent>
#include <QFileDialog>
#include <QHeaderView>
#include <QInputDialog>
#include <QMenu>
#include <QMessageBox>
#include <QMimeData>
#include <QProgressBar>
#include <QToolButton>
#include <thread>
#include "ui/SystemUsage.h"

namespace roto {

static QToolButton* tool(const QString& icon, const QString& tip, QWidget* parent = nullptr) {
    auto* b = new QToolButton(parent);
    b->setIcon(theme::icon(icon));
    b->setToolTip(tip);
    b->setIconSize({16, 16});
    return b;
}
static QHBoxLayout* toolRow(std::initializer_list<QWidget*> ws) {
    auto* h = new QHBoxLayout;
    h->setContentsMargins(6, 4, 6, 4);
    h->setSpacing(2);
    for (auto* w : ws) h->addWidget(w);
    h->addStretch();
    return h;
}

// ---- Media -----------------------------------------------------------------------------------------------
MediaPanel::MediaPanel(App& a, QWidget* p) : QWidget(p), m_app(a) {
    setAcceptDrops(true);
    auto* v = new QVBoxLayout(this);
    v->setContentsMargins(0, 0, 0, 0);
    v->setSpacing(0);
    m_list = new QListWidget;
    m_list->setContextMenuPolicy(Qt::CustomContextMenu);
    m_list->setIconSize({18, 18});
    auto* add = tool("plus", "Import media (Ctrl+I)");
    connect(add, &QToolButton::clicked, this, &MediaPanel::importWanted);
    v->addLayout(toolRow({add}));
    v->addWidget(m_list);
    connect(m_list, &QListWidget::currentItemChanged, this, [this](QListWidgetItem* i) { if (i) m_app.doc.setActiveClip(i->data(Qt::UserRole).toString()); });
    connect(m_list, &QListWidget::customContextMenuRequested, this, &MediaPanel::menu);
    connect(&a.doc, &Document::clipsChanged, this, &MediaPanel::rebuild);
    connect(&a.doc, &Document::activeClipChanged, this, &MediaPanel::rebuild);
}
void MediaPanel::rebuild() {
    QSignalBlocker b(m_list);
    m_list->clear();
    for (auto& c : m_app.doc.project().clips) {
        const auto& m = c.media;
        const bool there = QFile::exists(m.path);
        auto* i = new QListWidgetItem(theme::icon("film", there ? theme::dim : theme::bad), QString("%1\n%2 x %3, %4 fps, %5 frames%6").arg(c.name).arg(m.width).arg(m.height).arg(m.fps(), 0, 'g', 5).arg(m.frameCount).arg(there ? "" : " (missing)"));
        i->setData(Qt::UserRole, c.id);
        i->setToolTip(QString("%1\n%2, %3 bit%4").arg(m.path, m.codec).arg(m.bitDepth).arg(m.hasAudio ? ", with audio" : ""));
        m_list->addItem(i);
        if (c.id == m_app.doc.project().activeClip) m_list->setCurrentItem(i);
    }
}
void MediaPanel::menu(const QPoint& p) {
    auto* i = m_list->itemAt(p);
    if (!i) return;
    const QString id = i->data(Qt::UserRole).toString();
    const Clip* c = m_app.doc.clip(id);
    QMenu m(this);
    if (c->media.isSequence)
        m.addAction("Set frame rate...", this, [this, id, c] {
            bool ok;
            const double f = QInputDialog::getDouble(this, "Frame rate", "Frames per second", c->media.fps(), 1, 240, 3, &ok);
            if (!ok) return;
            const double ntsc = f * 1001 / 1000;  // 23.976 means 24000/1001
            if (std::abs(f - std::round(f)) > 0.001 && std::abs(ntsc - std::round(ntsc)) < 0.01) m_app.doc.setSequenceFps(id, int(std::round(ntsc)) * 1000, 1001);
            else m_app.doc.setSequenceFps(id, int(std::round(f * 1000)), 1000);
        });
    m.addAction("Check for a new render", this, [this, c] {
        try {
            m_app.replaceMedia(c->id, VideoReader(c->media, false).info());
        } catch (const std::exception& e) {
            QMessageBox::warning(this, "Check for a new render", e.what());
        }
    });
    m.addAction("Relink or replace media...", this, [this, id, c] {
        const QString f = QFileDialog::getOpenFileName(this, "Relink " + c->name);
        if (f.isEmpty()) return;
        try {
            MediaInfo info = VideoReader(f, false).info();
            if (info.size() != c->media.size()) {  // an older project may hold this clip unrotated
                info.rotation = c->media.rotation;
                info = VideoReader(info, false).info();
            }
            if (info.size() != c->media.size()) throw std::runtime_error("The new file has different dimensions, so existing masks would not fit.");
            m_app.replaceMedia(id, info);
        } catch (const std::exception& e) {
            QMessageBox::warning(this, "Relink", e.what());
        }
    });
    m.addSeparator();
    m.addAction(theme::icon("trash"), "Remove from project", this, [this, id, c] {
        if (!c->layers.isEmpty() && QMessageBox::question(this, "Remove clip", QString("Remove \"%1\" and its %2 mask layers? This cannot be undone.").arg(c->name).arg(c->layers.size())) != QMessageBox::Yes) return;
        m_app.cancelTracking();
        m_app.doc.removeClip(id);
    });
    m.exec(m_list->mapToGlobal(p));
}
void MediaPanel::dragEnterEvent(QDragEnterEvent* e) { if (e->mimeData()->hasUrls()) e->acceptProposedAction(); }
void MediaPanel::dropEvent(QDropEvent* e) {
    QStringList l;
    for (auto& u : e->mimeData()->urls()) if (u.isLocalFile()) l << u.toLocalFile();
    emit filesDropped(l);
}

// ---- Layers -------------------------------------------------------------------------------------------------
LayersPanel::LayersPanel(App& a, QWidget* p) : QWidget(p), m_app(a) {
    auto* v = new QVBoxLayout(this);
    v->setContentsMargins(0, 0, 0, 0);
    v->setSpacing(0);
    auto *obj = tool("object", "New object"), *grp = tool("folder", "New group"), *dup = tool("copy", "Duplicate (Ctrl+D)"), *del = tool("trash", "Delete");
    connect(obj, &QToolButton::clicked, &a, &App::addObject);
    connect(grp, &QToolButton::clicked, &a, &App::addGroup);
    connect(dup, &QToolButton::clicked, &a, &App::duplicateLayer);
    connect(del, &QToolButton::clicked, &a, [&a] { a.selectedPoints.clear(); a.deleteSelected(); });
    v->addLayout(toolRow({obj, grp, dup, del}));
    m_tree = new LayerTree;
    m_tree->setColumnCount(4);
    m_tree->setHeaderHidden(true);
    m_tree->setIndentation(14);
    m_tree->header()->setStretchLastSection(false);
    m_tree->header()->setSectionResizeMode(0, QHeaderView::Stretch);
    for (int i : {1, 2, 3}) m_tree->header()->setSectionResizeMode(i, QHeaderView::Fixed), m_tree->setColumnWidth(i, i == 1 ? 62 : 26);
    m_tree->setDragDropMode(QAbstractItemView::InternalMove);
    m_tree->setEditTriggers(QAbstractItemView::EditKeyPressed);
    m_tree->setContextMenuPolicy(Qt::CustomContextMenu);
    v->addWidget(m_tree);
    connect(m_tree, &QTreeWidget::currentItemChanged, this, [this](QTreeWidgetItem* i) { if (i && !m_quiet) m_app.select(i->data(0, Qt::UserRole).toString()); });
    connect(m_tree, &QTreeWidget::itemClicked, this, [this](QTreeWidgetItem* i, int col) {
        const QString id = i->data(0, Qt::UserRole).toString();
        if (col == 2) m_app.doc.edit("Visibility", [&](Clip& c) { c.layer(id)->visible ^= true; });
        if (col == 3) m_app.doc.edit("Lock", [&](Clip& c) { c.layer(id)->locked ^= true; });
    });
    connect(m_tree, &QTreeWidget::itemDoubleClicked, this, [this](QTreeWidgetItem* i, int col) { if (col == 0) m_tree->editItem(i, 0); });
    connect(m_tree, &QTreeWidget::itemChanged, this, [this](QTreeWidgetItem* i, int col) {
        if (m_quiet || col != 0) return;
        const QString id = i->data(0, Qt::UserRole).toString(), name = i->text(0).trimmed();
        // Deferred: the edit rebuilds this tree, which must not happen inside its own signal.
        QMetaObject::invokeMethod(this, [this, id, name] {
            const Layer* l = m_app.doc.layer(id);
            if (!l) return;
            if (name.isEmpty() || name == l->name) return rebuild();
            m_app.doc.edit("Rename", [&](Clip& c) { c.layer(id)->name = name; });
        }, Qt::QueuedConnection);
    });
    connect(m_tree, &LayerTree::rearranged, this, &LayersPanel::applyOrder, Qt::QueuedConnection);
    connect(m_tree, &QTreeWidget::customContextMenuRequested, this, [this](const QPoint& p) {
        std::unique_ptr<QMenu> m(buildMenu(this));
        m->exec(m_tree->mapToGlobal(p));
    });
    connect(&a.doc, &Document::layersChanged, this, &LayersPanel::rebuild);
    connect(&a, &App::selectionChanged, this, &LayersPanel::rebuild);
}
void LayersPanel::rebuild() {
    if (m_app.doc.inGesture()) return;  // shape drags do not change the list
    m_quiet = true;
    QSet<QString> closed;
    for (QTreeWidgetItemIterator it(m_tree); *it; ++it)
        if ((*it)->childCount() && !(*it)->isExpanded()) closed.insert((*it)->data(0, Qt::UserRole).toString());
    m_tree->clear();
    if (auto* c = m_app.doc.clip()) {
        std::function<void(const QString&, QTreeWidgetItem*, int)> add = [&](const QString& parent, QTreeWidgetItem* at, int depth) {
            for (int i = c->layers.size() - 1; i >= 0 && depth < 32; --i) {
                const Layer& l = c->layers[i];
                if (l.parentId != parent) continue;
                auto* t = at ? new QTreeWidgetItem(at) : new QTreeWidgetItem(m_tree);
                t->setText(0, l.name);
                t->setIcon(0, theme::icon(l.kind == LayerKind::Group ? "folder" : l.kind == LayerKind::Object ? "object" : "spline", l.kind == LayerKind::Group ? theme::dim : l.color));
                t->setText(1, l.invert ? QString(blendOpName(l.op)) + " ¬" : blendOpName(l.op));
                t->setForeground(1, theme::dim);
                t->setIcon(2, theme::icon(l.visible ? "eye" : "eyeoff", l.visible ? theme::text : theme::dim));
                t->setIcon(3, theme::icon(l.locked ? "lock" : "unlock", l.locked ? theme::warn : theme::line));
                t->setToolTip(2, "Show or hide");
                t->setToolTip(3, "Lock or unlock");
                t->setData(0, Qt::UserRole, l.id);
                Qt::ItemFlags f = Qt::ItemIsSelectable | Qt::ItemIsEnabled | Qt::ItemIsEditable | Qt::ItemIsDragEnabled;
                if (l.kind == LayerKind::Group) f |= Qt::ItemIsDropEnabled;
                t->setFlags(f);
                if (!l.visible) t->setForeground(0, theme::dim);
                if (l.id == m_app.selected()) m_tree->setCurrentItem(t);
                if (l.kind == LayerKind::Group) {
                    add(l.id, t, depth + 1);
                    t->setExpanded(!closed.contains(l.id));
                }
            }
        };
        add({}, nullptr, 0);
    }
    m_quiet = false;
}
void LayersPanel::applyOrder() {
    QVector<std::pair<QString, QString>> order;  // id, parent; top first
    std::function<void(QTreeWidgetItem*, const QString&)> walk = [&](QTreeWidgetItem* p, const QString& pid) {
        const int n = p ? p->childCount() : m_tree->topLevelItemCount();
        for (int i = 0; i < n; ++i) {
            auto* t = p ? p->child(i) : m_tree->topLevelItem(i);
            const QString id = t->data(0, Qt::UserRole).toString();
            order.push_back({id, pid});
            walk(t, id);
        }
    };
    walk(nullptr, {});
    if (!m_app.doc.clip() || order.size() != m_app.doc.clip()->layers.size()) return rebuild();
    m_app.doc.edit("Rearrange layers", [&](Clip& c) {
        QVector<Layer> out;
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            Layer l = *c.layer(it->first);
            l.parentId = it->second;
            out.push_back(l);
        }
        c.layers = out;
        for (auto& l : c.layers)
            if (!l.linkId.isEmpty() && (dependsOn(c.layers, l.linkId, l.id))) l.linkId.clear();  // the move closed a loop
    });
}
QMenu* LayersPanel::buildMenu(QWidget* parent) {
    auto* m = new QMenu(parent);
    App& a = m_app;
    const Layer* l = a.selectedLayer();
    if (l) {
        if (l->kind == LayerKind::Object) {
            m->addAction(theme::icon("trackboth"), "Track both ways", &a, [&a] { a.trackObjects(true, true); });
            m->addAction(theme::icon("spline"), "Convert this frame to splines", &a, &App::convertToSpline);
            m->addAction("Clear selection on this frame", &a, &App::clearPromptsOnFrame)->setEnabled(l->prompts.contains(a.frame()));
            m->addAction("Clear object", &a, &App::clearObject);
        } else if (l->kind == LayerKind::Spline) {
            m->addAction(theme::icon("key"), "Set keyframe", &a, &App::setKey);
            m->addAction("Remove keyframe", &a, &App::removeKey)->setEnabled(l->spline.keyFrames().contains(a.frame()));
            m->addAction("Clear tracking", &a, &App::clearTrack)->setEnabled(!l->track.isEmpty());
        }
        m->addSeparator();
        QMenu* op = m->addMenu("Operation");
        for (int i = 0; i < 4; ++i) {
            auto* x = op->addAction(blendOpName(BlendOp(i)), &a, [&a, i] { a.editLayer("Operation", [i](Layer& y) { y.op = BlendOp(i); }); });
            x->setCheckable(true);
            x->setChecked(int(l->op) == i);
        }
        auto* inv = m->addAction("Invert", &a, [&a] { a.editLayer("Invert", [](Layer& y) { y.invert ^= true; }); });
        inv->setCheckable(true);
        inv->setChecked(l->invert);
        m->addSeparator();
        m->addAction("Group", &a, &App::addGroup);
        m->addAction(theme::icon("copy"), "Duplicate", &a, &App::duplicateLayer);
        m->addAction("Copy", &a, &App::copyLayer);
    }
    m->addAction("Paste", &a, &App::pasteLayer);
    if (l) m->addAction(theme::icon("trash"), "Delete", &a, [&a] { a.selectedPoints.clear(); a.deleteSelected(); });
    return m;
}

// ---- Versions ------------------------------------------------------------------------------------------------
VersionsPanel::VersionsPanel(App& a, QWidget* p) : QWidget(p), m_app(a) {
    auto* v = new QVBoxLayout(this);
    v->setContentsMargins(0, 0, 0, 0);
    v->setSpacing(0);
    auto *add = tool("plus", "Save all masks of this clip as a version"), *del = tool("trash", "Delete version");
    v->addLayout(toolRow({add, del}));
    m_list = new QListWidget;
    v->addWidget(m_list);
    v->addWidget(dimLabel("  Double-click a version to restore it"));
    connect(add, &QToolButton::clicked, this, [this] {
        auto* c = m_app.doc.clip();
        if (!c) return;
        bool ok;
        const QString n = QInputDialog::getText(this, "Save version", "Name", QLineEdit::Normal, QString("Version %1").arg(c->versions.size() + 1), &ok);
        if (ok && !n.trimmed().isEmpty()) m_app.doc.saveVersion(n.trimmed());
    });
    connect(del, &QToolButton::clicked, this, [this] {
        const int i = m_list->currentRow();
        if (i >= 0 && QMessageBox::question(this, "Delete version", "Delete \"" + m_app.doc.clip()->versions[i].name + "\"? This cannot be undone.") == QMessageBox::Yes) m_app.doc.deleteVersion(i);
    });
    connect(m_list, &QListWidget::itemDoubleClicked, this, [this] { m_app.doc.restoreVersion(m_list->currentRow()); });
    connect(&a.doc, &Document::versionsChanged, this, &VersionsPanel::rebuild);
}
void VersionsPanel::rebuild() {
    m_list->clear();
    if (auto* c = m_app.doc.clip())
        for (auto& v : c->versions) m_list->addItem(QString("%1\n%2, %3 layers").arg(v.name, v.when).arg(v.layers.size()));
}

// ---- Inspector -------------------------------------------------------------------------------------------------
Inspector::Inspector(App& a, QWidget* p) : QScrollArea(p), m_app(a) {
    setWidgetResizable(true);
    setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    setMinimumWidth(290);
    auto* w = new QWidget;
    auto* v = new QVBoxLayout(w);
    v->setContentsMargins(0, 0, 0, 0);
    v->setSpacing(0);
    setWidget(w);
    m_title = new QLabel;
    m_title->setContentsMargins(12, 12, 12, 12);
    QFont f = font();
    f.setPixelSize(14);
    f.setWeight(QFont::DemiBold);
    m_title->setFont(f);
    v->addWidget(m_title);

    auto section = [&](const QString& t) { auto* s = new Section(t); v->addWidget(s); return s; };
    auto bind = [this](ValueRow* r, const QString& name, double Layer::* field, double k = 1) {
        connect(r, &ValueRow::valueEdited, this, [this, name, field, k](double x) { m_app.editLayer(name, [&](Layer& l) { l.*field = x * k; }, name); });
    };
    auto button = [this](const QString& icon, const QString& text, const QString& tip, auto fn) {
        auto* b = new QPushButton(theme::icon(icon), text);
        b->setToolTip(tip);
        connect(b, &QPushButton::clicked, this, fn);
        return b;
    };

    m_objectSection = section("Object");
    m_aiInfo = dimLabel({});
    m_objectInfo = dimLabel({});
    m_brush = new ValueRow("Brush size", 1, 300, 0, 24, " px");
    connect(m_brush, &ValueRow::valueEdited, this, [this](double x) { m_app.brushRadius = x; emit m_app.viewChanged(); });
    m_auto = new QCheckBox("Update nearby frames after a correction");
    connect(m_auto, &QCheckBox::toggled, this, [this](bool on) { if (!m_quiet) m_app.autoUpdate = on, m_app.settings.setValue("autoUpdate", on); });
    auto* conv = button("spline", "Convert frame to splines", "Turn this frame's mask into editable Bezier shapes", [this] { m_app.convertToSpline(); });
    for (QWidget* x : {static_cast<QWidget*>(m_aiInfo), static_cast<QWidget*>(m_objectInfo), static_cast<QWidget*>(m_brush), static_cast<QWidget*>(m_auto), static_cast<QWidget*>(conv)}) m_objectSection->body->addWidget(x);

    m_trackSection = section("Tracking");
    m_motionOptions = new QWidget;
    auto* mo = new QVBoxLayout(m_motionOptions);
    mo->setContentsMargins(0, 0, 0, 0);
    m_method = new QComboBox;
    m_method->addItems({"Planar surface", "Tracker points", "Shape (optical flow)"});
    m_method->setToolTip("Planar: one motion for the texture inside the shape\nTracker points: follows points you place with the tracker tool\nShape: every control point follows the picture, one keyframe per frame");
    m_model = new QComboBox;
    m_model->addItems({"Position", "Position, scale, rotation", "Affine", "Perspective"});
    m_model->setCurrentIndex(3);
    connect(m_method, &QComboBox::currentIndexChanged, this, [this](int i) { m_model->setEnabled(i == 0); });
    mo->addWidget(labelled("Follow", m_method));
    mo->addWidget(labelled("Motion", m_model));
    m_trackSection->body->addWidget(m_motionOptions);
    m_trackButtons = new QWidget;
    auto* tb = new QHBoxLayout(m_trackButtons);
    tb->setContentsMargins(0, 0, 0, 0);
    tb->setSpacing(4);
    auto go = [this](int dir, bool one) {
        auto* c = m_app.doc.clip();
        if (!c) return;
        const Layer* l = m_app.selectedLayer();
        if (m_app.mode() == Mode::Simple || (l && l->kind == LayerKind::Object)) return m_app.trackObjects(dir >= 0, dir <= 0);
        if (dir == 0) return m_app.trackMotionBothWays(method(), model());
        m_app.trackMotion(method(), model(), one ? m_app.frame() + dir : dir > 0 ? c->outFrame : c->inFrame);
    };
    tb->addWidget(button("trackback", "", "Track backward (Shift+T)", [go] { go(-1, false); }));
    auto* both = button("trackboth", "Track", "Track forward and backward (T)", [go] { go(0, false); });
    both->setProperty("primary", true);
    tb->addWidget(both, 1);
    tb->addWidget(button("trackfwd", "", "Track forward (Ctrl+T)", [go] { go(1, false); }));
    tb->addWidget(button("stop", "", "Stop tracking (Esc)", [this] { m_app.cancelTracking(); }));
    m_trackSection->body->addWidget(m_trackButtons);
    m_trackInfo = dimLabel({});
    m_trackSection->body->addWidget(m_trackInfo);
    auto* tr = new QHBoxLayout;
    tr->addWidget(button("onion", "Smooth", "Smooth out jitter in the tracked motion", [this] { m_app.smoothMotion(1.5); }));
    tr->addWidget(button("trash", "Clear", "Remove the tracked motion", [this] { m_app.clearTrack(); }));
    mo->addLayout(tr);

    m_maskSection = section("Mask");
    m_advancedMask = new QWidget;
    auto* am = new QVBoxLayout(m_advancedMask);
    am->setContentsMargins(0, 0, 0, 0);
    m_op = new QComboBox;
    for (int i = 0; i < 4; ++i) m_op->addItem(blendOpName(BlendOp(i)));
    connect(m_op, &QComboBox::activated, this, [this](int i) { m_app.editLayer("Operation", [i](Layer& l) { l.op = BlendOp(i); }); });
    m_parent = new QComboBox;
    m_link = new QComboBox;
    connect(m_parent, &QComboBox::activated, this, [this](int i) { m_app.editLayer("Set parent", [id = m_parent->itemData(i).toString()](Layer& l) { l.parentId = id; }); });
    connect(m_link, &QComboBox::activated, this, [this](int i) { m_app.editLayer("Link motion", [id = m_link->itemData(i).toString()](Layer& l) { l.linkId = id; }); });
    am->addWidget(labelled("Operation", m_op));
    am->addWidget(labelled("Group", m_parent));
    am->addWidget(labelled("Motion from", m_link));
    m_maskSection->body->addWidget(m_advancedMask);
    m_opacity = new ValueRow("Opacity", 0, 100, 0, 100, " %");
    bind(m_opacity, "Opacity", &Layer::opacity, 0.01);
    m_invert = new QCheckBox("Invert");
    connect(m_invert, &QCheckBox::clicked, this, [this](bool on) { m_app.editLayer("Invert", [on](Layer& l) { l.invert = on; }); });
    m_color = new QPushButton;
    connect(m_color, &QPushButton::clicked, this, [this] {
        const Layer* l = m_app.selectedLayer();
        if (!l) return;
        const QColor c = QColorDialog::getColor(l->color, this, "Overlay colour");
        if (c.isValid()) m_app.editLayer("Overlay colour", [c](Layer& x) { x.color = c; });
    });
    m_maskSection->body->addWidget(m_opacity);
    m_maskSection->body->addWidget(labelled("Overlay", m_color));
    m_maskSection->body->addWidget(m_invert);

    m_edgeSection = section("Edge refinement");
    m_refine = new ValueRow("Snap to edges", 0, 40, 1, 6, " px");
    m_refine->setToolTip("Pulls an object's mask onto real edges in the picture. 0 turns it off.");
    m_detail = new ValueRow("Fine detail", 0, 100, 0, 50, " %");
    m_detail->setToolTip("Higher keeps hair and thin structures, lower ignores texture");
    m_temporal = new ValueRow("Steadiness", 0, 100, 0, 30, " %");
    m_temporal->setToolTip("Reduces flicker between frames");
    m_feather = new ValueRow("Feather", 0, 200, 1, 0, " px");
    m_soft = new ValueRow("Softness", 0, 40, 1, 0, " px");
    m_expand = new ValueRow("Grow / shrink", -60, 60, 1, 0, " px");
    m_smooth = new ValueRow("Smooth", 0, 40, 1, 0, " px");
    bind(m_refine, "Snap to edges", &Layer::refineRadius);
    bind(m_detail, "Fine detail", &Layer::refineDetail, 0.01);
    bind(m_temporal, "Steadiness", &Layer::temporalSmooth, 0.01);
    bind(m_feather, "Feather", &Layer::feather);
    bind(m_soft, "Softness", &Layer::softness);
    bind(m_expand, "Grow or shrink", &Layer::expand);
    bind(m_smooth, "Smooth", &Layer::smooth);
    for (auto* r : {m_refine, m_detail, m_temporal, m_feather, m_soft, m_expand, m_smooth}) m_edgeSection->body->addWidget(r);

    m_splineSection = section("Spline");
    m_closed = new QCheckBox("Closed shape");
    connect(m_closed, &QCheckBox::clicked, this, [this](bool on) { m_app.editLayer("Close shape", [on](Layer& l) { l.spline.closed = on; }); });
    m_width = new ValueRow("Stroke width", 1, 200, 1, 12, " px");
    connect(m_width, &ValueRow::valueEdited, this, [this](double x) { m_app.editLayer("Stroke width", [x](Layer& l) { l.spline.strokeWidth = x; }, "width"); });
    m_pointFeather = new ValueRow("Point feather", 0, 200, 1, 0, " px");
    connect(m_pointFeather, &ValueRow::valueEdited, this, [this](double x) { m_app.setPointFeather(x); });
    auto* autokey = new QCheckBox("Auto-key: edits set a keyframe");
    autokey->setChecked(a.autoKey);
    autokey->setToolTip("When off, editing a frame without a keyframe moves the whole animation");
    connect(autokey, &QCheckBox::toggled, this, [this](bool on) { m_app.autoKey = on; });
    auto* kr = new QHBoxLayout;
    kr->addWidget(button("key", "Set key", "Key every point on this frame (K)", [this] { m_app.setKey(); }));
    kr->addWidget(button("minus", "Remove key", "Remove this frame's keyframe", [this] { m_app.removeKey(); }));
    for (QWidget* x : {static_cast<QWidget*>(m_closed), static_cast<QWidget*>(m_width), static_cast<QWidget*>(m_pointFeather), static_cast<QWidget*>(autokey)}) m_splineSection->body->addWidget(x);
    m_splineSection->body->addLayout(kr);

    m_displaySection = section("Display");
    auto view = [this](ValueRow* r, double ViewState::* f, double k = 1) {
        m_displaySection->body->addWidget(r);
        connect(r, &ValueRow::valueEdited, this, [this, f, k](double x) { m_app.view.*f = x * k; m_app.viewEdited(); });
    };
    view(new ValueRow("Overlay", 0, 100, 0, 50, " %"), &ViewState::overlayOpacity, 0.01);
    view(new ValueRow("Exposure", -6, 6, 2, 0, " EV"), &ViewState::exposure);
    view(new ValueRow("Gamma", 0.2, 4, 2, 1), &ViewState::gamma);
    auto* bg = new QPushButton;
    auto paint = [bg, this] { bg->setStyleSheet(QString("background:%1; min-height: 12px;").arg(m_app.view.background.name())); };
    paint();
    connect(bg, &QPushButton::clicked, this, [this, paint] {
        const QColor c = QColorDialog::getColor(m_app.view.background, this, "Background colour");
        if (c.isValid()) m_app.view.background = c, paint(), m_app.viewEdited();
    });
    m_displaySection->body->addWidget(labelled("Background", bg));
    auto flag = [this](const QString& t, bool ViewState::* f) {
        auto* c = new QCheckBox(t);
        c->setChecked(m_app.view.*f);
        connect(c, &QCheckBox::toggled, this, [this, f](bool on) { m_app.view.*f = on; m_app.viewEdited(); });
        connect(&m_app, &App::viewChanged, c, [this, c, f] { QSignalBlocker b(c); c->setChecked(m_app.view.*f); });
        m_displaySection->body->addWidget(c);
    };
    flag("Shapes and outlines", &ViewState::showShapes);
    flag("Tracker points and paths", &ViewState::showTrackers);
    flag("Onion skin", &ViewState::onion);
    auto* of = new ValueRow("Onion frames", 1, 10, 0, 2);
    connect(of, &ValueRow::valueEdited, this, [this](double x) { m_app.view.onionFrames = int(x); m_app.viewEdited(); });
    m_displaySection->body->addWidget(of);
    v->addStretch();

    connect(&a, &App::selectionChanged, this, &Inspector::sync);
    connect(&a, &App::modeChanged, this, &Inspector::syncMode);
    connect(&a, &App::suspectsChanged, this, &Inspector::sync);
    connect(&a, &App::frameChanged, this, &Inspector::sync);
    connect(&a, &App::viewChanged, this, [this] { m_brush->setValue(m_app.brushRadius); });
    connect(&a.doc, &Document::layersChanged, this, &Inspector::sync);
    connect(&a.doc, &Document::frameDataChanged, this, &Inspector::sync);
    auto info = [this](QString n, QString d, QString err) {
        if (!err.isEmpty()) m_aiInfo->setText(QString("%1. The selected model failed to load: %2").arg(n, err));
        else if (findModels(m_app.modelRoots()).isEmpty()) m_aiInfo->setText(n + ". Get a SAM 2 model in Preferences, AI, for real object recognition.");
        else m_aiInfo->setText(QString("%1 on %2").arg(n, d));
        const QString why = m_app.ai.problem();
        m_aiInfo->setToolTip(why);
        if (!why.isEmpty() && m_app.aiOptions(false).provider != "Auto") m_aiInfo->setText(m_aiInfo->text() + ". " + why.trimmed());
    };
    connect(&a.ai, &AiEngine::modelChanged, this, info);
    if (!a.ai.backendName().isEmpty()) info(a.ai.backendName(), a.ai.device(), {});  // it may have loaded already
    syncMode();
}
TrackMethod Inspector::method() const { return std::array{TrackMethod::Planar, TrackMethod::Points, TrackMethod::Shape}[m_method->currentIndex()]; }
PlanarModel Inspector::model() const { return PlanarModel(m_model->currentIndex()); }

void Inspector::syncMode() { sync(); }
void Inspector::sync() {
    if (m_app.playing()) return;
    const Layer* l = m_app.selectedLayer();
    const bool adv = m_app.mode() == Mode::Advanced, obj = l && l->kind == LayerKind::Object, spl = l && l->kind == LayerKind::Spline;
    m_objectSection->setVisible(!adv || obj);
    m_trackSection->setVisible(!adv || l);
    m_motionOptions->setVisible(adv && l && !obj);
    m_maskSection->setVisible(l);
    m_edgeSection->setVisible(l);
    m_splineSection->setVisible(spl);
    m_advancedMask->setVisible(adv);
    for (auto* r : {m_refine, m_detail, m_temporal}) r->setVisible(obj);
    m_title->setText(l ? l->name : m_app.doc.clip() ? (adv ? "No layer selected" : "Click an object to select it") : "No clip open");
    m_quiet = true;
    m_auto->setChecked(m_app.autoUpdate);
    m_quiet = false;
    if (!l) return m_objectInfo->setText("Click what you want to keep. Hold Alt to click what should be left out."), m_trackInfo->setText({});
    for (auto* s : {m_maskSection, m_edgeSection, m_splineSection}) s->setEnabled(!l->locked);
    const int total = m_app.doc.clip()->outFrame - m_app.doc.clip()->inFrame + 1;
    if (obj) {
        int done = 0;
        for (int f : l->masks.keys()) done += f >= m_app.doc.clip()->inFrame && f <= m_app.doc.clip()->outFrame;
        m_objectInfo->setText(l->prompts.isEmpty() ? "Click what you want to keep. Hold Alt to click what should be left out."
                                                   : QString("Selected on %1 frame%2").arg(l->prompts.size()).arg(l->prompts.size() == 1 ? "" : "s"));
        const auto check = m_app.suspects(l->id).size();
        m_trackInfo->setText(QString("%1 of %2 frames have a mask%3%4").arg(done).arg(total).arg(l->stale.isEmpty() ? "" : QString(", %1 awaiting an update").arg(l->stale.size()),
                                                                                                 check ? QString(", %1 to check").arg(check) : ""));
    } else {
        m_trackInfo->setText(l->track.isEmpty() ? QString() : QString("Tracked from frame %1 to %2").arg(l->track.firstKey()).arg(l->track.lastKey()));
    }
    m_opacity->setValue(l->opacity * 100);
    m_feather->setValue(l->feather);
    m_soft->setValue(l->softness);
    m_expand->setValue(l->expand);
    m_smooth->setValue(l->smooth);
    m_refine->setValue(l->refineRadius);
    m_detail->setValue(l->refineDetail * 100);
    m_temporal->setValue(l->temporalSmooth * 100);
    m_width->setValue(l->spline.strokeWidth);
    m_width->setVisible(spl && !l->spline.closed);
    const auto& sel = m_app.selectedPoints;
    m_pointFeather->setEnabled(spl && !sel.isEmpty());
    m_pointFeather->setToolTip(sel.isEmpty() ? "Select one or more points to soften the edge near them" : "Softens the edge near the selected points, blending to the next ones");
    double pf = 0;
    if (spl)
        for (int i : sel)
            if (i < l->spline.points.size()) pf = std::max(pf, l->spline.points[i].at(m_app.frame()).feather);
    m_pointFeather->setValue(pf);
    m_closed->setChecked(l->spline.closed);
    m_invert->setChecked(l->invert);
    m_op->setCurrentIndex(int(l->op));
    m_color->setStyleSheet(QString("background:%1; min-height: 12px;").arg(l->color.name()));
    const auto& ls = m_app.doc.clip()->layers;
    auto fill = [&](QComboBox* c, const QString& cur, bool groups) {
        c->clear();
        c->addItem("None", QString());
        for (auto& x : ls) {
            if (x.id == l->id || (groups && x.kind != LayerKind::Group) || (!groups && x.kind == LayerKind::Object) || dependsOn(ls, x.id, l->id)) continue;
            c->addItem(x.name, x.id);
        }
        c->setCurrentIndex(std::max(0, c->findData(cur)));
    };
    if (adv && !m_parent->view()->isVisible() && !m_link->view()->isVisible()) fill(m_parent, l->parentId, true), fill(m_link, l->linkId, false);
}

// ---- Performance ---------------------------------------------------------------------------------------------------
PerformancePanel::PerformancePanel(App& a, QWidget* p) : QWidget(p), m_app(a) {
    auto* v = new QVBoxLayout(this);
    v->setContentsMargins(12, 10, 12, 10);
    auto bar = [&](const QString& n) { auto* b = new QProgressBar; b->setRange(0, 100); v->addWidget(labelled(n, b)); return b; };
    m_cpu = bar("CPU");
    m_ram = bar("Memory");
    m_gpu = bar("GPU");
    m_cache = bar("Frame cache");
    int i = 0;
    for (const char* n : {"Playback", "Decode", "Decoder", "Matte", "AI frame", "AI device", "AI cache", "Matte cache", "Display"}) v->addWidget(labelled(n, m_text[i++] = dimLabel("-")));
    v->addStretch();
    connect(&m_smi, &QProcess::finished, this, [this](int code) {
        const auto f = QString::fromUtf8(m_smi.readAllStandardOutput()).trimmed().split('\n').first().split(',');
        m_smiWorks = code == 0 && f.size() >= 3;
        if (!m_smiWorks) return;
        m_gpu->setValue(f[0].trimmed().toInt());
        m_gpu->setFormat(QString("%1%, %2 / %3 GB").arg(f[0].trimmed()).arg(f[1].toDouble() / 1024, 0, 'f', 1).arg(f[2].toDouble() / 1024, 0, 'f', 0));
    });
    connect(&m_smi, &QProcess::errorOccurred, this, [this] { m_smiWorks = false; });
    m_gpu->setValue(0);
    m_gpu->setFormat("No readings");
    m_gpu->setToolTip("Live readings need an NVIDIA driver (nvidia-smi)");
    m_clock.start();
    auto* t = new QTimer(this);
    connect(t, &QTimer::timeout, this, &PerformancePanel::sample);
    t->start(1000);
}
void PerformancePanel::sample() {
    if (!isVisible()) return;
    const double cpu = processCpuSeconds(), dt = m_clock.restart() / 1000.0;
    const double use = (cpu - m_lastCpu) / std::max(0.01, dt) / std::max(1u, std::thread::hardware_concurrency()) * 100;
    m_lastCpu = cpu;
    m_cpu->setValue(std::clamp(int(use), 0, 100));
    const MemoryUse mem = memoryUse();
    m_ram->setValue(mem.total ? int(mem.process * 100 / mem.total) : 0);
    m_ram->setFormat(QString("%1 / %2 GB").arg(mem.process / 1e9, 0, 'f', 1).arg(mem.total / 1e9, 0, 'f', 0));
    const auto& c = m_app.frames.cache();
    m_cache->setValue(int(c.bytes() * 100 / std::max<size_t>(1, c.budget())));
    m_cache->setFormat(QString("%1 / %2 MB").arg(c.bytes() >> 20).arg(c.budget() >> 20));
    auto ms = [](double x) { return x > 0 ? QString("%1 ms").arg(x, 0, 'f', 1) : QString("-"); };
    m_text[0]->setText(m_app.playing() ? QString("%1 frames/s").arg(m_app.shownFps(), 0, 'f', 1) : "Stopped");
    m_text[1]->setText(ms(m_app.frames.decodeMs()));
    m_text[2]->setText(m_app.frames.decoderName().isEmpty() ? "-" : m_app.frames.decoderName());
    m_text[3]->setText(ms(m_app.matteMs()));
    m_text[4]->setText(ms(m_app.ai.frameMs()));
    m_text[5]->setText(m_app.ai.device());
    m_text[6]->setText(QString("%1 MB").arg(m_app.ai.cacheBytes() >> 20));
    m_text[7]->setText(QString("%1 MB").arg(m_app.matteBytes() >> 20));
    m_text[8]->setText(m_renderer);
    if (m_smiWorks && m_smi.state() == QProcess::NotRunning) m_smi.start("nvidia-smi", {"--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"});
}
}  // namespace roto
