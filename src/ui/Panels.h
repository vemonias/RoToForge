// Side panels: media, layers, versions, inspector and performance.
#pragma once
#include <QCheckBox>
#include <QComboBox>
#include <QListWidget>
#include <QProcess>
#include <QProgressBar>
#include <QScrollArea>
#include <QTreeWidget>
#include "ui/App.h"
#include "ui/Widgets.h"

namespace roto {

class MediaPanel : public QWidget {
    Q_OBJECT
public:
    explicit MediaPanel(App& app, QWidget* parent = nullptr);
signals:
    void importWanted();
protected:
    void dragEnterEvent(QDragEnterEvent* e) override;
    void dropEvent(QDropEvent* e) override;
signals:
    void filesDropped(QStringList paths);
private:
    void rebuild();
    void menu(const QPoint& p);
    App& m_app;
    QListWidget* m_list;
};

class LayerTree : public QTreeWidget {
    Q_OBJECT
public:
    using QTreeWidget::QTreeWidget;
signals:
    void rearranged();
protected:
    void dropEvent(QDropEvent* e) override { QTreeWidget::dropEvent(e); emit rearranged(); }
};

class LayersPanel : public QWidget {
    Q_OBJECT
public:
    explicit LayersPanel(App& app, QWidget* parent = nullptr);
    QMenu* buildMenu(QWidget* parent);  // the layer context menu, shared with the viewer
private:
    void rebuild();
    void applyOrder();
    App& m_app;
    LayerTree* m_tree;
    bool m_quiet = false;
};

class VersionsPanel : public QWidget {
    Q_OBJECT
public:
    explicit VersionsPanel(App& app, QWidget* parent = nullptr);
private:
    void rebuild();
    App& m_app;
    QListWidget* m_list;
};

class Inspector : public QScrollArea {
    Q_OBJECT
public:
    explicit Inspector(App& app, QWidget* parent = nullptr);
    TrackMethod method() const;
    PlanarModel model() const;
private:
    void sync();
    void syncMode();
    App& m_app;
    QLabel *m_title, *m_objectInfo, *m_aiInfo, *m_trackInfo;
    Section *m_objectSection, *m_maskSection, *m_edgeSection, *m_splineSection, *m_trackSection, *m_displaySection;
    QWidget* m_advancedMask;
    ValueRow *m_opacity, *m_feather, *m_soft, *m_expand, *m_smooth, *m_refine, *m_detail, *m_temporal, *m_brush, *m_width, *m_pointFeather;
    QComboBox *m_op, *m_parent, *m_link, *m_method, *m_model;
    QCheckBox *m_invert, *m_closed, *m_auto;
    QPushButton* m_color;
    QWidget *m_trackButtons, *m_motionOptions;
    bool m_quiet = false;
};

class PerformancePanel : public QWidget {
    Q_OBJECT
public:
    explicit PerformancePanel(App& app, QWidget* parent = nullptr);
    void setRenderer(const QString& r) { m_renderer = r; }
private:
    void sample();
    App& m_app;
    QLabel* m_text[10];
    QProgressBar *m_cpu, *m_ram, *m_gpu, *m_cache;
    QProcess m_smi;
    bool m_smiWorks = true;
    QString m_renderer;
    double m_lastCpu = 0;
    QElapsedTimer m_clock;
};
}  // namespace roto
