#pragma once
#include <QMainWindow>
#include "ui/App.h"
class QActionGroup; class QComboBox; class QLabel; class QProgressBar; class QPushButton; class QToolBar; class QToolButton;

namespace roto {
class Viewer; class Timeline; class Inspector; class LayersPanel; class PerformancePanel; class Updater;

class MainWindow : public QMainWindow {
    Q_OBJECT
public:
    explicit MainWindow(App& app);
    void importFiles(const QStringList& paths);
    void openPath(const QString& path);
    bool offerRecovery();  // true if a project was recovered
    void setUpdater(Updater* u);  // also looks for a new version, if the last look was a day ago
    QString update;  // downloaded package to install after the window has closed
    Viewer* viewer() const { return m_viewer; }
    Inspector* inspector() const { return m_inspector; }

protected:
    bool eventFilter(QObject* o, QEvent* e) override;
    void closeEvent(QCloseEvent* e) override;

private:
    QAction* action(const QString& id, const QString& text, const QString& icon, const QKeySequence& key, const std::function<void()>& fn);
    void buildActions();
    void buildPanels();
    void buildToolbars();
    void buildStatus();
    void rebuildTools();
    void syncTitle();
    void resetLayout();
    bool save(bool as);
    bool confirmDiscard();
    void openDialog();
    void startExport();
    void rebuildRecent();
    void lookForUpdate(bool asked);

    App& m_app;
    Updater* m_updater = nullptr;
    bool m_askedForUpdate = false;
    QHash<QString, QAction*> m_actions;
    QList<QAction*> m_ordered;
    Viewer* m_viewer;
    Timeline* m_timeline;
    Inspector* m_inspector;
    LayersPanel* m_layers;
    PerformancePanel* m_perf;
    QToolBar* m_tools;
    QList<QAction*> m_simpleTools, m_advancedTools;
    QPushButton *m_simple, *m_advanced, *m_cancel;
    QComboBox *m_view, *m_proxy;
    QToolButton *m_zoom, *m_sign, *m_play;
    QLabel *m_message, *m_cursor, *m_model, *m_busy;
    QProgressBar* m_progress;
    QMenu* m_recent;
    QTimer m_messageTimer;
    QList<QDockWidget*> m_docks;
    QString m_exportPath;
};
}  // namespace roto
