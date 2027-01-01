#pragma once
#include <QAction>
#include <QDialog>
#include "ui/App.h"
#include "ui/ModelStore.h"
#include "ui/Updater.h"
class QComboBox; class QGridLayout; class QProgressBar; class QSpinBox; class QCheckBox; class QLineEdit; class QLabel; class QPushButton; class QKeySequenceEdit;

namespace roto {
class ExportDialog : public QDialog {
    Q_OBJECT
public:
    explicit ExportDialog(App& app, QWidget* parent = nullptr);
    ExportSettings settings() const;
private:
    void sync();
    void load(const ExportSettings& s);
    void accept() override;
    App& m_app;
    QComboBox *m_format, *m_content, *m_bits, *m_range;
    QSpinBox *m_quality, *m_start;
    QCheckBox *m_premult, *m_audio;
    QLineEdit* m_path;
    QLabel *m_note, *m_warn;
    QPushButton *m_bg, *m_go;
    QColor m_background = Qt::black;
};

class PreferencesDialog : public QDialog {
    Q_OBJECT
public:
    PreferencesDialog(App& app, const QList<QAction*>& actions, QWidget* parent = nullptr);
};

// Shows what is new, and downloads it when asked.
class UpdateDialog : public QDialog {
    Q_OBJECT
public:
    explicit UpdateDialog(Updater& updater, QWidget* parent = nullptr);
    QString file;  // the finished download
};

// Lists the AI models that can be downloaded.
class ModelsDialog : public QDialog {
    Q_OBJECT
public:
    ModelsDialog(ModelStore& store, const QString& title, const QString& about, QWidget* parent = nullptr);
    QString added;  // folder of the last model installed
private:
    void fill();
    ModelStore& m_store;
    QGridLayout* m_grid;
    QLabel* m_state;
    QProgressBar* m_bar;
    QPushButton* m_cancel;
};
}  // namespace roto
