#pragma once
#include <QAction>
#include <QDialog>
#include "ui/App.h"
class QComboBox; class QSpinBox; class QCheckBox; class QLineEdit; class QLabel; class QPushButton; class QKeySequenceEdit;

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
}  // namespace roto
