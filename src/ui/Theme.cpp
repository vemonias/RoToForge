#include "ui/Theme.h"
#include <QHash>
#include <QPainter>
#include <QPalette>
#include <QPixmap>
#include <QStyleFactory>
#include <QSvgRenderer>

namespace roto::theme {

static const QHash<QString, QString>& paths() {  // 24x24, stroked
    static const QHash<QString, QString> p = {
        {"select", "<path d='M5 3l14 8-6 2-3 6z'/>"},
        {"hand", "<path d='M8 12V5.5a1.5 1.5 0 013 0V11V4a1.5 1.5 0 013 0v7V5.5a1.5 1.5 0 013 0V14c0 4-2 7-6 7-3 0-4.500-1.500-6-4l-2-3.500c-.6-1.100.9-2.300 2-1.300z'/>"},
        {"pen", "<path d='M12 3l5 9-3 7h-4l-3-7zM12 3v9M9 21h6'/><circle cx='12' cy='13' r='1.200'/>"},
        {"rect", "<rect x='4' y='6' width='16' height='12' rx='1'/>"},
        {"ellipse", "<ellipse cx='12' cy='12' rx='9' ry='7'/>"},
        {"transform", "<rect x='6' y='6' width='12' height='12'/><path d='M4 4h4v4H4zM16 4h4v4h-4zM4 16h4v4H4zM16 16h4v4h-4z'/>"},
        {"tracker", "<circle cx='12' cy='12' r='5'/><path d='M12 2v6M12 16v6M2 12h6M16 12h6'/>"},
        {"click", "<path d='M10 10l10 4-4 2-2 4zM4 4l2 2M9 3v3M3 9h3'/>"},
        {"brush", "<path d='M20 4L10 14M8 14c-3 0-3 3-5 5 4 1 8 0 8-3a2.500 2.500 0 00-3-2z'/>"},
        {"box", "<path d='M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4M11 4h2M11 20h2M4 11v2M20 11v2'/>"},
        {"paint", "<path d='M4 4h13v6H4zM17 7h3v6h-9v3M9.500 16h3v5h-3z'/>"},
        {"plus", "<path d='M12 5v14M5 12h14'/>"}, {"minus", "<path d='M5 12h14'/>"},
        {"play", "<path d='M7 4l13 8-13 8z' fill='C'/>"}, {"pause", "<path d='M8 5v14M16 5v14' stroke-width='3'/>"},
        {"prev", "<path d='M15 5l-8 7 8 7z' fill='C'/>"}, {"next", "<path d='M9 5l8 7-8 7z' fill='C'/>"},
        {"first", "<path d='M6 5v14M19 5l-9 7 9 7z'/>"}, {"last", "<path d='M18 5v14M5 5l9 7-9 7z'/>"},
        {"prevkey", "<path d='M15 7l5 5-5 5-5-5zM7 6l-5 6 5 6'/>"}, {"nextkey", "<path d='M9 7l5 5-5 5-5-5zM17 6l5 6-5 6'/>"},
        {"trackfwd", "<path d='M4 6l7 6-7 6zM13 6l7 6-7 6z'/>"}, {"trackback", "<path d='M20 6l-7 6 7 6zM11 6l-7 6 7 6z'/>"},
        {"trackboth", "<path d='M8 6l-6 6 6 6zM16 6l6 6-6 6zM12 4v16'/>"}, {"stop", "<rect x='6' y='6' width='12' height='12' rx='1' fill='C'/>"},
        {"eye", "<path d='M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z'/><circle cx='12' cy='12' r='3'/>"},
        {"eyeoff", "<path d='M4 4l16 16M9 5.500A10 10 0 0112 5c6 0 10 7 10 7a18 18 0 01-3 3.500M6 7.500A18 18 0 002 12s4 7 10 7a10 10 0 004-.8'/>"},
        {"lock", "<rect x='5' y='11' width='14' height='9' rx='1.500'/><path d='M8 11V8a4 4 0 018 0v3'/>"},
        {"unlock", "<rect x='5' y='11' width='14' height='9' rx='1.500'/><path d='M8 11V8a4 4 0 017.500-2'/>"},
        {"folder", "<path d='M3 6h6l2 2h10v11H3z'/>"}, {"film", "<rect x='3' y='5' width='18' height='14' rx='1.500'/><path d='M7 5v14M17 5v14M3 12h4M17 12h4'/>"},
        {"trash", "<path d='M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13'/>"}, {"copy", "<rect x='8' y='8' width='12' height='12' rx='1.500'/><path d='M16 8V4H4v12h4'/>"},
        {"export", "<path d='M12 15V3M7 8l5-5 5 5M4 15v5h16v-5'/>"}, {"undo", "<path d='M9 14L4 9l5-5M4 9h10a6 6 0 010 12h-3'/>"},
        {"redo", "<path d='M15 14l5-5-5-5M20 9H10a6 6 0 000 12h3'/>"}, {"fit", "<path d='M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5'/>"},
        {"object", "<circle cx='12' cy='7' r='3.500'/><path d='M5 21c0-5 3-8 7-8s7 3 7 8z'/>"}, {"spline", "<path d='M4 18C6 4 18 20 20 6'/><circle cx='4' cy='18' r='2'/><circle cx='20' cy='6' r='2'/>"},
        {"key", "<path d='M12 5l7 7-7 7-7-7z'/>"}, {"gear", "<circle cx='12' cy='12' r='3'/><path d='M12 2v4M12 18v4M2 12h4M18 12h4M5 5l3 3M16 16l3 3M19 5l-3 3M8 16l-3 3'/>"},
        {"chevron", "<path d='M8 5l8 7-8 7'/>"}, {"chevrondown", "<path d='M5 8l7 8 7-8'/>"}, {"onion", "<circle cx='9' cy='12' r='6'/><circle cx='15' cy='12' r='6'/>"},
        {"sound", "<path d='M4 9v6h4l5 4V5L8 9zM16 9a4 4 0 010 6M18.500 6.500a8 8 0 010 11'/>"},
        {"check", "<path d='M12 4l9 16H3zM12 10v4M12 17v.1'/>"},
        {"wand", "<path d='M4 20L15 9M17 3v4M15 5h4M20 10v3M18.500 11.500h3M9 3v3M7.500 4.500h3'/>"},
    };
    return p;
}

QIcon icon(const QString& name, QColor c) {
    static QHash<QString, QIcon> cache;
    const QString key = name + c.name();
    if (auto it = cache.find(key); it != cache.end()) return *it;
    QIcon ic;
    auto draw = [&](QColor col, QIcon::Mode mode, int px) {
        QString body = paths().value(name);
        body.replace("fill='C'", "fill='" + col.name() + "'");
        const QString svg = QString("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%1' stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'>%2</svg>").arg(col.name(), body);
        QPixmap pm(px, px);
        pm.fill(Qt::transparent);
        QPainter p(&pm);
        QSvgRenderer(svg.toUtf8()).render(&p);
        p.end();
        ic.addPixmap(pm, mode);
    };
    for (int px : {16, 20, 32, 40, 64}) {
        draw(c, QIcon::Normal, px);
        draw(QColor(0x55, 0x59, 0x63), QIcon::Disabled, px);
    }
    return cache[key] = ic;
}

QColor layerColor(int i) {
    static const char* c[] = {"#4d9fff", "#ff7a59", "#3fc380", "#c77dff", "#f0c83a", "#ff5d8f", "#3ad0d6", "#a3d44d"};
    return QColor(c[((i % 8) + 8) % 8]);
}

void apply(QApplication& app) {
    app.setStyle(QStyleFactory::create("Fusion"));
    QPalette p;
    p.setColor(QPalette::Window, bg1);
    p.setColor(QPalette::WindowText, text);
    p.setColor(QPalette::Base, bg0);
    p.setColor(QPalette::AlternateBase, bg1);
    p.setColor(QPalette::Text, text);
    p.setColor(QPalette::Button, bg2);
    p.setColor(QPalette::ButtonText, text);
    p.setColor(QPalette::Highlight, accent);
    p.setColor(QPalette::HighlightedText, Qt::white);
    p.setColor(QPalette::ToolTipBase, bg3);
    p.setColor(QPalette::ToolTipText, text);
    p.setColor(QPalette::PlaceholderText, dim);
    p.setColor(QPalette::Link, accent);
    for (auto r : {QPalette::Text, QPalette::ButtonText, QPalette::WindowText}) p.setColor(QPalette::Disabled, r, QColor(0x5c, 0x60, 0x6b));
    app.setPalette(p);
    QFont f = app.font();
    f.setFamilies({"Inter", "Segoe UI", "SF Pro Text", "Noto Sans", "DejaVu Sans"});
    f.setPixelSize(12);
    app.setFont(f);
    app.setStyleSheet(R"(
QMainWindow, QDialog { background: #121316; }
QMainWindow::separator { background: #121316; width: 5px; height: 5px; }
QMainWindow::separator:hover { background: #4d9fff; }
QDockWidget { titlebar-close-icon: none; color: #8b909c; font-weight: 600; }
QDockWidget::title { background: #1a1b1f; padding: 7px 10px; border-bottom: 1px solid #2d3037; }
QMenuBar { background: #1a1b1f; border-bottom: 1px solid #2d3037; }
QMenuBar::item { padding: 6px 10px; } QMenuBar::item:selected { background: #2d3037; border-radius: 4px; }
QMenu { background: #22242a; border: 1px solid #363941; padding: 5px; }
QMenu::item { padding: 6px 26px 6px 12px; border-radius: 4px; } QMenu::item:selected { background: #2f5f9e; }
QMenu::item:disabled { color: #5c606b; } QMenu::separator { height: 1px; background: #363941; margin: 5px 8px; }
QToolBar { background: #1a1b1f; border: none; border-bottom: 1px solid #2d3037; spacing: 3px; padding: 4px 8px; }
QToolBar::separator { background: #363941; width: 1px; margin: 5px 6px; }
QToolButton { background: transparent; border: 1px solid transparent; border-radius: 5px; padding: 5px; }
QToolButton:hover { background: #2d3037; } QToolButton:checked { background: #26436b; border-color: #4d9fff; }
QToolButton:pressed { background: #363941; }
QPushButton { background: #2d3037; border: 1px solid #3c4049; border-radius: 5px; padding: 6px 12px; }
QPushButton:hover { background: #373b44; } QPushButton:pressed { background: #26282e; }
QPushButton:disabled { color: #5c606b; background: #202227; border-color: #2d3037; }
QPushButton[primary="true"] { background: #2f7fe0; border-color: #4d9fff; color: white; font-weight: 600; }
QPushButton[primary="true"]:hover { background: #3f8ff0; } QPushButton[primary="true"]:disabled { background: #24364f; border-color: #2d4666; color: #6f8099; }
QPushButton#modeButton { background: #202227; border: 1px solid #363941; padding: 6px 18px; font-weight: 600; color: #8b909c; }
QPushButton#modeButton:checked { background: #2f7fe0; color: white; border-color: #4d9fff; }
QPushButton#modeLeft { border-top-right-radius: 0; border-bottom-right-radius: 0; }
QPushButton#sectionHeader { text-align: left; background: #1f2126; border: none; border-radius: 0; border-bottom: 1px solid #2d3037; padding: 8px; font-weight: 600; }
QPushButton#sectionHeader:hover { background: #262930; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QKeySequenceEdit { background: #121316; border: 1px solid #363941; border-radius: 4px; padding: 4px 6px; selection-background-color: #2f7fe0; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color: #4d9fff; }
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button { width: 0; }
QComboBox::drop-down { border: none; width: 20px; } QComboBox::down-arrow { image: url(:/icons/down.svg); width: 12px; height: 12px; } QComboBox QAbstractItemView { background: #22242a; border: 1px solid #363941; }
QSlider::groove:horizontal { height: 3px; background: #363941; border-radius: 1px; }
QSlider::sub-page:horizontal { background: #4d9fff; border-radius: 1px; } QSlider::sub-page:horizontal:disabled { background: #363941; }
QSlider::handle:horizontal { background: #e3e5ea; width: 11px; height: 11px; margin: -4px 0; border-radius: 5px; }
QSlider::handle:horizontal:disabled { background: #5c606b; }
QTreeView, QListView, QTableView { background: #17181b; border: none; outline: none; }
QTreeView::item, QListView::item { padding: 5px 2px; } QTreeView::item:hover, QListView::item:hover { background: #22242a; }
QTreeView::item:selected, QListView::item:selected { background: #26436b; color: white; }
QHeaderView::section { background: #1a1b1f; border: none; border-bottom: 1px solid #2d3037; padding: 5px; color: #8b909c; }
QTabBar::tab { background: #1a1b1f; color: #8b909c; padding: 7px 14px; border: none; border-bottom: 2px solid transparent; }
QTabBar::tab:selected { color: #e3e5ea; border-bottom-color: #4d9fff; } QTabWidget::pane { border: none; }
QScrollBar:vertical { background: transparent; width: 9px; } QScrollBar:horizontal { background: transparent; height: 9px; }
QScrollBar::handle { background: #3c4049; border-radius: 4px; min-height: 24px; min-width: 24px; } QScrollBar::handle:hover { background: #525763; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; } QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QProgressBar { background: #121316; border: 1px solid #363941; border-radius: 4px; text-align: center; height: 14px; font-size: 10px; }
QProgressBar::chunk { background: #2f7fe0; border-radius: 3px; }
QStatusBar { background: #1a1b1f; border-top: 1px solid #2d3037; color: #8b909c; } QStatusBar::item { border: none; }
QScrollArea { border: none; background: #1a1b1f; } QToolTip { background: #2d3037; color: #e3e5ea; border: 1px solid #454a55; padding: 5px; }
QDialogButtonBox { dialogbuttonbox-buttons-have-icons: 0; }
QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid #4a4e59; border-radius: 3px; background: #121316; }
QCheckBox::indicator:checked { background: #2f7fe0; border-color: #4d9fff; image: url(:/icons/check.svg); } QCheckBox { spacing: 7px; }
QLabel#dim { color: #8b909c; }
)");
}
}  // namespace roto::theme
