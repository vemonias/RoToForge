// Frame ruler, work range, cache state and one track per mask layer.
#pragma once
#include <QWidget>
#include "ui/App.h"

namespace roto {
class Timeline : public QWidget {
    Q_OBJECT
public:
    explicit Timeline(App& app, QWidget* parent = nullptr);
    void fit();
    QSize minimumSizeHint() const override { return {400, 120}; }
    int xOf(double frame) const { return int(kHeader + (frame - m_left) * m_scale); }
    int rowY(int row) const { return kRuler + row * kRow - m_scroll; }
    static constexpr int kHeader = 170, kRuler = 30, kRow = 24;

protected:
    void paintEvent(QPaintEvent*) override;
    void mousePressEvent(QMouseEvent* e) override;
    void mouseMoveEvent(QMouseEvent* e) override;
    void mouseReleaseEvent(QMouseEvent* e) override;
    void wheelEvent(QWheelEvent* e) override;
    void contextMenuEvent(QContextMenuEvent* e) override;
    void resizeEvent(QResizeEvent*) override;

private:
    enum class Drag { None, Scrub, In, Out, Key, Pan };
    double frameAt(double x) const { return m_left + (x - kHeader) / m_scale; }
    QVector<int> rows() const;  // layer indices, top of the stack first
    int keyAt(const Layer& l, double x) const;
    void clampView();
    App& m_app;
    double m_left = 0, m_scale = 4;  // first visible frame, pixels per frame
    int m_scroll = 0;
    bool m_fitted = true;
    Drag m_drag = Drag::None;
    int m_keyFrame = 0;
    QPoint m_last;
};
}  // namespace roto
