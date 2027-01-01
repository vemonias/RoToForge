// The picture area. OpenGL draws the frame, matte and overlays; shapes, prompts and tools are
// painted on top. All editing gestures start here.
#pragma once
#include <QOpenGLExtraFunctions>
#include <QOpenGLShaderProgram>
#include <QOpenGLVertexArrayObject>
#include <QOpenGLWidget>
#include "ui/App.h"

namespace roto {

class Viewer : public QOpenGLWidget, protected QOpenGLExtraFunctions {
    Q_OBJECT
public:
    explicit Viewer(App& app, QWidget* parent = nullptr);
    ~Viewer() override;
    static bool openGlWorks();  // whether this display offers the OpenGL 3.3 the viewer needs
    void fit();
    void setZoom(double z);
    double zoom() const { return m_zoom; }
    QPointF toImage(QPointF widget) const { return (widget - m_pan) / m_zoom; }
    QPointF toWidget(QPointF image) const { return image * m_zoom + m_pan; }
    QString glRenderer() const { return m_renderer; }
    void finishPen(bool closed);
    void cancelTool();
    bool penActive() const { return !m_pen.isEmpty(); }
signals:
    void zoomChanged(double z);
    void cursorAt(QPointF image, QColor color, double alpha);
    void contextMenuWanted(QPoint global);
    void filesDropped(QStringList paths);

protected:
    void initializeGL() override;
    void paintGL() override;
    void resizeEvent(QResizeEvent* e) override;
    void mousePressEvent(QMouseEvent* e) override;
    void mouseMoveEvent(QMouseEvent* e) override;
    void mouseReleaseEvent(QMouseEvent* e) override;
    void mouseDoubleClickEvent(QMouseEvent* e) override;
    void wheelEvent(QWheelEvent* e) override;
    void leaveEvent(QEvent* e) override;
    void dragEnterEvent(QDragEnterEvent* e) override;
    void dropEvent(QDropEvent* e) override;

private:
    enum class Drag { None, Pan, Points, HandleIn, HandleOut, Marquee, Shape, Box, Stroke, Scale, Rotate, Move, PenHandle, Tracker, BrushSize };
    struct Hit { enum Kind { None, Point, In, Out, Edge, Tracker } kind = None; int index = -1; double t = 0; };
    QSize imageSize() const;
    QTransform layerToImage(const Layer& l, int frame) const;
    Hit hitTest(QPointF w) const;
    void upload();
    void zoomAt(QPointF w, double factor);
    void updateCursor();
    void paintOverlay(QPainter& p);
    void paintSpline(QPainter& p, const Layer& l, bool active);
    void paintObject(QPainter& p, const Layer& l, bool active);
    void paintTool(QPainter& p);
    const QPainterPath& contour(const MaskPtr& m);
    QRectF transformBounds() const;
    void writePoints(const std::function<BezPoint(const BezPoint&, int)>& fn, const QSet<int>& which);
    bool removes(Qt::KeyboardModifiers m) const { return m_app.negative != bool(m & Qt::AltModifier); }

    App& m_app;
    double m_zoom = 1;
    QPointF m_pan;
    bool m_fitted = true;

    cv::Mat m_image;
    MattePtr m_matte;
    int m_frame = -1;
    bool m_dirty = false;
    QOpenGLShaderProgram m_prog;
    QOpenGLVertexArrayObject m_vao;
    GLuint m_tex[3] = {};
    QSize m_texSize[3];
    QString m_renderer;

    Drag m_drag = Drag::None;
    QPointF m_press, m_last, m_cursor;  // widget coordinates
    bool m_hover = false, m_moved = false;
    int m_index = -1;
    bool m_pressRemoves = false;
    QVector<BezPoint> m_start;  // the shape when the drag began, in layer space
    QRectF m_startBounds;       // image space
    int m_handle = 0;
    QVector<BezPoint> m_pen;    // spline being drawn, image space
    QVector<QPointF> m_stroke;
    QHash<const MaskField*, std::pair<std::weak_ptr<const MaskField>, QPainterPath>> m_contours;
};
}  // namespace roto
