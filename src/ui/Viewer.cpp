#include "ui/Viewer.h"
#include <QOffscreenSurface>
#include <QDragEnterEvent>
#include <QMimeData>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPathStroker>
#include <opencv2/imgproc.hpp>
#include "mask/Shape.h"
#include "ui/Theme.h"

namespace roto {

static const char* kVert = R"(#version 330 core
uniform vec4 rect; out vec2 uv;
void main() {
    vec2 c = vec2(gl_VertexID & 1, gl_VertexID >> 1);
    uv = c;
    gl_Position = vec4(mix(rect.xy, rect.zw, c), 0.0, 1.0);
})";
static const char* kFrag = R"(#version 330 core
in vec2 uv; out vec4 o;
uniform sampler2D img, matte, tint;
uniform int mode; uniform float opacity, exposure, invGamma; uniform vec3 bg;
void main() {
    vec3 c = texture(img, uv).rgb * exp2(exposure);
    c = pow(clamp(c, 0.0, 1.0), vec3(invGamma));
    float a = clamp(texture(matte, uv).r, 0.0, 1.0);
    if (mode == 1) c = mix(c, c * 0.3 + texture(tint, uv).rgb * 0.7, a * opacity);
    else if (mode == 2) c = vec3(a);
    else if (mode == 3) {
        vec2 k = floor(gl_FragCoord.xy / 10.0);
        c = mix(vec3(mod(k.x + k.y, 2.0) < 0.5 ? 0.16 : 0.24), c, a);
    } else if (mode == 4) c = mix(bg, c, a);
    else if (mode == 5) c = mix(vec3(dot(c, vec3(0.2126, 0.7152, 0.0722))) * 0.35, c, a);
    o = vec4(c, 1.0);
})";

Viewer::Viewer(App& app, QWidget* parent) : QOpenGLWidget(parent), m_app(app) {
    setMouseTracking(true);
    setFocusPolicy(Qt::StrongFocus);
    setAcceptDrops(true);
    setMinimumSize(320, 200);
    connect(&app, &App::presented, this, [this](int f, cv::Mat img, MattePtr m) {
        const bool sizeChange = img.size() != m_image.size();
        m_image = img;
        m_matte = m;
        m_frame = f;
        m_dirty = true;
        if (sizeChange && m_fitted) fit();
        update();
    });
    connect(&app.doc, &Document::activeClipChanged, this, [this] { m_pen.clear(); m_fitted = true; fit(); });
    connect(&app.doc, &Document::layersChanged, this, qOverload<>(&Viewer::update));
    connect(&app.doc, &Document::frameDataChanged, this, qOverload<>(&Viewer::update));
    connect(&app, &App::selectionChanged, this, qOverload<>(&Viewer::update));
    connect(&app, &App::viewChanged, this, qOverload<>(&Viewer::update));
    connect(&app, &App::toolChanged, this, [this] { m_pen.clear(); updateCursor(); update(); });
}
Viewer::~Viewer() {
    if (!context()) return;
    makeCurrent();
    if (m_tex[0]) glDeleteTextures(3, m_tex);
    m_vao.destroy();
    m_prog.removeAllShaders();
    doneCurrent();
}

QSize Viewer::imageSize() const {
    auto* c = m_app.doc.clip();
    return c ? c->media.size() : QSize();
}
QTransform Viewer::layerToImage(const Layer& l, int f) const { return effectiveTrack(m_app.doc.clip()->layers, l, f); }

void Viewer::fit() {
    const QSize s = imageSize();
    if (s.isEmpty()) return;
    m_fitted = true;
    m_zoom = std::min((width() - 24.0) / s.width(), (height() - 24.0) / s.height());
    m_zoom = std::max(m_zoom, 0.01);
    m_pan = QPointF(width() - s.width() * m_zoom, height() - s.height() * m_zoom) / 2;
    m_app.setViewerPixels(1 / (m_zoom * devicePixelRatioF()));
    emit zoomChanged(m_zoom);
    update();
}
void Viewer::setZoom(double z) { zoomAt(rect().center(), z / m_zoom); }
void Viewer::zoomAt(QPointF w, double k) {
    const double z = std::clamp(m_zoom * k, 0.02, 64.0);
    const QPointF i = toImage(w);
    m_zoom = z;
    m_pan = w - i * z;
    m_fitted = false;
    m_app.setViewerPixels(1 / (m_zoom * devicePixelRatioF()));
    emit zoomChanged(z);
    update();
}
void Viewer::resizeEvent(QResizeEvent* e) {
    QOpenGLWidget::resizeEvent(e);
    if (m_fitted) fit();
}

bool Viewer::openGlWorks() {
    QOffscreenSurface s;
    s.create();
    QOpenGLContext c;
    return c.create() && c.makeCurrent(&s) && c.format().version() >= qMakePair(3, 3);
}

// ---- drawing ------------------------------------------------------------------------------------------
void Viewer::initializeGL() {
    initializeOpenGLFunctions();
    m_renderer = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
    m_prog.addShaderFromSourceCode(QOpenGLShader::Vertex, kVert);
    m_prog.addShaderFromSourceCode(QOpenGLShader::Fragment, kFrag);
    if (!m_prog.link()) qWarning("Viewer shader: %s", qPrintable(m_prog.log()));
    m_vao.create();
    glGenTextures(3, m_tex);
    for (GLuint t : m_tex) {
        glBindTexture(GL_TEXTURE_2D, t);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }
    for (auto& s : m_texSize) s = {};
    m_dirty = true;
}
void Viewer::upload() {
    auto put = [&](int i, const cv::Mat& m, GLint internal, GLenum fmt, GLenum type) {
        if (m.empty()) return;
        const cv::Mat c = m.isContinuous() ? m : m.clone();
        glActiveTexture(GL_TEXTURE0 + i);
        glBindTexture(GL_TEXTURE_2D, m_tex[i]);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        const QSize s(c.cols, c.rows);
        if (s != m_texSize[i]) glTexImage2D(GL_TEXTURE_2D, 0, internal, c.cols, c.rows, 0, fmt, type, c.data);
        else glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, c.cols, c.rows, fmt, type, c.data);
        m_texSize[i] = s;
    };
    put(0, m_image, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE);
    if (m_matte) {
        put(1, m_matte->alpha, GL_R32F, GL_RED, GL_FLOAT);
        put(2, m_matte->tint, GL_RGB8, GL_RGB, GL_UNSIGNED_BYTE);
    }
    m_dirty = false;
}
void Viewer::paintGL() {
    QPainter p(this);
    p.beginNativePainting();
    glClearColor(0.055f, 0.058f, 0.068f, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    const QSize s = imageSize();
    const bool have = !m_image.empty() && !s.isEmpty();
    if (have) {
        if (m_dirty) upload();
        for (int i = 0; i < 3; ++i) {
            glActiveTexture(GL_TEXTURE0 + i);
            glBindTexture(GL_TEXTURE_2D, m_tex[i]);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, m_zoom >= 3 && i == 0 ? GL_NEAREST : GL_LINEAR);
        }
        glDisable(GL_BLEND);
        const QPointF a = toWidget({0, 0}), b = toWidget(QPointF(s.width(), s.height()));
        const auto& v = m_app.view;
        m_prog.bind();
        m_prog.setUniformValue("rect", float(a.x() / width() * 2 - 1), float(1 - a.y() / height() * 2), float(b.x() / width() * 2 - 1), float(1 - b.y() / height() * 2));
        m_prog.setUniformValue("img", 0);
        m_prog.setUniformValue("matte", 1);
        m_prog.setUniformValue("tint", 2);
        m_prog.setUniformValue("mode", m_matte ? int(v.mode) : 0);
        m_prog.setUniformValue("opacity", float(v.overlayOpacity));
        m_prog.setUniformValue("exposure", float(v.exposure));
        m_prog.setUniformValue("invGamma", float(1 / std::max(0.1, v.gamma)));
        m_prog.setUniformValue("bg", QVector3D(v.background.redF(), v.background.greenF(), v.background.blueF()));
        m_vao.bind();
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        m_vao.release();
        m_prog.release();
        glActiveTexture(GL_TEXTURE0);
    }
    p.endNativePainting();
    p.setRenderHint(QPainter::Antialiasing);
    if (have) return paintOverlay(p);
    p.drawPixmap(QPointF(width() / 2.0 - 32, height() / 2.0 - 76), theme::icon("film", theme::dim).pixmap(64, 64));
    QFont f = font();
    f.setPixelSize(17);
    f.setWeight(QFont::DemiBold);
    p.setFont(f);
    p.setPen(theme::text);
    p.drawText(QRectF(0, height() / 2.0, width(), 26), Qt::AlignCenter, m_app.doc.clip() ? "Loading frame" : "Drop a video or image sequence here");
    p.setFont(font());
    p.setPen(theme::dim);
    if (!m_app.doc.clip()) p.drawText(QRectF(0, height() / 2.0 + 28, width(), 20), Qt::AlignCenter, "or press Ctrl+I to import");
}

const QPainterPath& Viewer::contour(const MaskPtr& m) {
    auto it = m_contours.find(m.get());
    if (it != m_contours.end() && it->first.lock() == m) return it->second;
    if (m_contours.size() > 200) m_contours.clear();
    cv::Mat up;
    const double k = std::max(1.0, 1024.0 / m->field.cols);
    cv::resize(m->field, up, {}, k, k, cv::INTER_CUBIC);
    std::vector<std::vector<cv::Point>> cs;
    cv::findContours(up >= 128, cs, cv::RETR_CCOMP, cv::CHAIN_APPROX_TC89_L1);
    const QSize s = imageSize();
    const double sx = double(s.width()) / up.cols, sy = double(s.height()) / up.rows;
    QPainterPath path;
    for (auto& c : cs) {
        if (c.size() < 3) continue;
        QPolygonF poly;
        for (auto& q : c) poly << QPointF((q.x + 0.5) * sx, (q.y + 0.5) * sy);
        path.addPolygon(poly);
        path.closeSubpath();
    }
    return (m_contours[m.get()] = {m, path}).second;
}

void Viewer::paintSpline(QPainter& p, const Layer& l, bool active) {
    const int f = m_app.frame();
    const QTransform view = QTransform::fromScale(m_zoom, m_zoom) * QTransform::fromTranslate(m_pan.x(), m_pan.y());
    auto outline = [&](int fr, QColor c, double w, Qt::PenStyle st = Qt::SolidLine) {
        p.setBrush(Qt::NoBrush);
        p.setPen(QPen(c, w, st));
        p.drawPath(shape::path(l.spline.at(fr), l.spline.closed, layerToImage(l, fr) * view));
    };
    if (active && m_app.view.onion)
        for (int k = m_app.view.onionFrames; k >= 1; --k) {
            const int a = 190 - 120 * (k - 1) / std::max(1, m_app.view.onionFrames);
            outline(f - k, QColor(255, 110, 90, a), 1);
            outline(f + k, QColor(90, 210, 130, a), 1);
        }
    outline(f, QColor(0, 0, 0, 130), active ? 3.2 : 2.4);
    outline(f, l.color, active ? 1.7 : 1.1, l.locked ? Qt::DashLine : Qt::SolidLine);
    if (!active) return;
    const QTransform t = layerToImage(l, f) * view;
    const auto pts = l.spline.at(f);
    const QSet<int> keys = [&] { QSet<int> s; for (int i = 0; i < pts.size(); ++i) if (l.spline.points[i].keys.contains(f)) s.insert(i); return s; }();
    for (int i = 0; i < pts.size(); ++i) {
        const QPointF q = t.map(pts[i].p);
        const bool sel = m_app.selectedPoints.contains(i);
        if (sel && m_app.tool() == Tool::Select)
            for (QPointF h : {pts[i].in, pts[i].out}) {
                if (h.isNull()) continue;
                const QPointF e = t.map(pts[i].p + h);
                p.setPen(QPen(QColor(255, 255, 255, 170), 1));
                p.drawLine(q, e);
                p.setBrush(theme::bg0);
                p.drawEllipse(e, 3.5, 3.5);
            }
        if (pts[i].feather > 0) {  // a dotted ring shows how far the soft edge reaches
            p.setPen(QPen(QColor(l.color.red(), l.color.green(), l.color.blue(), 170), 1, Qt::DotLine));
            p.setBrush(Qt::NoBrush);
            p.drawEllipse(q, pts[i].feather * m_zoom, pts[i].feather * m_zoom);
        }
        p.setPen(QPen(QColor(0, 0, 0, 180), 1));
        p.setBrush(sel ? QColor(Qt::white) : l.color);
        const double r = sel ? 4.5 : 3.5;
        if (keys.contains(i)) p.drawRect(QRectF(q.x() - r, q.y() - r, 2 * r, 2 * r));  // square: keyed on this frame
        else p.drawEllipse(q, r, r);
    }
    if (m_app.view.showTrackers)
        for (auto& tr : l.trackers) {
            QPolygonF trail;
            for (auto it = tr.pos.begin(); it != tr.pos.end(); ++it) trail << toWidget(it.value());
            p.setBrush(Qt::NoBrush);
            p.setPen(QPen(QColor(240, 200, 58, 140), 1));
            p.drawPolyline(trail);
            if (!tr.pos.contains(f)) continue;
            const QPointF q = toWidget(tr.pos[f]);
            p.setPen(QPen(QColor(0xf0, 0xc8, 0x3a), 1.5));
            p.drawEllipse(q, 7, 7);
            p.drawLine(q - QPointF(11, 0), q + QPointF(11, 0));
            p.drawLine(q - QPointF(0, 11), q + QPointF(0, 11));
        }
}

void Viewer::paintObject(QPainter& p, const Layer& l, bool active) {
    const int f = m_app.frame();
    const QTransform view = QTransform::fromScale(m_zoom, m_zoom) * QTransform::fromTranslate(m_pan.x(), m_pan.y());
    p.setBrush(Qt::NoBrush);
    auto outline = [&](int fr, QColor c, double w) {
        if (auto m = l.masks.value(fr)) p.setPen(QPen(c, w)), p.drawPath(view.map(contour(m)));
    };
    if (active && m_app.view.onion)
        for (int k = m_app.view.onionFrames; k >= 1; --k) outline(f - k, QColor(255, 110, 90, 150), 1), outline(f + k, QColor(90, 210, 130, 150), 1);
    if (active) outline(f, l.color.lighter(125), 1.3);
    if (!active || !l.prompts.contains(f) || m_app.playing()) return;
    const auto& pr = l.prompts[f];
    for (auto& s : pr.strokes) {
        QPolygonF poly;
        for (auto& q : s.pts) poly << toWidget(q);
        if (s.paint) continue;  // already visible in the mask itself
        p.setPen(QPen(s.positive ? QColor(63, 195, 128, 150) : QColor(240, 93, 93, 150), std::max(2.0, s.radius * 2 * m_zoom * 0.35), Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        if (poly.size() == 1) p.drawPoint(poly[0]); else p.drawPolyline(poly);
    }
    if (!pr.box.isNull()) {
        p.setPen(QPen(l.color, 1.2, Qt::DashLine));
        p.drawRect(QRectF(toWidget(pr.box.topLeft()), toWidget(pr.box.bottomRight())));
    }
    for (auto& q : pr.points) {
        const QPointF w = toWidget(q.pos);
        p.setPen(QPen(Qt::white, 1.5));
        p.setBrush(q.positive ? theme::good : theme::bad);
        p.drawEllipse(w, 7, 7);
        p.drawLine(w - QPointF(3, 0), w + QPointF(3, 0));
        if (q.positive) p.drawLine(w - QPointF(0, 3), w + QPointF(0, 3));
        p.setBrush(Qt::NoBrush);
    }
}

QRectF Viewer::transformBounds() const {
    const Layer* l = m_app.selectedLayer();
    if (!l || l->kind != LayerKind::Spline) return {};
    const auto pts = l->spline.at(m_app.frame());
    const QTransform t = layerToImage(*l, m_app.frame());
    QPolygonF poly;
    for (int i = 0; i < pts.size(); ++i)
        if (m_app.selectedPoints.size() < 2 || m_app.selectedPoints.contains(i)) poly << t.map(pts[i].p);
    return poly.boundingRect();
}

static QVector<QPointF> boxHandles(const QRectF& r) {
    const QPointF c = r.center();
    return {r.topLeft(), {c.x(), r.top()}, r.topRight(), {r.right(), c.y()}, r.bottomRight(), {c.x(), r.bottom()}, r.bottomLeft(), {r.left(), c.y()}};
}

void Viewer::paintTool(QPainter& p) {
    if (!m_pen.isEmpty()) {
        const QTransform view = QTransform::fromScale(m_zoom, m_zoom) * QTransform::fromTranslate(m_pan.x(), m_pan.y());
        auto pts = m_pen;
        if (m_hover && m_drag == Drag::None) pts.push_back({toImage(m_cursor), {}, {}});
        p.setBrush(Qt::NoBrush);
        p.setPen(QPen(theme::accent, 1.6));
        p.drawPath(shape::path(pts, false, view));
        for (int i = 0; i < m_pen.size(); ++i) {
            const QPointF q = toWidget(m_pen[i].p);
            if (!m_pen[i].out.isNull()) {
                p.setPen(QPen(QColor(255, 255, 255, 160), 1));
                p.drawLine(toWidget(m_pen[i].p + m_pen[i].in), toWidget(m_pen[i].p + m_pen[i].out));
            }
            const bool close = i == 0 && m_pen.size() > 2 && QLineF(q, m_cursor).length() < 10;
            p.setPen(QPen(Qt::black, 1));
            p.setBrush(close ? theme::good : QColor(Qt::white));
            p.drawEllipse(q, close ? 6.5 : 4, close ? 6.5 : 4);
            p.setBrush(Qt::NoBrush);
        }
    }
    if (m_app.tool() == Tool::Transform && !m_app.playing())
        if (const QRectF b = transformBounds(); !b.isNull()) {
            const QRectF r(toWidget(b.topLeft()), toWidget(b.bottomRight()));
            p.setBrush(Qt::NoBrush);
            p.setPen(QPen(theme::accent, 1));
            p.drawRect(r);
            p.setBrush(Qt::white);
            for (QPointF h : boxHandles(r)) p.drawRect(QRectF(h.x() - 4, h.y() - 4, 8, 8));
        }
    if (m_drag == Drag::Marquee || m_drag == Drag::Box) {
        p.setPen(QPen(theme::accent, 1, Qt::DashLine));
        p.setBrush(QColor(77, 159, 255, 30));
        const QRectF r = QRectF(m_press, m_cursor).normalized();
        if (m_drag == Drag::Box && m_app.tool() == Tool::Ellipse) p.drawEllipse(r); else p.drawRect(r);
    }
    const bool brush = m_app.tool() == Tool::Brush || m_app.tool() == Tool::Paint;
    if (m_drag == Drag::Stroke) {
        QPolygonF poly;
        for (auto& q : m_stroke) poly << toWidget(q);
        p.setPen(QPen(m_pressRemoves ? QColor(240, 93, 93, 130) : QColor(63, 195, 128, 130), m_app.brushRadius * 2 * m_zoom, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        p.setBrush(Qt::NoBrush);
        if (poly.size() == 1) p.drawPoint(poly[0]); else p.drawPolyline(poly);
    }
    if (brush && m_hover) {
        const QPointF c = m_drag == Drag::BrushSize ? m_press : m_cursor;
        const double r = m_app.brushRadius * m_zoom;
        p.setBrush(Qt::NoBrush);
        p.setPen(QPen(QColor(0, 0, 0, 160), 3));
        p.drawEllipse(c, r, r);
        p.setPen(QPen(removes(QGuiApplication::keyboardModifiers()) ? theme::bad : theme::good, 1.4));
        p.drawEllipse(c, r, r);
    }
}

void Viewer::paintOverlay(QPainter& p) {
    auto* c = m_app.doc.clip();
    if (m_app.view.showShapes)
        for (auto& l : c->layers) {
            if (!l.visible) continue;
            const bool active = l.id == m_app.selected();
            if (l.kind == LayerKind::Object) paintObject(p, l, active);
            else if (l.kind == LayerKind::Spline && (m_app.mode() == Mode::Advanced || active)) paintSpline(p, l, active);
        }
    paintTool(p);
}

// ---- interaction ------------------------------------------------------------------------------------------
void Viewer::updateCursor() {
    switch (m_app.tool()) {
        case Tool::Pan: setCursor(m_drag == Drag::Pan ? Qt::ClosedHandCursor : Qt::OpenHandCursor); break;
        case Tool::Select: case Tool::Transform: setCursor(Qt::ArrowCursor); break;
        case Tool::Brush: case Tool::Paint: setCursor(Qt::BlankCursor); break;
        default: setCursor(Qt::CrossCursor);
    }
}

Viewer::Hit Viewer::hitTest(QPointF w) const {
    const Layer* l = m_app.selectedLayer();
    if (!l || l->kind != LayerKind::Spline || !l->visible) return {};
    const int f = m_app.frame();
    for (int i = 0; i < l->trackers.size(); ++i)
        if (l->trackers[i].pos.contains(f) && QLineF(toWidget(l->trackers[i].pos[f]), w).length() < 9 && m_app.tool() == Tool::Tracker) return {Hit::Tracker, i};
    const auto pts = l->spline.at(f);
    const QTransform t = layerToImage(*l, f);
    auto near = [&](QPointF layerPt, double r) { return QLineF(toWidget(t.map(layerPt)), w).length() < r; };
    for (int i : m_app.selectedPoints) {
        if (i >= pts.size()) continue;
        if (!pts[i].in.isNull() && near(pts[i].p + pts[i].in, 7)) return {Hit::In, i};
        if (!pts[i].out.isNull() && near(pts[i].p + pts[i].out, 7)) return {Hit::Out, i};
    }
    for (int i = pts.size() - 1; i >= 0; --i)
        if (near(pts[i].p, 8)) return {Hit::Point, i};
    QVector<BezPoint> img;
    for (auto& b : pts) img.push_back({t.map(b.p), t.map(b.p + b.in) - t.map(b.p), t.map(b.p + b.out) - t.map(b.p)});
    const auto s = shape::nearestSegment(img, l->spline.closed, toImage(w));
    if (s.segment >= 0 && s.distance * m_zoom < 7) return {Hit::Edge, s.segment, s.t};
    return {};
}

void Viewer::writePoints(const std::function<BezPoint(const BezPoint&, int)>& fn, const QSet<int>& which) {
    m_app.doc.gesture([&, id = m_app.selected(), f = m_app.frame()](Clip& c) {
        Layer* l = c.layer(id);
        for (int i = 0; l && i < l->spline.points.size() && i < m_start.size(); ++i)
            if (which.isEmpty() || which.contains(i)) shape::setPoint(l->spline, i, f, fn(m_start[i], i), m_app.autoKey);
    });
}

void Viewer::mousePressEvent(QMouseEvent* e) {
    setFocus();
    const QPointF w = e->position();
    m_press = m_last = m_cursor = w;
    m_moved = false;
    if (imageSize().isEmpty() || m_image.empty()) return;
    if (e->button() == Qt::MiddleButton || (e->button() == Qt::LeftButton && m_app.tool() == Tool::Pan)) {
        m_drag = Drag::Pan;
        setCursor(Qt::ClosedHandCursor);
        return;
    }
    if (e->button() == Qt::RightButton) {
        if (!m_pen.isEmpty()) finishPen(false);
        else emit contextMenuWanted(e->globalPosition().toPoint());
        return;
    }
    if (e->button() != Qt::LeftButton) return;
    m_app.pause();
    const QPointF img = toImage(w);
    const auto mods = e->modifiers();
    m_pressRemoves = removes(mods);
    const Layer* l = m_app.selectedLayer();
    const bool editable = l && !l->locked && l->kind == LayerKind::Spline;

    switch (m_app.tool()) {
        case Tool::Click:
            if (!QRectF(QPointF(), QSizeF(imageSize())).contains(img)) return;
            m_app.editPrompts(m_pressRemoves ? "Exclude area" : "Select object", [&](FramePrompts& p) { p.points.push_back({img, !m_pressRemoves}); });
            return;
        case Tool::Brush:
        case Tool::Paint:
            if (mods & Qt::ControlModifier) { m_drag = Drag::BrushSize; return; }
            m_drag = Drag::Stroke;
            m_stroke = {img};
            update();
            return;
        case Tool::Box:
        case Tool::Rect:
        case Tool::Ellipse:
            m_drag = Drag::Box;
            return;
        case Tool::Pen: {
            if (m_pen.isEmpty() && editable) {  // refine an existing path: click its edge to add, Alt-click a point to remove
                const Hit h = hitTest(w);
                if (h.kind == Hit::Edge) {
                    int n = 0;
                    m_app.editLayer("Add point", [&, f = m_app.frame()](Layer& x) { n = shape::insertPoint(x.spline, h.index, h.t, f); });
                    m_app.selectedPoints = {n};
                    m_app.pointsSelected();
                    return;
                }
                if (h.kind == Hit::Point && mods & Qt::AltModifier && l->spline.points.size() > 2) {
                    m_app.selectedPoints = {h.index};
                    return m_app.deleteSelected();
                }
            }
            if (m_pen.size() > 2 && QLineF(toWidget(m_pen[0].p), w).length() < 10) return finishPen(true);
            m_pen.push_back({img, {}, {}});
            m_drag = Drag::PenHandle;
            update();
            return;
        }
        case Tool::Tracker: {
            if (!l || l->kind != LayerKind::Spline) return emit m_app.message("Select a spline to add tracker points to it", false);
            if (l->locked) return;
            Hit h = hitTest(w);
            if (h.kind == Hit::Tracker && mods & Qt::AltModifier) {
                m_app.editLayer("Remove tracker", [&](Layer& x) { x.trackers.removeAt(h.index); });
                return;
            }
            if (h.kind != Hit::Tracker) {
                m_app.editLayer("Add tracker", [&, f = m_app.frame()](Layer& x) { x.trackers.push_back({QUuid::createUuid().toString(QUuid::Id128), {{f, img}}}); });
                h.index = m_app.selectedLayer()->trackers.size() - 1;
            }
            m_index = h.index;
            m_drag = Drag::Tracker;
            m_app.doc.beginGesture("Move tracker");
            return;
        }
        case Tool::Transform: {
            if (!editable) return emit m_app.message("Select a spline to transform", false);
            m_startBounds = transformBounds();
            m_start = l->spline.at(m_app.frame());
            const QRectF r(toWidget(m_startBounds.topLeft()), toWidget(m_startBounds.bottomRight()));
            m_drag = r.contains(w) ? Drag::Move : Drag::Rotate;
            const auto hs = boxHandles(r);
            for (int i = 0; i < hs.size(); ++i)
                if (QLineF(hs[i], w).length() < 9) m_drag = Drag::Scale, m_handle = i;
            m_app.doc.beginGesture("Transform");
            return;
        }
        case Tool::Select: {
            const Hit h = hitTest(w);
            if (h.kind == Hit::None) {  // another shape's outline under the cursor?
                auto* c = m_app.doc.clip();
                for (int i = c->layers.size() - 1; i >= 0; --i) {
                    const Layer& o = c->layers[i];
                    if (!o.visible || o.id == m_app.selected()) continue;
                    QPainterPath path;
                    if (o.kind == LayerKind::Spline) path = shape::path(o.spline.at(m_app.frame()), o.spline.closed, layerToImage(o, m_app.frame()));
                    else if (o.kind == LayerKind::Object && o.masks.contains(m_app.frame())) path = contour(o.masks[m_app.frame()]);
                    QPainterPathStroker st;
                    st.setWidth(14 / m_zoom);
                    if (!path.isEmpty() && st.createStroke(path).contains(img)) return m_app.select(o.id);
                }
                m_drag = Drag::Marquee;
                return;
            }
            if (!editable) return;
            if (h.kind == Hit::Edge && mods & Qt::ControlModifier) {
                int n = 0;
                m_app.editLayer("Add point", [&, f = m_app.frame()](Layer& x) { n = shape::insertPoint(x.spline, h.index, h.t, f); });
                m_app.selectedPoints = {n};
                m_app.pointsSelected();
                return;
            }
            m_start = l->spline.at(m_app.frame());
            m_index = h.index;
            if (h.kind == Hit::Point) {
                auto& s = m_app.selectedPoints;
                if (mods & Qt::ShiftModifier) { if (!s.remove(h.index)) s.insert(h.index); }
                else if (!s.contains(h.index)) s = {h.index};
                m_app.pointsSelected();
                m_drag = Drag::Points;
            } else if (h.kind == Hit::Edge) m_drag = Drag::Shape;
            else m_drag = h.kind == Hit::In ? Drag::HandleIn : Drag::HandleOut;
            m_app.doc.beginGesture(m_drag == Drag::Shape ? "Move shape" : m_drag == Drag::Points ? "Move points" : "Adjust tangent");
            return;
        }
        case Tool::Pan: return;
    }
}

void Viewer::mouseMoveEvent(QMouseEvent* e) {
    const QPointF w = e->position(), img = toImage(w);
    const auto mods = e->modifiers();
    m_cursor = w;
    m_hover = true;
    if (m_drag != Drag::None && QLineF(m_press, w).length() > 3) m_moved = true;
    const Layer* l = m_app.selectedLayer();
    auto inLayer = [&](QPointF a) { return layerToImage(*l, m_app.frame()).inverted().map(a); };

    switch (m_drag) {
        case Drag::None: {
            if (!m_image.empty() && QRectF(QPointF(), QSizeF(imageSize())).contains(img)) {
                const int x = std::clamp(int(img.x() * m_image.cols / imageSize().width()), 0, m_image.cols - 1);
                const int y = std::clamp(int(img.y() * m_image.rows / imageSize().height()), 0, m_image.rows - 1);
                const auto px = m_image.at<cv::Vec4b>(y, x);
                emit cursorAt(img, QColor(px[0], px[1], px[2]), m_matte && m_matte->alpha.size() == m_image.size() ? m_matte->alpha.at<float>(y, x) : 0);
            }
            break;
        }
        case Drag::Pan: m_pan += w - m_last; m_fitted = false; break;
        case Drag::Stroke:
            if (QLineF(m_stroke.last(), img).length() * m_zoom > 2) m_stroke.push_back(img);
            break;
        case Drag::BrushSize: m_app.brushRadius = std::clamp(m_app.brushRadius + (w.x() - m_last.x()) / m_zoom, 1.0, 1000.0); break;
        case Drag::PenHandle:
            if (m_moved) m_pen.last().out = img - m_pen.last().p, m_pen.last().in = -m_pen.last().out;
            break;
        case Drag::Tracker: m_app.correctTracker(m_index, img); break;
        case Drag::Points:
        case Drag::Shape: {
            if (!l || !m_moved) break;
            QPointF a = toImage(m_press), b = img;
            if (mods & Qt::ShiftModifier) { if (std::abs(b.x() - a.x()) > std::abs(b.y() - a.y())) b.setY(a.y()); else b.setX(a.x()); }
            const QPointF d = inLayer(b) - inLayer(a);
            writePoints([&](BezPoint p, int) { p.p += d; return p; }, m_drag == Drag::Shape ? QSet<int>() : m_app.selectedPoints);
            break;
        }
        case Drag::HandleIn:
        case Drag::HandleOut: {
            if (!l || !m_moved) break;
            const QPointF v = inLayer(img);
            const bool in = m_drag == Drag::HandleIn, split = mods & Qt::AltModifier;
            writePoints([&](BezPoint p, int) {
                QPointF &a = in ? p.in : p.out, &b = in ? p.out : p.in;
                const double lb = std::hypot(b.x(), b.y());
                // Opposite handles stay in line unless Alt is held or the point was already a cusp.
                const QPointF oa = a;
                const double cr = oa.x() * b.y() - oa.y() * b.x(), dt = QPointF::dotProduct(oa, b);
                const bool smooth = lb > 0 && dt < 0 && std::abs(cr) < 0.05 * std::abs(dt);
                a = v - p.p;
                if (const double la = std::hypot(a.x(), a.y()); smooth && !split && la > 1e-6) b = -a * (lb / la);
                return p;
            }, {m_index});
            break;
        }
        case Drag::Move:
        case Drag::Scale:
        case Drag::Rotate: {
            if (!l || !m_moved) break;
            const QPointF a = toImage(m_press), c = m_startBounds.center();
            QTransform x;
            if (m_drag == Drag::Move) x.translate(img.x() - a.x(), img.y() - a.y());
            else if (m_drag == Drag::Rotate) {
                double ang = QLineF(c, a).angleTo(QLineF(c, img));
                if (mods & Qt::ShiftModifier) ang = std::round(ang / 15) * 15;
                x.translate(c.x(), c.y());
                x.rotate(-ang);
                x.translate(-c.x(), -c.y());
            } else {
                const auto hs = boxHandles(m_startBounds);
                const QPointF h = hs[m_handle], o = mods & Qt::AltModifier ? c : hs[(m_handle + 4) % 8];
                double sx = std::abs(h.x() - o.x()) > 1e-6 ? (img.x() - o.x()) / (h.x() - o.x()) : 1;
                double sy = std::abs(h.y() - o.y()) > 1e-6 ? (img.y() - o.y()) / (h.y() - o.y()) : 1;
                if (m_handle % 2) (m_handle % 4 == 1 ? sx : sy) = 1;
                else if (mods & Qt::ShiftModifier) sx = sy = std::max(sx, sy);
                if (std::abs(sx) < 0.01 || std::abs(sy) < 0.01) break;
                x.translate(o.x(), o.y());
                x.scale(sx, sy);
                x.translate(-o.x(), -o.y());
            }
            const QTransform t = layerToImage(*l, m_app.frame());
            const QTransform full = t * x * t.inverted();
            writePoints([&](BezPoint p, int) {
                const QPointF q = full.map(p.p);
                p.in = full.map(p.p + p.in) - q;
                p.out = full.map(p.p + p.out) - q;
                p.p = q;
                return p;
            }, m_app.selectedPoints.size() >= 2 ? m_app.selectedPoints : QSet<int>());
            break;
        }
        default: break;
    }
    m_last = w;
    update();
}

void Viewer::mouseReleaseEvent(QMouseEvent* e) {
    const Drag d = m_drag;
    m_drag = Drag::None;
    const QPointF a = toImage(m_press), b = toImage(e->position());
    const QRectF r = QRectF(a, b).normalized();
    switch (d) {
        case Drag::Stroke: {
            const Stroke s{m_stroke, m_app.brushRadius, !m_pressRemoves, m_app.tool() == Tool::Paint};
            m_stroke.clear();
            m_app.editPrompts(s.paint ? (s.positive ? "Paint mask" : "Erase mask") : (s.positive ? "Include brush" : "Exclude brush"), [&](FramePrompts& p) { p.strokes.push_back(s); });
            break;
        }
        case Drag::Box:
            if (r.width() * m_zoom < 4 || r.height() * m_zoom < 4) break;
            if (m_app.tool() == Tool::Box) m_app.editPrompts("Select box", [&](FramePrompts& p) { p.box = r & QRectF(QPointF(), QSizeF(imageSize())); });
            else if (m_app.tool() == Tool::Rect) m_app.addSpline(shape::rectangle(r, m_app.frame()), "Rectangle");
            else m_app.addSpline(shape::ellipse(r, m_app.frame()), "Ellipse");
            break;
        case Drag::Marquee: {
            QSet<int> hit;
            if (const Layer* l = m_app.selectedLayer(); l && l->kind == LayerKind::Spline && m_moved) {
                const QTransform t = layerToImage(*l, m_app.frame());
                const auto pts = l->spline.at(m_app.frame());
                for (int i = 0; i < pts.size(); ++i)
                    if (r.contains(t.map(pts[i].p))) hit.insert(i);
            }
            if (e->modifiers() & Qt::ShiftModifier) hit += m_app.selectedPoints;
            m_app.selectedPoints = hit;
            m_app.pointsSelected();
            break;
        }
        case Drag::Points: case Drag::Shape: case Drag::HandleIn: case Drag::HandleOut: case Drag::Move: case Drag::Scale: case Drag::Rotate: case Drag::Tracker:
            if (m_moved) m_app.doc.endGesture();
            else m_app.doc.cancelGesture();
            break;
        default: break;
    }
    updateCursor();
    update();
}

void Viewer::mouseDoubleClickEvent(QMouseEvent* e) {
    if (m_app.tool() != Tool::Select) return mousePressEvent(e);
    const Hit h = hitTest(e->position());
    if (h.kind != Hit::Point || e->button() != Qt::LeftButton) return;
    m_app.editLayer("Smooth or corner", [&, f = m_app.frame()](Layer& l) {  // toggles between the two
        const auto pts = l.spline.at(f);
        const int n = pts.size();
        BezPoint p = pts[h.index];
        if (!p.in.isNull() || !p.out.isNull()) p.in = p.out = {};
        else {
            const QPointF a = pts[(h.index + n - 1) % n].p, b = pts[(h.index + 1) % n].p, d = (b - a) / std::max(1e-6, QLineF(a, b).length());
            p.in = -d * (QLineF(a, p.p).length() / 3);
            p.out = d * (QLineF(p.p, b).length() / 3);
        }
        shape::setPoint(l.spline, h.index, f, p, m_app.autoKey);
    });
}
void Viewer::finishPen(bool closed) {
    if (m_pen.size() >= 2) {
        Spline s;
        s.closed = closed && m_pen.size() > 2;
        for (auto& b : m_pen) s.points.push_back({{{m_app.frame(), b}}});
        m_pen.clear();
        m_app.addSpline(s, s.closed ? "Shape" : "Stroke");
    }
    m_pen.clear();
    update();
}
void Viewer::cancelTool() {
    m_pen.clear();
    m_stroke.clear();
    if (m_drag != Drag::None && m_app.doc.inGesture()) m_moved ? m_app.doc.endGesture() : m_app.doc.cancelGesture();
    m_drag = Drag::None;
    if (!m_app.selectedPoints.isEmpty()) {
        m_app.selectedPoints.clear();
        m_app.pointsSelected();
    }
    update();
}
void Viewer::wheelEvent(QWheelEvent* e) {
    if (e->modifiers() & Qt::ShiftModifier) m_app.step(e->angleDelta().y() + e->angleDelta().x() > 0 ? -1 : 1);
    else zoomAt(e->position(), std::pow(1.0015, e->angleDelta().y()));
}
void Viewer::leaveEvent(QEvent*) {
    m_hover = false;
    update();
}
void Viewer::dragEnterEvent(QDragEnterEvent* e) { if (e->mimeData()->hasUrls()) e->acceptProposedAction(); }
void Viewer::dropEvent(QDropEvent* e) {
    QStringList l;
    for (auto& u : e->mimeData()->urls())
        if (u.isLocalFile()) l << u.toLocalFile();
    emit filesDropped(l);
}
}  // namespace roto
