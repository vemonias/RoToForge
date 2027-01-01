#include "ui/Timeline.h"
#include <QContextMenuEvent>
#include <QMenu>
#include <QPainter>
#include "mask/Shape.h"
#include "ui/Theme.h"

namespace roto {

Timeline::Timeline(App& a, QWidget* p) : QWidget(p), m_app(a) {
    setMouseTracking(true);
    connect(&a, &App::frameChanged, this, [this](int f) {
        if (m_app.playing() && !m_fitted && (f < m_left || xOf(f) > width() - 20)) m_left = f, clampView();
        update();
    });
    connect(&a, &App::selectionChanged, this, qOverload<>(&Timeline::update));
    connect(&a, &App::suspectsChanged, this, qOverload<>(&Timeline::update));
    connect(&a.doc, &Document::layersChanged, this, qOverload<>(&Timeline::update));
    connect(&a.doc, &Document::frameDataChanged, this, qOverload<>(&Timeline::update));
    connect(&a.doc, &Document::clipsChanged, this, qOverload<>(&Timeline::update));
    connect(&a.doc, &Document::activeClipChanged, this, &Timeline::fit);
    connect(&a.frames, &FrameServer::frameReady, this, qOverload<>(&Timeline::update));
}
void Timeline::fit() {
    auto* c = m_app.doc.clip();
    m_fitted = true;
    m_left = 0;
    m_scroll = 0;
    if (c) m_scale = std::max(0.01, double(width() - kHeader - 16) / std::max(1, c->media.frameCount));
    update();
}
void Timeline::resizeEvent(QResizeEvent*) { m_fitted ? fit() : clampView(); }
void Timeline::clampView() {
    auto* c = m_app.doc.clip();
    if (!c) return;
    const double lo = double(width() - kHeader - 16) / c->media.frameCount;
    m_scale = std::clamp(m_scale, std::min(lo, 40.0), 60.0);
    m_left = std::clamp(m_left, 0.0, std::max(0.0, c->media.frameCount - (width() - kHeader - 16) / m_scale));
    m_scroll = std::clamp(m_scroll, 0, std::max(0, int(rows().size()) * kRow + kRuler + 8 - height()));
    update();
}
QVector<int> Timeline::rows() const {
    QVector<int> r;
    if (auto* c = m_app.doc.clip()) {
        // The same order as the layer list: groups above their contents.
        std::function<void(const QString&, int)> add = [&](const QString& parent, int depth) {
            for (int i = c->layers.size() - 1; i >= 0 && depth < 32; --i)
                if (c->layers[i].parentId == parent) {
                    r << i;
                    if (c->layers[i].kind == LayerKind::Group) add(c->layers[i].id, depth + 1);
                }
        };
        add({}, 0);
    }
    return r;
}

void Timeline::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.fillRect(rect(), theme::bg0);
    auto* c = m_app.doc.clip();
    if (!c) {
        p.setPen(theme::dim);
        p.drawText(rect(), Qt::AlignCenter, "Import a clip to see its timeline");
        return;
    }
    const int n = c->media.frameCount, w = width();
    const int f0 = std::max(0, int(m_left) - 1), f1 = std::min(n - 1, int(frameAt(w)) + 1);
    const double cell = std::max(1.0, m_scale);
    p.setClipRect(kHeader, kRuler, w - kHeader, height());
    p.fillRect(QRect(QPoint(xOf(c->inFrame), kRuler), QPoint(xOf(c->outFrame + 1), height())), theme::bg1);

    // Layer tracks. Where several frames share a pixel, one rectangle per pixel column is enough.
    const auto rs = rows();
    const int stepF = std::max(1, int(1 / m_scale));
    for (int r = 0; r < rs.size(); ++r) {
        const Layer& l = c->layers[rs[r]];
        const int y = rowY(r);
        if (y > height() || y + kRow < kRuler) continue;
        if (l.id == m_app.selected()) p.fillRect(kHeader, y, w, kRow, QColor(77, 159, 255, 22));
        p.setPen(theme::bg3);
        p.drawLine(kHeader, y + kRow - 1, w, y + kRow - 1);
        QColor body = l.color;
        body.setAlpha(l.visible ? 120 : 45);
        const QRectF bar(0, y + 7, 0, kRow - 14);
        if (l.kind == LayerKind::Object) {
            for (int f = f0; f <= f1; f += stepF) {
                if (!l.masks.contains(f)) continue;
                p.fillRect(QRectF(xOf(f), bar.y(), cell + 0.5, bar.height()), l.stale.contains(f) ? QColor(240, 168, 58, 130) : body);
            }
        } else if (l.kind == LayerKind::Spline) {
            const int x0 = xOf(0), x1 = xOf(n);
            QColor faint = l.color;
            faint.setAlpha(l.visible ? 45 : 20);
            p.fillRect(QRectF(x0, bar.y(), x1 - x0, bar.height()), faint);
            for (int f = f0; f <= f1; f += stepF)
                if (l.track.contains(f)) p.fillRect(QRectF(xOf(f), bar.bottom() - 3, cell + 0.5, 3), QColor(0xf0, 0xc8, 0x3a));
        }
        for (int f : m_app.suspects(l.id).keys())
            if (f >= f0 && f <= f1) p.fillRect(QRectF(xOf(f), y + 2, std::max(2.0, cell - 1), 4), theme::bad);
        QSet<int> keys = l.spline.keyFrames();
        for (int f : l.prompts.keys()) keys.insert(f);
        p.setRenderHint(QPainter::Antialiasing);
        for (int f : keys) {
            if (f < f0 || f > f1) continue;
            const QPointF k(xOf(f + 0.5), y + kRow / 2.0);
            const double s = f == m_app.frame() ? 6 : 4.5;
            const QPolygonF d({k + QPointF(0, -s), k + QPointF(s, 0), k + QPointF(0, s), k + QPointF(-s, 0)});
            p.setPen(QPen(theme::bg0, 1));
            p.setBrush(f == m_app.frame() ? QColor(Qt::white) : l.color.lighter(130));
            p.drawPolygon(d);
        }
        p.setRenderHint(QPainter::Antialiasing, false);
    }
    p.setClipping(false);

    // Headers
    p.fillRect(0, kRuler, kHeader, height(), theme::bg1);
    for (int r = 0; r < rs.size(); ++r) {
        const Layer& l = c->layers[rs[r]];
        const int y = rowY(r);
        if (y + kRow < kRuler || y > height()) continue;
        if (l.id == m_app.selected()) p.fillRect(0, y, kHeader, kRow, QColor(0x26, 0x43, 0x6b));
        int depth = 0;
        for (const Layer* q = c->layer(l.parentId); q && depth < 8; q = c->layer(q->parentId)) ++depth;
        p.fillRect(0, y, 3, kRow - 1, l.color);
        p.setPen(l.visible ? theme::text : theme::dim);
        p.drawText(QRect(12 + depth * 12, y, kHeader - 18 - depth * 12, kRow), Qt::AlignVCenter, p.fontMetrics().elidedText(l.name, Qt::ElideRight, kHeader - 18 - depth * 12));
    }
    if (rs.isEmpty()) {
        p.setPen(theme::dim);
        p.drawText(QRect(kHeader, kRuler, w - kHeader, height() - kRuler), Qt::AlignCenter, m_app.mode() == Mode::Simple ? "Click an object in the viewer to start a mask" : "Draw a shape in the viewer to start a mask");
    }

    // Ruler
    p.fillRect(0, 0, w, kRuler, theme::bg2);
    p.fillRect(QRect(QPoint(std::max(kHeader, xOf(c->inFrame)), 0), QPoint(xOf(c->outFrame + 1), kRuler - 1)), theme::bg3);
    static const int steps[] = {1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 50000};
    int step = 50000;
    for (int s : steps)
        if (s * m_scale >= 54) { step = s; break; }
    QFont small = font();
    small.setPixelSize(10);
    p.setFont(small);
    for (int f = f0 / step * step; f <= f1; f += step) {
        const int x = xOf(f);
        if (x < kHeader) continue;
        p.setPen(theme::line.lighter(130));
        p.drawLine(x, 18, x, kRuler - 4);
        p.setPen(theme::dim);
        p.drawText(x + 3, 14, QString::number(f));
    }
    for (int f = f0; f <= f1; f += stepF)  // decoded and in memory
        if (const int x = xOf(f); x >= kHeader && m_app.frames.has(f, m_app.effectiveDiv())) p.fillRect(QRectF(x, kRuler - 3, cell + 0.5, 2), theme::good);
    p.setPen(QPen(theme::accent, 2));
    for (int x : {xOf(c->inFrame), xOf(c->outFrame + 1)})
        if (x >= kHeader) p.drawLine(x, 2, x, kRuler - 2);
    p.fillRect(0, 0, kHeader, kRuler, theme::bg2);
    p.setPen(theme::text);
    p.setFont(font());
    const int fps = std::max(1, int(std::lround(c->media.fps()))), cur = m_app.frame();
    p.drawText(QRect(12, 0, kHeader - 12, kRuler), Qt::AlignVCenter, QString("%1:%2:%3:%4   %5").arg(cur / fps / 3600, 2, 10, QChar('0')).arg(cur / fps / 60 % 60, 2, 10, QChar('0')).arg(cur / fps % 60, 2, 10, QChar('0')).arg(cur % fps, 2, 10, QChar('0')).arg(cur));

    // Playhead
    const int x = xOf(cur + 0.5);
    if (x >= kHeader) {
        p.setRenderHint(QPainter::Antialiasing);
        p.setPen(QPen(theme::bad, 1.4));
        p.drawLine(x, 12, x, height());
        p.setBrush(theme::bad);
        p.setPen(Qt::NoPen);
        p.drawPolygon(QPolygonF({QPointF(x - 6, 4), QPointF(x + 6, 4), QPointF(x + 6, 11), QPointF(x, 18), QPointF(x - 6, 11)}));
    }
}

int Timeline::keyAt(const Layer& l, double x) const {
    QSet<int> keys = l.spline.keyFrames();
    for (int f : l.prompts.keys()) keys.insert(f);
    int best = -1;
    for (int f : keys)
        if (std::abs(xOf(f + 0.5) - x) <= 6 && (best < 0 || std::abs(xOf(f + 0.5) - x) < std::abs(xOf(best + 0.5) - x))) best = f;
    return best;
}
void Timeline::mousePressEvent(QMouseEvent* e) {
    auto* c = m_app.doc.clip();
    if (!c) return;
    m_last = e->pos();
    const double x = e->position().x();
    if (e->button() == Qt::MiddleButton) { m_drag = Drag::Pan; return; }
    if (e->button() != Qt::LeftButton) return;
    const auto rs = rows();
    const int row = e->pos().y() < kRuler ? -1 : (e->pos().y() - kRuler + m_scroll) / kRow;
    if (row >= 0 && row < rs.size()) {
        const Layer& l = c->layers[rs[row]];
        m_app.select(l.id);
        if (x < kHeader) return;
        if (const int k = keyAt(l, x); k >= 0) {
            m_keyFrame = k;
            m_app.step(0);
            m_app.setFrame(k);
            // Shape keys can be dragged in time. Object prompts describe one picture, so they stay put.
            if (l.kind == LayerKind::Spline && !l.locked) {
                m_drag = Drag::Key;
                m_app.doc.beginGesture("Move keyframe");
            }
            return;
        }
    }
    if (x < kHeader - 6) return;
    if (row < 0 && std::abs(x - xOf(c->inFrame)) < 5) { m_drag = Drag::In; return; }
    if (row < 0 && std::abs(x - xOf(c->outFrame + 1)) < 5) { m_drag = Drag::Out; return; }
    m_drag = Drag::Scrub;
    m_app.pause();
    m_app.setFrame(int(frameAt(x)));
}
void Timeline::mouseMoveEvent(QMouseEvent* e) {
    auto* c = m_app.doc.clip();
    if (!c) return;
    const int f = std::clamp(int(std::floor(frameAt(e->position().x()))), 0, c->media.frameCount - 1);
    switch (m_drag) {
        case Drag::Scrub: m_app.setFrame(f); break;
        case Drag::In: m_app.doc.setClipRange(std::min(f, c->outFrame), c->outFrame); break;
        case Drag::Out: m_app.doc.setClipRange(c->inFrame, std::max(f, c->inFrame)); break;
        case Drag::Pan:
            m_left -= (e->pos().x() - m_last.x()) / m_scale;
            m_scroll -= e->pos().y() - m_last.y();
            m_fitted = false;
            clampView();
            break;
        case Drag::Key:
            if (f == m_keyFrame) break;
            if (auto* l = m_app.selectedLayer(); l && !l->spline.keyFrames().contains(f)) {  // never land on another key
                m_app.doc.gesture([&, id = l->id](Clip& k) { shape::moveKey(k.layer(id)->spline, m_keyFrame, f); });
                m_keyFrame = f;
                m_app.setFrame(f);
            }
            break;
        case Drag::None: {
            const bool edge = e->pos().y() < kRuler && e->pos().x() >= kHeader && (std::abs(e->pos().x() - xOf(c->inFrame)) < 5 || std::abs(e->pos().x() - xOf(c->outFrame + 1)) < 5);
            setCursor(edge ? Qt::SizeHorCursor : Qt::ArrowCursor);
        }
    }
    m_last = e->pos();
}
void Timeline::mouseReleaseEvent(QMouseEvent*) {
    if (m_drag == Drag::Key) m_app.doc.endGesture();
    m_drag = Drag::None;
}
void Timeline::wheelEvent(QWheelEvent* e) {
    if (!m_app.doc.clip()) return;
    const double d = e->angleDelta().y();
    if (e->modifiers() & Qt::ShiftModifier) m_left -= (d + e->angleDelta().x()) / m_scale / 2;
    else if (e->modifiers() & Qt::ControlModifier) m_scroll -= int(d / 4);
    else {
        const double f = frameAt(e->position().x());
        m_scale *= std::pow(1.0015, d);
        clampView();
        m_left = f - (e->position().x() - kHeader) / m_scale;
    }
    m_fitted = false;
    clampView();
}
void Timeline::contextMenuEvent(QContextMenuEvent* e) {
    auto* c = m_app.doc.clip();
    if (!c) return;
    const int f = std::clamp(int(frameAt(e->x())), 0, c->media.frameCount - 1);
    QMenu m(this);
    const auto rs = rows();
    const int row = e->y() < kRuler ? -1 : (e->y() - kRuler + m_scroll) / kRow;
    const Layer* l = row >= 0 && row < rs.size() ? &c->layers[rs[row]] : nullptr;
    if (l) m_app.select(l->id);
    if (l && l->kind == LayerKind::Spline && e->x() >= kHeader) {
        const int k = keyAt(*l, e->x());
        if (k >= 0) {
            m.addAction("Delete keyframe", this, [this, k] { m_app.editLayer("Remove keyframe", [k](Layer& x) { shape::removeKey(x.spline, k); }); });
            QMenu* i = m.addMenu("Interpolation after this key");
            const std::pair<const char*, Interp> kinds[] = {{"Smooth", Interp::Smooth}, {"Linear", Interp::Linear}, {"Hold", Interp::Hold}};
            for (auto& [n, v] : kinds) i->addAction(n, this, [this, k, v = v] { m_app.editLayer("Keyframe interpolation", [k, v](Layer& x) { shape::setInterp(x.spline, k, v); }); });
        } else {
            m.addAction("Add keyframe here", this, [this, f] { m_app.editLayer("Set keyframe", [f](Layer& x) { shape::setKeyAll(x.spline, f); }); });
        }
        m.addSeparator();
    } else if (l && l->kind == LayerKind::Object && e->x() >= kHeader) {
        if (const int k = keyAt(*l, e->x()); k >= 0) m.addAction("Clear selection on this frame", this, [this, k] { m_app.setFrame(k); m_app.clearPromptsOnFrame(); });
        m.addSeparator();
    }
    m.addAction("Set in point here", this, [this, f, c] { m_app.doc.setClipRange(f, std::max(f, c->outFrame)); });
    m.addAction("Set out point here", this, [this, f, c] { m_app.doc.setClipRange(std::min(f, c->inFrame), f); });
    m.addAction("Reset range", this, [this, c] { m_app.doc.setClipRange(0, c->media.frameCount - 1); });
    m.addAction("Zoom to fit", this, &Timeline::fit);
    m.exec(e->globalPos());
}
}  // namespace roto
