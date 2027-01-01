// Small shared controls.
#pragma once
#include <QDoubleSpinBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QPropertyAnimation>
#include <QPushButton>
#include <QSlider>
#include <QVBoxLayout>
#include "ui/Theme.h"

namespace roto {

// Label, slider and number field for one value. valueEdited fires only for user changes.
class ValueRow : public QWidget {
    Q_OBJECT
public:
    ValueRow(const QString& label, double lo, double hi, int decimals, double def, const QString& suffix = {}, QWidget* parent = nullptr) : QWidget(parent), m_lo(lo), m_hi(hi), m_def(def) {
        auto* h = new QHBoxLayout(this);
        h->setContentsMargins(0, 0, 0, 0);
        m_label = new QLabel(label);
        m_label->setFixedWidth(84);
        m_label->setToolTip("Double-click to reset");
        m_label->installEventFilter(this);
        m_slider = new QSlider(Qt::Horizontal);
        m_slider->setRange(0, 1000);
        m_spin = new QDoubleSpinBox;
        m_spin->setRange(lo, hi);
        m_spin->setDecimals(decimals);
        m_spin->setSuffix(suffix);
        m_spin->setFixedWidth(64);
        m_spin->setKeyboardTracking(false);
        h->addWidget(m_label);
        h->addWidget(m_slider, 1);
        h->addWidget(m_spin);
        setValue(def);
        connect(m_slider, &QSlider::valueChanged, this, [this](int v) { change(m_lo + (m_hi - m_lo) * v / 1000.0); });
        connect(m_spin, &QDoubleSpinBox::valueChanged, this, [this](double v) { change(v); });
    }
    void setValue(double v) {
        m_quiet = true;
        m_spin->setValue(v);
        m_slider->setValue(int(std::lround((v - m_lo) / (m_hi - m_lo) * 1000)));
        m_quiet = false;
    }
    double value() const { return m_spin->value(); }
signals:
    void valueEdited(double v);

protected:
    bool eventFilter(QObject* o, QEvent* e) override {
        if (o == m_label && e->type() == QEvent::MouseButtonDblClick) change(m_def);
        return QWidget::eventFilter(o, e);
    }

private:
    void change(double v) {
        if (m_quiet) return;
        setValue(v);
        emit valueEdited(m_spin->value());
    }
    double m_lo, m_hi, m_def;
    bool m_quiet = false;
    QLabel* m_label;
    QSlider* m_slider;
    QDoubleSpinBox* m_spin;
};

// Collapsible titled group.
class Section : public QWidget {
    Q_OBJECT
public:
    explicit Section(const QString& title, QWidget* parent = nullptr) : QWidget(parent) {
        auto* v = new QVBoxLayout(this);
        v->setContentsMargins(0, 0, 0, 0);
        v->setSpacing(0);
        m_head = new QPushButton(theme::icon("chevrondown", theme::dim), title);
        m_head->setObjectName("sectionHeader");
        m_head->setIconSize({12, 12});
        m_body = new QWidget;
        body = new QVBoxLayout(m_body);
        body->setContentsMargins(12, 10, 12, 12);
        body->setSpacing(8);
        v->addWidget(m_head);
        v->addWidget(m_body);
        connect(m_head, &QPushButton::clicked, this, [this] { setOpen(!m_open); });
    }
    void setOpen(bool open) {
        if (open == m_open) return;
        m_open = open;
        m_head->setIcon(theme::icon(open ? "chevrondown" : "chevron", theme::dim));
        auto* a = new QPropertyAnimation(m_body, "maximumHeight", this);
        a->setDuration(140);
        a->setEasingCurve(QEasingCurve::OutCubic);
        a->setStartValue(open ? 0 : m_body->height());
        a->setEndValue(open ? m_body->sizeHint().height() : 0);
        connect(a, &QPropertyAnimation::finished, this, [this] { if (m_open) m_body->setMaximumHeight(QWIDGETSIZE_MAX); });
        a->start(QAbstractAnimation::DeleteWhenStopped);
    }
    QVBoxLayout* body;

private:
    QPushButton* m_head;
    QWidget* m_body;
    bool m_open = true;
};

inline QWidget* labelled(const QString& text, QWidget* w) {
    auto* r = new QWidget;
    auto* h = new QHBoxLayout(r);
    h->setContentsMargins(0, 0, 0, 0);
    auto* l = new QLabel(text);
    l->setFixedWidth(84);
    h->addWidget(l);
    h->addWidget(w, 1);
    return r;
}
inline QLabel* dimLabel(const QString& t) {
    auto* l = new QLabel(t);
    l->setObjectName("dim");
    l->setWordWrap(true);
    return l;
}
}  // namespace roto
