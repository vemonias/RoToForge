#include "ai/Backend.h"
#include <opencv2/imgproc.hpp>
#include <QDir>
#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLineF>

namespace roto {

QVector<ModelEntry> findModels(const QStringList& roots) {
    QVector<ModelEntry> r;
    QSet<QString> seen;
    for (auto& root : roots) {
        QDir d(root);
        for (const QString& sub : d.entryList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::Name)) {
            const QString dir = QDir(d.filePath(sub)).canonicalPath();
            QFile f(dir + "/model.json");
            if (seen.contains(dir) || !f.open(QIODevice::ReadOnly)) continue;
            seen.insert(dir);
            r.push_back({dir, QJsonDocument::fromJson(f.readAll())["name"].toString(sub)});
        }
    }
    return r;
}

std::unique_ptr<SegmentationBackend> createBackend(const AiOptions& o) {
    if (o.modelDir.isEmpty()) return createClassic();
    QFile f(o.modelDir + "/model.json");
    if (!f.open(QIODevice::ReadOnly)) throw std::runtime_error("The model folder has no model.json");
    const QString kind = QJsonDocument::fromJson(f.readAll())["backend"].toString();
    if (kind == "sam2") return createSam2(o);
    throw std::runtime_error("Unknown model type: " + kind.toStdString());
}

void confineSoftness(cv::Mat& field) {
    const cv::Mat inside = field >= 128, k = cv::getStructuringElement(cv::MORPH_RECT, {3, 3});
    cv::Mat core, near;
    cv::erode(inside, core, k);
    cv::dilate(inside, near, k);
    cv::Mat t = cv::max(field, 160);
    t.copyTo(field, core);
    t = cv::min(field, 96);
    t.copyTo(field, near == 0);
}

QVector<PromptPoint> promptPoints(const FramePrompts& p, int maxPerStroke) {
    QVector<PromptPoint> r = p.points;
    for (auto& s : p.strokes) {
        if (s.paint || s.pts.isEmpty()) continue;
        double len = 0;
        for (int i = 1; i < s.pts.size(); ++i) len += QLineF(s.pts[i - 1], s.pts[i]).length();
        const int n = std::clamp(int(len / std::max(8.0, s.radius * 1.5)) + 1, 1, maxPerStroke);
        for (int k = 0; k < n; ++k) {
            double want = n == 1 ? len / 2 : len * (k + 0.5) / n;
            QPointF q = s.pts.last();
            for (int i = 1; i < s.pts.size(); ++i) {
                const QLineF seg(s.pts[i - 1], s.pts[i]);
                if (want <= seg.length()) { q = seg.length() > 0 ? seg.pointAt(want / seg.length()) : seg.p1(); break; }
                want -= seg.length();
            }
            r.push_back({q, s.positive});
        }
    }
    return r;
}
}  // namespace roto
