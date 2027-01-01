#include "project/ProjectFile.h"
#include <QDataStream>
#include <QDir>
#include <QFileInfo>
#include <QHash>
#include <QJsonArray>
#include <QJsonDocument>
#include <QSaveFile>
#include <mutex>
#include <opencv2/imgcodecs.hpp>
#include "media/VideoReader.h"

namespace roto {
namespace {
constexpr char kMagic[] = "ROTOFORGE";
constexpr quint32 kVersion = 1;

QJsonArray pt(QPointF p) { return {p.x(), p.y()}; }
QPointF pt(const QJsonValue& v) { return {v[0].toDouble(), v[1].toDouble()}; }
QJsonArray mat(const QTransform& t) { return {t.m11(), t.m12(), t.m13(), t.m21(), t.m22(), t.m23(), t.m31(), t.m32(), t.m33()}; }
QTransform mat(const QJsonValue& v) {
    return {v[0].toDouble(1), v[1].toDouble(), v[2].toDouble(), v[3].toDouble(), v[4].toDouble(1), v[5].toDouble(), v[6].toDouble(), v[7].toDouble(), v[8].toDouble(1)};
}
template <class E> E en(const QJsonValue& v, E last) { return E(std::clamp(v.toInt(), 0, int(last))); }

struct Blobs {
    QHash<const MaskField*, int> ids;
    QVector<MaskPtr> list;
    int add(const MaskPtr& m) {
        if (!m) return -1;
        auto it = ids.find(m.get());
        if (it != ids.end()) return *it;
        ids[m.get()] = int(list.size());
        list.push_back(m);
        return int(list.size()) - 1;
    }
    MaskPtr get(const QJsonValue& v) const { return list.value(v.toInt(-1)); }
};

QJsonObject toJson(const Layer& l, Blobs& b) {
    QJsonObject o{{"id", l.id}, {"name", l.name}, {"kind", int(l.kind)}, {"color", l.color.name()}, {"parent", l.parentId},
                  {"link", l.linkId}, {"visible", l.visible}, {"locked", l.locked}, {"op", int(l.op)}, {"invert", l.invert},
                  {"opacity", l.opacity}, {"feather", l.feather}, {"softness", l.softness}, {"expand", l.expand},
                  {"smooth", l.smooth}, {"refineRadius", l.refineRadius}, {"refineDetail", l.refineDetail},
                  {"temporalSmooth", l.temporalSmooth}, {"trackRef", l.trackRef}, {"gen", l.trackGeneration}};
    QJsonArray prompts, masks, stale, track, trackers, points;
    for (auto it = l.prompts.begin(); it != l.prompts.end(); ++it) {
        const FramePrompts& p = it.value();
        QJsonArray ps, ss;
        for (auto& q : p.points) ps.append(QJsonArray{q.pos.x(), q.pos.y(), q.positive});
        for (auto& s : p.strokes) {
            QJsonArray xy;
            for (auto& q : s.pts) xy.append(q.x()), xy.append(q.y());
            ss.append(QJsonObject{{"r", s.radius}, {"pos", s.positive}, {"paint", s.paint}, {"xy", xy}});
        }
        prompts.append(QJsonObject{{"f", it.key()}, {"points", ps}, {"strokes", ss}, {"base", b.add(p.base)},
                                   {"box", QJsonArray{p.box.x(), p.box.y(), p.box.width(), p.box.height()}}});
    }
    for (auto it = l.masks.begin(); it != l.masks.end(); ++it) masks.append(QJsonArray{it.key(), b.add(it.value())});
    for (int f : l.stale) stale.append(f);
    for (auto it = l.track.begin(); it != l.track.end(); ++it) track.append(QJsonArray{it.key(), mat(it.value())});
    for (auto& t : l.trackers) {
        QJsonArray k;
        for (auto it = t.pos.begin(); it != t.pos.end(); ++it) k.append(QJsonArray{it.key(), it->x(), it->y()});
        trackers.append(QJsonObject{{"id", t.id}, {"k", k}});
    }
    for (auto& p : l.spline.points) {
        QJsonArray k;
        for (auto it = p.keys.begin(); it != p.keys.end(); ++it)
            k.append(QJsonArray{it.key(), pt(it->p), pt(it->in), pt(it->out), int(it->interp), it->feather});
        points.append(k);
    }
    o["prompts"] = prompts;
    o["masks"] = masks;
    o["stale"] = stale;
    o["track"] = track;
    o["trackers"] = trackers;
    o["spline"] = QJsonObject{{"closed", l.spline.closed}, {"width", l.spline.strokeWidth}, {"points", points}};
    return o;
}
Layer layerFrom(const QJsonObject& o, const Blobs& b) {
    Layer l;
    l.id = o["id"].toString(l.id);
    l.name = o["name"].toString();
    l.kind = en(o["kind"], LayerKind::Spline);
    l.color = QColor(o["color"].toString("#4d9fff"));
    l.parentId = o["parent"].toString();
    l.linkId = o["link"].toString();
    l.visible = o["visible"].toBool(true);
    l.locked = o["locked"].toBool();
    l.op = en(o["op"], BlendOp::Difference);
    l.invert = o["invert"].toBool();
    l.opacity = o["opacity"].toDouble(1);
    l.feather = o["feather"].toDouble();
    l.softness = o["softness"].toDouble();
    l.expand = o["expand"].toDouble();
    l.smooth = o["smooth"].toDouble();
    l.refineRadius = o["refineRadius"].toDouble(6);
    l.refineDetail = o["refineDetail"].toDouble(0.5);
    l.temporalSmooth = o["temporalSmooth"].toDouble(0.3);
    l.trackRef = o["trackRef"].toInt();
    l.trackGeneration = o["gen"].toInt();
    for (const QJsonValue v : o["prompts"].toArray()) {
        FramePrompts p;
        for (const QJsonValue q : v["points"].toArray()) p.points.push_back({pt(q), q[2].toBool()});
        for (const QJsonValue s : v["strokes"].toArray()) {
            Stroke k;
            k.radius = s["r"].toDouble(10);
            k.positive = s["pos"].toBool();
            k.paint = s["paint"].toBool();
            const QJsonArray xy = s["xy"].toArray();
            for (int i = 0; i + 1 < xy.size(); i += 2) k.pts.push_back({xy[i].toDouble(), xy[i + 1].toDouble()});
            p.strokes.push_back(k);
        }
        const auto box = v["box"];
        p.box = QRectF(box[0].toDouble(), box[1].toDouble(), box[2].toDouble(), box[3].toDouble());
        p.base = b.get(v["base"]);
        l.prompts[v["f"].toInt()] = p;
    }
    for (const QJsonValue v : o["masks"].toArray())
        if (auto m = b.get(v[1])) l.masks[v[0].toInt()] = m;
    for (const QJsonValue v : o["stale"].toArray()) l.stale.insert(v.toInt());
    for (const QJsonValue v : o["track"].toArray()) l.track[v[0].toInt()] = mat(v[1]);
    for (const QJsonValue v : o["trackers"].toArray()) {
        TrackPoint t;
        t.id = v["id"].toString();
        for (const QJsonValue k : v["k"].toArray()) t.pos[k[0].toInt()] = {k[1].toDouble(), k[2].toDouble()};
        l.trackers.push_back(t);
    }
    l.spline.closed = o["spline"]["closed"].toBool(true);
    l.spline.strokeWidth = o["spline"]["width"].toDouble(12);
    for (const QJsonValue v : o["spline"]["points"].toArray()) {
        PointTrack t;
        for (const QJsonValue k : v.toArray()) t.keys[k[0].toInt()] = BezPoint{pt(k[1]), pt(k[2]), pt(k[3]), en(k[4], Interp::Hold), std::clamp(k[5].toDouble(), 0.0, 1000.0)};
        if (!t.keys.isEmpty()) l.spline.points.push_back(t);
    }
    return l;
}
QJsonArray layersJson(const QVector<Layer>& ls, Blobs& b) {
    QJsonArray a;
    for (auto& l : ls) a.append(toJson(l, b));
    return a;
}
QVector<Layer> layersFrom(const QJsonArray& a, const Blobs& b) {
    QVector<Layer> r;
    for (const QJsonValue v : a) r.push_back(layerFrom(v.toObject(), b));
    return r;
}
}  // namespace

bool ProjectFile::save(const Project& p, const QString& path, QString* error) {
    // One saver at a time: autosave and a manual save may overlap, and both fill the PNG cache.
    static std::mutex mutex;
    std::lock_guard guard(mutex);
    Blobs blobs;
    QJsonArray clips;
    const QDir dir = QFileInfo(path).absoluteDir();
    for (auto& c : p.clips) {
        const MediaInfo& m = c.media;
        QJsonArray versions;
        for (auto& v : c.versions) versions.append(QJsonObject{{"name", v.name}, {"when", v.when}, {"layers", layersJson(v.layers, blobs)}});
        clips.append(QJsonObject{
            {"id", c.id}, {"name", c.name}, {"in", c.inFrame}, {"out", c.outFrame}, {"layers", layersJson(c.layers, blobs)}, {"versions", versions},
            {"media", QJsonObject{{"path", m.path}, {"relative", dir.relativeFilePath(m.path)}, {"sequence", m.isSequence}, {"w", m.width}, {"h", m.height},
                                  {"frames", m.frameCount}, {"fpsNum", m.fpsNum}, {"fpsDen", m.fpsDen}, {"bits", m.bitDepth}, {"alpha", m.hasAlpha},
                                  {"audio", m.hasAudio}, {"float", m.isFloat}, {"codec", m.codec}, {"rotation", m.rotation},
                                  {"checked", c.checkedVersion}}}});
    }
    const QByteArray json = QJsonDocument(QJsonObject{{"clips", clips}, {"active", p.activeClip}}).toJson(QJsonDocument::Compact);
    QSaveFile f(path);
    if (!f.open(QIODevice::WriteOnly)) {
        if (error) *error = f.errorString();
        return false;
    }
    f.write(kMagic, sizeof kMagic - 1);
    QDataStream s(&f);
    s.setVersion(QDataStream::Qt_6_0);
    s << kVersion << qCompress(json, 6) << quint32(blobs.list.size());
    cv::parallel_for_({0, int(blobs.list.size())}, [&list = std::as_const(blobs.list)](const cv::Range& r) {
        for (int i = r.start; i < r.end; ++i) {
            const MaskField& m = *list[i];
            if (!m.png.isEmpty()) continue;
            std::vector<uchar> v;
            cv::imencode(".png", m.field, v, {cv::IMWRITE_PNG_COMPRESSION, 3});
            m.png = QByteArray(reinterpret_cast<char*>(v.data()), qsizetype(v.size()));
        }
    });
    for (auto& m : blobs.list) s << m->png;
    for (auto& m : blobs.list) s << m->confidence << m->picture;  // older versions of the app stop reading before this
    if (s.status() != QDataStream::Ok || !f.commit()) {
        if (error) *error = f.errorString();
        return false;
    }
    return true;
}

bool ProjectFile::load(const QString& path, Project& out, QString* error) {
    auto fail = [&](const QString& e) { if (error) *error = e; return false; };
    QFile f(path);
    if (!f.open(QIODevice::ReadOnly)) return fail(f.errorString());
    if (f.read(sizeof kMagic - 1) != kMagic) return fail("This is not a RotoForge project");
    QDataStream s(&f);
    s.setVersion(QDataStream::Qt_6_0);
    quint32 version = 0, count = 0;
    QByteArray z;
    s >> version;
    if (version > kVersion) return fail("This project was saved by a newer version of RotoForge");
    s >> z >> count;
    const QJsonDocument doc = QJsonDocument::fromJson(qUncompress(z));
    if (s.status() != QDataStream::Ok || !doc.isObject()) return fail("The project file is damaged");
    Blobs blobs;
    std::vector<MaskField> masks;
    for (quint32 i = 0; i < count; ++i) {
        QByteArray png;
        s >> png;
        if (s.status() != QDataStream::Ok) return fail("The project file is incomplete");
        masks.push_back(MaskField{{}, png, 1, {}});
    }
    cv::parallel_for_({0, int(masks.size())}, [&](const cv::Range& r) {
        for (int i = r.start; i < r.end; ++i)
            if (const QByteArray& png = masks[i].png; !png.isEmpty())
                masks[i].field = cv::imdecode(cv::Mat(1, int(png.size()), CV_8U, const_cast<char*>(png.constData())), cv::IMREAD_GRAYSCALE);
    });
    for (auto& m : masks)
        if (m.field.empty()) return fail("A mask in the project file is damaged");
    if (!f.atEnd())  // absent in older projects
        for (auto& m : masks) s >> m.confidence >> m.picture;
    if (s.status() != QDataStream::Ok) return fail("The project file is incomplete");
    for (auto& m : masks) blobs.list.push_back(std::make_shared<const MaskField>(std::move(m)));
    Project p;
    const QDir dir = QFileInfo(path).absoluteDir();
    for (const QJsonValue v : doc["clips"].toArray()) {
        Clip c;
        c.id = v["id"].toString(c.id);
        c.name = v["name"].toString();
        const auto o = v["media"];
        MediaInfo& m = c.media;
        m.path = o["path"].toString();
        // Projects keep working when they are moved together with their media.
        const QString rel = QDir::cleanPath(dir.absoluteFilePath(o["relative"].toString()));
        if (!QFile::exists(m.path) && QFile::exists(rel)) m.path = rel;
        m.version = VideoReader::fileVersion(m.path);
        m.isSequence = o["sequence"].toBool();
        m.width = o["w"].toInt();
        m.height = o["h"].toInt();
        m.frameCount = o["frames"].toInt();
        m.fpsNum = o["fpsNum"].toInt(25);
        m.fpsDen = std::max(1, o["fpsDen"].toInt(1));
        m.bitDepth = o["bits"].toInt(8);
        m.hasAlpha = o["alpha"].toBool();
        m.hasAudio = o["audio"].toBool();
        m.isFloat = o["float"].toBool();
        m.codec = o["codec"].toString();
        m.rotation = o["rotation"].toInt() & 3;  // projects from before this was read keep their sideways masks
        if (m.width <= 0 || m.height <= 0 || m.frameCount <= 0) return fail("The project file is damaged");
        c.checkedVersion = o["checked"].toString(m.version);
        c.inFrame = std::clamp(v["in"].toInt(), 0, m.frameCount - 1);
        c.outFrame = std::clamp(v["out"].toInt(), c.inFrame, m.frameCount - 1);
        c.layers = layersFrom(v["layers"].toArray(), blobs);
        for (const QJsonValue k : v["versions"].toArray()) c.versions.push_back({k["name"].toString(), k["when"].toString(), layersFrom(k["layers"].toArray(), blobs)});
        p.clips.push_back(c);
    }
    p.activeClip = doc["active"].toString();
    out = std::move(p);
    return true;
}
}  // namespace roto
