// AI models that can be added from inside the app. They are files of the GitHub release "models",
// named <model>--<file>, for example sam2.1-small-512--encoder.onnx.
#pragma once
#include <QVector>
#include "ui/Download.h"

namespace roto {
class ModelStore : public QObject {
    Q_OBJECT
public:
    struct File { QString name, sha256; QUrl url; qint64 size; };
    struct Model {
        QString id, name;
        qint64 size = 0;
        QVector<File> files;
    };
    ModelStore(const QUrl& url, const QString& folder, QObject* parent = nullptr);  // folder: where models are installed
    static QUrl defaultUrl();
    void list();
    const QVector<Model>& models() const { return m_models; }
    bool isInstalled(const Model& m) const;
    QString pathOf(const Model& m) const { return m_folder + "/" + m.id; }
    void install(const Model& m);
    void remove(const Model& m);
    void cancel();
signals:
    void listed();
    void progress(qint64 done, qint64 total);
    void installed(QString dir);
    void failed(QString why);
private:
    void next();
    QString partial() const { return m_folder + "/../model-download"; }  // outside the folder that is searched for models
    QUrl m_url;
    QString m_folder;
    QVector<Model> m_models;
    Model m_current;
    int m_file = 0;
    qint64 m_done = 0;
    Download m_get;
};
}  // namespace roto
