#include "ui/Dialogs.h"
#include <QCheckBox>
#include <QColorDialog>
#include <QComboBox>
#include <QDesktopServices>
#include <QDialogButtonBox>
#include <QDir>
#include <QFileDialog>
#include <QFormLayout>
#include <QGridLayout>
#include <QHeaderView>
#include <QJsonDocument>
#include <QKeySequenceEdit>
#include <QLabel>
#include <QLineEdit>
#include <QMessageBox>
#include <QProgressBar>
#include <QPushButton>
#include <QSet>
#include <QSpinBox>
#include <QTabWidget>
#include <QTableWidget>
#include <QTextBrowser>
#include <QTimer>
#include <QUrl>
#include "ui/Widgets.h"

namespace roto {

ExportDialog::ExportDialog(App& a, QWidget* p) : QDialog(p), m_app(a) {
    setWindowTitle("Export");
    setMinimumWidth(520);
    auto* f = new QFormLayout(this);
    f->setContentsMargins(20, 18, 20, 16);
    f->setVerticalSpacing(11);
    m_content = new QComboBox;
    m_content->addItem("Cut-out with transparency", int(ExportContent::Foreground));
    m_content->addItem("Matte only (black and white)", int(ExportContent::Matte));
    m_content->addItem("Cut-out over a colour", int(ExportContent::Composite));
    m_content->addItem("Original with mask overlay", int(ExportContent::Overlay));
    m_format = new QComboBox;
    for (auto& x : outputFormats()) m_format->addItem(x.label, x.id);
    m_note = dimLabel({});
    m_bits = new QComboBox;
    m_quality = new QSpinBox;
    m_quality->setRange(1, 100);
    m_start = new QSpinBox;
    m_start->setRange(0, 9999999);
    m_premult = new QCheckBox("Premultiply colour by alpha");
    m_audio = new QCheckBox("Copy the original audio");
    m_bg = new QPushButton;
    connect(m_bg, &QPushButton::clicked, this, [this] {
        const QColor c = QColorDialog::getColor(m_background, this);
        if (c.isValid()) m_background = c, sync();
    });
    m_range = new QComboBox;
    auto* c = a.doc.clip();
    m_range->addItem(QString("In to out (%1 to %2)").arg(c->inFrame).arg(c->outFrame));
    m_range->addItem(QString("Whole clip (%1 frames)").arg(c->media.frameCount));
    m_path = new QLineEdit;
    auto* browse = new QPushButton("Browse...");
    auto* row = new QHBoxLayout;
    row->addWidget(m_path, 1);
    row->addWidget(browse);
    connect(browse, &QPushButton::clicked, this, [this] {
        const auto* x = findFormat(m_format->currentData().toString());
        const QString s = QFileDialog::getSaveFileName(this, "Export to", m_path->text(), QString("%1 (*.%2)").arg(x->label, x->extension), nullptr, QFileDialog::DontConfirmOverwrite);
        if (!s.isEmpty()) m_path->setText(s), sync();
    });
    m_warn = new QLabel;
    m_warn->setWordWrap(true);
    m_warn->setStyleSheet("color: #f0a83a;");
    f->addRow("Content", m_content);
    f->addRow("Format", m_format);
    f->addRow("", m_note);
    f->addRow("Bit depth", m_bits);
    f->addRow("Quality", m_quality);
    f->addRow("First number", m_start);
    f->addRow("Colour", m_bg);
    f->addRow("", m_premult);
    f->addRow("", m_audio);
    f->addRow("Range", m_range);
    f->addRow("File", row);
    f->addRow(dimLabel(QString("%1 x %2 at %3 fps, same as the source").arg(c->media.width).arg(c->media.height).arg(c->media.fps(), 0, 'g', 5)));
    f->addRow(m_warn);

    auto* bb = new QDialogButtonBox;
    auto *save = bb->addButton("Save preset...", QDialogButtonBox::ActionRole), *open = bb->addButton("Load preset...", QDialogButtonBox::ActionRole);
    bb->addButton(QDialogButtonBox::Cancel);
    m_go = bb->addButton("Export", QDialogButtonBox::AcceptRole);
    m_go->setProperty("primary", true);
    f->addRow(bb);
    connect(bb, &QDialogButtonBox::accepted, this, &ExportDialog::accept);
    connect(bb, &QDialogButtonBox::rejected, this, &QDialog::reject);
    connect(save, &QPushButton::clicked, this, [this] {
        const QString n = QFileDialog::getSaveFileName(this, "Save preset", "export-preset.json", "Presets (*.json)");
        if (n.isEmpty()) return;
        QFile o(n);
        if (!o.open(QIODevice::WriteOnly) || o.write(QJsonDocument(settings().toJson()).toJson()) < 0) QMessageBox::warning(this, "Export", "The preset could not be saved: " + o.errorString());
    });
    connect(open, &QPushButton::clicked, this, [this] {
        const QString n = QFileDialog::getOpenFileName(this, "Load preset", {}, "Presets (*.json)");
        QFile i(n);
        if (n.isEmpty() || !i.open(QIODevice::ReadOnly)) return;
        const auto d = QJsonDocument::fromJson(i.readAll());
        if (!d.isObject()) { QMessageBox::warning(this, "Export", "This is not an export preset."); return; }
        ExportSettings s = settings();
        s.applyPreset(d.object());
        load(s);
    });
    connect(m_format, &QComboBox::currentIndexChanged, this, [this] {
        const auto* x = findFormat(m_format->currentData().toString());
        m_bits->clear();
        for (int b : x->bitDepths) m_bits->addItem(b == 32 ? "32 bit float" : x->id == "exr" ? "16 bit half float" : QString("%1 bit").arg(b), b);
        if (x->id == "exr") m_premult->setChecked(true);  // what compositing tools expect of EXR
        const QFileInfo fi(m_path->text());
        if (!m_path->text().isEmpty()) m_path->setText(fi.dir().filePath(fi.completeBaseName() + "." + x->extension));
        sync();
    });
    connect(m_content, &QComboBox::currentIndexChanged, this, &ExportDialog::sync);
    connect(m_range, &QComboBox::currentIndexChanged, this, &ExportDialog::sync);
    connect(m_path, &QLineEdit::textChanged, this, &ExportDialog::sync);

    ExportSettings s;
    s.applyPreset(QJsonDocument::fromJson(a.settings.value("lastExport").toByteArray()).object());
    if (!findFormat(s.formatId)) s.formatId = outputFormats().first().id;
    const QString dir = a.settings.value("exportDir", QFileInfo(c->media.path).absolutePath()).toString();
    m_path->setText(QDir(dir).filePath(a.exportName() + "." + findFormat(s.formatId)->extension));
    load(s);
}
void ExportDialog::load(const ExportSettings& s) {
    const int i = m_format->findData(s.formatId);
    if (i < 0) { QMessageBox::warning(this, "Export", "The preset's format is not available on this computer."); return; }
    m_format->setCurrentIndex(i);
    emit m_format->currentIndexChanged(i);
    m_content->setCurrentIndex(m_content->findData(int(s.content)));
    if (const int b = m_bits->findData(s.bitDepth); b >= 0) m_bits->setCurrentIndex(b);
    m_quality->setValue(s.quality);
    m_start->setValue(s.startNumber);
    m_premult->setChecked(s.premultiplied);
    m_audio->setChecked(s.audio);
    m_background = s.background;
    sync();
}
ExportSettings ExportDialog::settings() const {
    ExportSettings s;
    auto* c = m_app.doc.clip();
    s.path = m_path->text().trimmed();
    s.formatId = m_format->currentData().toString();
    s.content = ExportContent(m_content->currentData().toInt());
    s.bitDepth = m_bits->currentData().toInt();
    s.quality = m_quality->value();
    s.startNumber = m_start->value();
    s.premultiplied = m_premult->isChecked();
    s.audio = m_audio->isChecked();
    s.background = m_background;
    s.first = m_range->currentIndex() ? 0 : c->inFrame;
    s.last = m_range->currentIndex() ? c->media.frameCount - 1 : c->outFrame;
    return s;
}
void ExportDialog::sync() {
    const auto* x = findFormat(m_format->currentData().toString());
    const ExportSettings s = settings();
    auto* c = m_app.doc.clip();
    m_note->setText(x->note);
    auto* f = static_cast<QFormLayout*>(layout());
    auto show = [&](QWidget* w, bool on) { f->setRowVisible(w, on); };
    static const QStringList lossy{"vp9", "jpeg"};
    show(m_bits, m_bits->count() > 1);
    show(m_quality, lossy.contains(x->id) || x->id.startsWith("h26") || x->id.startsWith("hevc"));
    show(m_start, x->isSequence);
    show(m_bg, s.content == ExportContent::Composite);
    show(m_premult, s.content == ExportContent::Foreground && x->alpha);
    show(m_audio, !x->isSequence && c->media.hasAudio);
    m_bg->setStyleSheet(QString("background:%1; min-height: 12px;").arg(m_background.name()));
    QStringList warn;
    const bool noAlpha = s.content == ExportContent::Foreground && !x->alpha;
    if (noAlpha) warn << "This format cannot store transparency. Choose another format, or export the matte or a coloured background instead.";
    if (const int n = Exporter::missingFrames(*c, s.first, s.last)) warn << QString("%1 frames in this range have no mask yet for an AI object, so it will be missing there. Track it first to fill them.").arg(n);
    m_warn->setText(warn.join("\n\n"));
    m_warn->setVisible(!warn.isEmpty());
    m_go->setEnabled(!noAlpha && !s.path.isEmpty());
}
void ExportDialog::accept() {
    const ExportSettings s = settings();
    const auto* x = findFormat(s.formatId);
    const QFileInfo fi(s.path);
    QSet<QString> sources;
    for (auto& c : m_app.doc.project().clips) {
        const QStringList images = VideoReader::findSequence(c.media.path);
        for (auto& p : images.isEmpty() ? QStringList{c.media.path} : images) sources.insert(QFileInfo(p).canonicalFilePath());
    }
    bool exists = false;
    for (int i = 0; i <= (x->isSequence ? s.last - s.first : 0); ++i) {
        const QFileInfo out(x->isSequence ? VideoWriter::sequencePath(s.path, x->extension, s.startNumber + i) : s.path);
        if (!out.exists()) continue;
        exists = true;
        if (sources.contains(out.canonicalFilePath())) {
            QMessageBox::warning(this, "Export", "This would overwrite the source clip. Choose another name.");
            return;
        }
    }
    if (exists && QMessageBox::question(this, "Export", x->isSequence ? "Images with this name already exist. Overwrite them?" : "The file already exists. Overwrite it?") != QMessageBox::Yes) return;
    m_app.settings.setValue("lastExport", QJsonDocument(s.toJson()).toJson());
    m_app.settings.setValue("exportDir", fi.absolutePath());
    QDialog::accept();
}

// ---- Preferences ------------------------------------------------------------------------------------------------
PreferencesDialog::PreferencesDialog(App& a, const QList<QAction*>& actions, QWidget* p) : QDialog(p) {
    setWindowTitle("Preferences");
    resize(620, 560);
    auto* v = new QVBoxLayout(this);
    auto* tabs = new QTabWidget;
    v->addWidget(tabs);
    auto page = [&](const QString& n) { auto* w = new QWidget; auto* f = new QFormLayout(w); f->setContentsMargins(16, 16, 16, 16); f->setVerticalSpacing(11); tabs->addTab(w, n); return f; };
    auto spin = [&](const QString& key, int def, int lo, int hi, const QString& suffix) { auto* s = new QSpinBox; s->setRange(lo, hi); s->setValue(a.settings.value(key, def).toInt()); s->setSuffix(suffix); s->setObjectName(key); return s; };
    auto check = [&](const QString& key, bool def, const QString& t) { auto* c = new QCheckBox(t); c->setChecked(a.settings.value(key, def).toBool()); c->setObjectName(key); return c; };

    auto* ai = page("AI");
    auto* model = new QComboBox;
    auto listModels = [&a, model](const QString& choose) {
        model->clear();
        for (auto& m : findModels(a.modelRoots())) model->addItem(m.name, m.dir);
        model->addItem("Classic (colour and motion, no model)", "classic");
        model->setCurrentIndex(std::max(0, model->findData(choose)));
    };
    listModels(a.settings.value("model").toString() == "classic" ? "classic" : a.aiOptions(false).modelDir);
    auto* more = new QPushButton("Get more models...");
    connect(more, &QPushButton::clicked, this, [this, &a, model, listModels] {
        const QString before = model->currentData().toString();
        ModelStore store(ModelStore::defaultUrl(), a.settings.value("dataDir").toString() + "/models");
        ModelsDialog d(store, "AI models", "Larger models usually follow difficult objects better and are slower. Models at 512 are for computers without a GPU. Models at 1024 give finer edges and take several times as long.", this);
        d.exec();
        listModels(d.added.isEmpty() || !QFile::exists(d.added) ? before : d.added);
    });
    auto* provider = new QComboBox;
    provider->addItem("Auto");
    provider->addItems(availableProviders());
#ifdef ROTO_DIRECTML
    // Only one of the two is loaded, so the other one is not among the available ones.
    auto listCuda = [&a, provider] {
        if (provider->findText("DirectML") < 0) provider->insertItem(1, "DirectML");
        const int i = provider->findText("CUDA");
        if (a.cudaDir().isEmpty()) provider->removeItem(i);
        else if (i < 0) provider->insertItem(1, "CUDA");
    };
    listCuda();
    auto* cuda = new QPushButton("NVIDIA CUDA...");
    connect(cuda, &QPushButton::clicked, this, [this, &a, provider, listCuda] {
        ModelStore store({ModelStore::cuda()}, a.settings.value("dataDir").toString() + "/cuda");
        ModelsDialog d(store, "NVIDIA CUDA", "CUDA can be faster than DirectML on an NVIDIA card. It needs a GeForce GTX 16, RTX 20 or newer with a driver of version 580 or newer, and 2 GB of free disk space, of which it keeps 1.3 GB. "
                       "The files come directly from Microsoft and NVIDIA; by downloading them you accept <a href=\"https://docs.nvidia.com/cuda/eula/index.html\">NVIDIA's license</a>.", this);
        d.exec();
        listCuda();
        if (!d.added.isEmpty() && !a.cudaDir().isEmpty()) provider->setCurrentText("CUDA");
    });
#endif
    provider->setCurrentText(a.settings.value("provider", "Auto").toString());
    auto* memory = spin("memoryFrames", 7, 1, 7, " frames");
    memory->setToolTip("How many past frames the model compares against. Fewer is faster; more handles hidden objects better.");
    auto* folder = new QLineEdit(a.settings.value("modelFolder").toString());
    folder->setPlaceholderText("Optional extra folder to look for models in");
    ai->addRow("Model", model);
    ai->addRow("", more);
    ai->addRow("Run on", provider);
#ifdef ROTO_DIRECTML
    // NVIDIA's driver brings nvcuda.dll. Without it CUDA cannot run, so offer the download only to those who have it.
    if (QFile::exists(qEnvironmentVariable("SystemRoot") + "/System32/nvcuda.dll") || !a.cudaDir().isEmpty()) ai->addRow("", cuda);
    else cuda->setParent(this), cuda->hide();
#endif
    ai->addRow("Tracking memory", memory);
    ai->addRow("Model folder", folder);
    if (model->count() == 1) ai->addRow(dimLabel("No SAM 2 model is installed. Until you get one, the classic engine is used. It follows colour and motion but does not recognise objects."));

    auto* perf = page("Performance");
    auto *fc = spin("frameCacheMB", 2048, 128, 262144, " MB"), *mc = spin("matteCacheMB", 1024, 64, 65536, " MB"), *ac = spin("aiCacheMB", 1024, 64, 65536, " MB"), *dc = spin("diskCacheGB", 20, 1, 2000, " GB");
    auto *hw = check("hwDecode", true, "Decode video on the GPU when possible"), *disk = check("diskCache", true, "Keep AI frame features on disk"), *cl = check("openCL", false, "Render mattes on the GPU (OpenCL)");
    auto* dir = new QLineEdit(a.settings.value("cacheDir").toString());
    auto* pick = new QPushButton("Browse...");
    auto* dr = new QHBoxLayout;
    dr->addWidget(dir, 1);
    dr->addWidget(pick);
    connect(pick, &QPushButton::clicked, this, [this, dir] { const QString d = QFileDialog::getExistingDirectory(this, "Cache folder", dir->text()); if (!d.isEmpty()) dir->setText(d); });
    perf->addRow("Frame cache", fc);
    perf->addRow("Matte cache", mc);
    perf->addRow("AI cache", ac);
    perf->addRow("", disk);
    perf->addRow("Disk cache limit", dc);
    perf->addRow("Cache folder", dr);
    perf->addRow("", hw);
    perf->addRow("", cl);
    perf->addRow(dimLabel("Frame and matte cache sizes and GPU decoding apply after a restart."));

    auto* gen = page("General");
    auto* as = spin("autosaveSeconds", 60, 0, 3600, " s");
    as->setSpecialValueText("Off");
    gen->addRow("Autosave every", as);
    auto* updates = check("checkUpdates", true, "Look for a new version once a day");
    gen->addRow(dimLabel("Autosave writes a separate recovery file. Your project file changes only when you save."));
    gen->addRow("", updates);

    auto* keys = new QTableWidget(actions.size(), 2);
    keys->setHorizontalHeaderLabels({"Command", "Shortcut"});
    keys->verticalHeader()->hide();
    keys->horizontalHeader()->setSectionResizeMode(0, QHeaderView::Stretch);
    keys->setColumnWidth(1, 200);
    keys->setSelectionMode(QAbstractItemView::NoSelection);
    for (int i = 0; i < actions.size(); ++i) {
        const QString mode = actions[i]->property("mode").toString();
        auto* t = new QTableWidgetItem(mode.isEmpty() ? actions[i]->text().remove('&') : mode + " tool: " + actions[i]->text());
        t->setFlags(Qt::ItemIsEnabled);
        keys->setItem(i, 0, t);
        keys->setCellWidget(i, 1, new QKeySequenceEdit(actions[i]->shortcut()));
    }
    tabs->addTab(keys, "Shortcuts");

    auto* bb = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel);
    v->addWidget(bb);
    connect(bb, &QDialogButtonBox::rejected, this, &QDialog::reject);
    connect(bb, &QDialogButtonBox::accepted, this, [=, this, &a] {
        auto keyOf = [&](int i) { return static_cast<QKeySequenceEdit*>(keys->cellWidget(i, 1))->keySequence(); };
        for (int i = 0; i < actions.size(); ++i)
            for (int j = 0; j < i; ++j) {
                if (keyOf(i).isEmpty() || keyOf(i) != keyOf(j)) continue;
                // Tools of different modes are never active together, so they may share a key.
                const QString mi = actions[i]->property("mode").toString(), mj = actions[j]->property("mode").toString();
                if (!mi.isEmpty() && !mj.isEmpty() && mi != mj) continue;
                tabs->setCurrentWidget(keys);
                QMessageBox::warning(this, "Shortcuts", QString("%1 is assigned to both \"%2\" and \"%3\".").arg(keyOf(i).toString(), keys->item(j, 0)->text(), keys->item(i, 0)->text()));
                return;
            }
        for (int i = 0; i < actions.size(); ++i) {
            const auto k = static_cast<QKeySequenceEdit*>(keys->cellWidget(i, 1))->keySequence();
            if (k != actions[i]->shortcut()) a.settings.setValue("shortcuts/" + actions[i]->objectName(), k.toString());
            actions[i]->setShortcut(k);
        }
        auto& s = a.settings;
        const auto aiState = [&] { return QStringList{s.value("model").toString(), s.value("provider").toString(), s.value("memoryFrames").toString(), s.value("modelFolder").toString(), s.value("cacheDir").toString(), s.value("diskCache").toString(), s.value("aiCacheMB").toString(), s.value("diskCacheGB").toString()}; };
        const auto before = aiState();
        s.setValue("model", model->currentData());
        s.setValue("provider", provider->currentText());
        s.setValue("modelFolder", folder->text());
        s.setValue("cacheDir", dir->text());
        for (auto* x : {memory, fc, mc, ac, dc, as}) s.setValue(x->objectName(), x->value());
        for (auto* x : {hw, disk, cl, updates}) s.setValue(x->objectName(), x->isChecked());
        a.recovery->setInterval(as->value());
        MaskRenderer::setUseOpenCL(cl->isChecked());
        if (aiState() != before) a.applyAiSettings();  // reloading a model is slow, so only when needed
#ifdef ROTO_DIRECTML
        if (s.value("provider").toString() != before[1] && provider->currentText() != "CPU" && (provider->currentText() == "CUDA") != usingCuda())
            QMessageBox::information(this, "Preferences", "Restart RotoForge to run the AI on " + (provider->currentText() == "Auto" ? QString("DirectML") : provider->currentText()) + ".");
#endif
        accept();
    });
}

UpdateDialog::UpdateDialog(Updater& u, QWidget* p) : QDialog(p) {
    const auto& r = u.release();
    const bool can = !r.download.isEmpty() && !Updater::installedPackage().isEmpty();
    setWindowTitle("Update");
    resize(520, 360);
    auto* v = new QVBoxLayout(this);
    v->addWidget(new QLabel(QString("<b>RotoForge %1 is available.</b> You have %2.").arg(r.version.toHtmlEscaped(), QCoreApplication::applicationVersion())));
    auto* notes = new QTextBrowser;
    notes->setOpenExternalLinks(true);
    notes->setMarkdown(r.notes);
    v->addWidget(notes, 1);
    auto* state = new QLabel(can ? "The app closes, installs the new version and opens again. It asks first if anything is unsaved." : "This copy cannot update itself. Download the new version from the release page.");
    state->setWordWrap(true);
    v->addWidget(state);
    auto* bar = new QProgressBar;
    bar->hide();
    v->addWidget(bar);
    auto* bb = new QDialogButtonBox;
    auto* go = bb->addButton(can ? "Update now" : "Open release page", QDialogButtonBox::ActionRole);
    auto* later = bb->addButton("Later", QDialogButtonBox::RejectRole);
    go->setDefault(true);
    v->addWidget(bb);
    connect(bb, &QDialogButtonBox::rejected, this, &QDialog::reject);
    connect(go, &QPushButton::clicked, this, [=, this, &u] {
        if (!can) {
            QDesktopServices::openUrl(u.release().page);
            return accept();
        }
        go->setEnabled(false);
        later->setText("Cancel");
        state->setText("Downloading...");
        bar->setRange(0, 0);
        bar->show();
        u.download();
    });
    connect(&u, &Updater::progress, this, [=](qint64 done, qint64 total) {
        if (total <= 0) return;
        bar->setRange(0, 1000);
        bar->setValue(int(done * 1000 / total));
    });
    connect(&u, &Updater::failed, this, [=](QString why) {
        state->setText(why);
        bar->hide();
        later->setText("Later");
        go->setEnabled(true);
    });
    connect(&u, &Updater::ready, this, [this](QString f) {
        file = f;
        accept();
    });
    connect(this, &QDialog::rejected, &u, &Updater::cancel);
}

ModelsDialog::ModelsDialog(ModelStore& s, const QString& title, const QString& about, QWidget* p) : QDialog(p), m_store(s) {
    setWindowTitle(title);
    setMinimumWidth(480);
    auto* v = new QVBoxLayout(this);
    auto* text = dimLabel(about);
    text->setOpenExternalLinks(true);
    v->addWidget(text);
    m_grid = new QGridLayout;
    m_grid->setColumnStretch(0, 1);
    v->addLayout(m_grid);
    m_state = new QLabel("Looking for models...");
    m_state->setWordWrap(true);
    v->addWidget(m_state);
    m_bar = new QProgressBar;
    m_bar->hide();
    v->addWidget(m_bar);
    auto* bb = new QDialogButtonBox(QDialogButtonBox::Close);
    m_cancel = bb->addButton("Cancel download", QDialogButtonBox::ActionRole);
    m_cancel->hide();
    v->addWidget(bb);
    connect(bb, &QDialogButtonBox::rejected, this, &QDialog::reject);
    connect(this, &QDialog::finished, &s, &ModelStore::cancel);
    connect(m_cancel, &QPushButton::clicked, this, [this] {
        m_store.cancel();
        m_state->clear();
        fill();
    });
    connect(&s, &ModelStore::listed, this, [this] {
        m_state->clear();
        fill();
    });
    connect(&s, &ModelStore::progress, this, [this](qint64 done, qint64 total) { m_bar->setValue(int(done * 1000 / std::max<qint64>(1, total))); });
    connect(&s, &ModelStore::installed, this, [this](QString dir) {
        added = dir;
        m_state->setText("Installed. Press OK in Preferences to use it.");
        fill();
    });
    connect(&s, &ModelStore::failed, this, [this](QString why) {
        m_store.cancel();
        m_state->setText(why);
        fill();
    });
    s.list();
}
void ModelsDialog::fill() {
    while (auto* i = m_grid->takeAt(0)) {
        if (i->widget()) i->widget()->deleteLater();  // this may be one of its own clicks
        delete i;
    }
    m_bar->hide();
    m_cancel->hide();
    int row = 0;
    for (auto& m : m_store.models()) {
        const bool have = m_store.isInstalled(m);
        auto* b = new QPushButton(have ? "Remove" : "Download");
        m_grid->addWidget(new QLabel(m.name), row, 0);
        m_grid->addWidget(dimLabel(QString("%1 MB").arg(m.size / 1000000)), row, 1);
        m_grid->addWidget(b, row++, 2);
        connect(b, &QPushButton::clicked, this, [this, m, have] {
            if (have) {
                m_store.remove(m);
                return fill();
            }
            for (int i = 0; i < m_grid->count(); ++i) m_grid->itemAt(i)->widget()->setEnabled(false);
            m_state->setText("Downloading " + m.name + "...");
            m_bar->setRange(0, 1000);
            m_bar->setValue(0);
            m_bar->show();
            m_cancel->show();
            QTimer::singleShot(0, this, &QWidget::adjustSize);  // room for the progress bar
            m_store.install(m);
        });
    }
}
}  // namespace roto
