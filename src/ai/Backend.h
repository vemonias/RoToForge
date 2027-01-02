// The seam for segmentation models. A new model is added by implementing SegmentationBackend and
// naming it in createBackend(); nothing else in the application knows which model is running.
#pragma once
#include <QMap>
#include <QString>
#include <QStringList>
#include <memory>
#include <opencv2/core.hpp>
#include <vector>
#include "core/Model.h"

namespace roto {

struct AiFrame {
    int index = 0;
    QString source;  // MediaInfo::cacheKey(), part of the feature cache key
    QSize fullSize;
    int frameCount = 0;
    cv::Mat rgba;
    QByteArray picture;  // pictureOf() the frame
    std::shared_ptr<std::vector<float>> input;  // model tensor, filled by prepare()
};

// What a backend remembers about one object.
struct ObjectState {
    virtual ~ObjectState() = default;
    struct Conditioned { size_t promptHash; MaskPtr mask; };
    QMap<int, Conditioned> conditioned;
    float confidence = 1;  // of the mask track() returned last
};

struct AiOptions {
    QString modelDir;                 // empty: classical backend
    QString provider = "Auto";        // Auto, TensorRT, CUDA, DirectML, MIGraphX, CoreML, CPU
    int memoryFrames = 7;             // fewer is faster
    QString cacheDir;                 // empty: no on-disk feature cache
    size_t memoryBudget = 1ull << 30;
    size_t diskBudget = 20ull << 30;
};

class SegmentationBackend {
public:
    virtual ~SegmentationBackend() = default;
    virtual QString name() const = 0;
    virtual QString device() const = 0;
    virtual QString problem() const { return {}; }  // why a faster device is not used
    virtual bool needsPixels(const AiFrame&) const { return true; }  // false if features are cached
    virtual void prepare(AiFrame&) const {}  // CPU preprocessing; may run on another thread
    virtual std::unique_ptr<ObjectState> newObject() const = 0;
    // Segments a prompted frame and remembers the result as a reference for tracking.
    virtual cv::Mat segment(const AiFrame& f, ObjectState& s, const FramePrompts& p) = 0;
    virtual void forget(ObjectState& s, int frame) = 0;  // prompts on this frame were removed
    // Starts a pass from a frame whose mask is known, then track() is called for each next frame.
    virtual void begin(const AiFrame& f, ObjectState& s, const cv::Mat& field, bool prompted) = 0;
    virtual cv::Mat track(const AiFrame& f, ObjectState& s, int direction) = 0;
    // The same for several objects on one frame. Backends that can, process them together.
    virtual std::vector<cv::Mat> trackMany(const AiFrame& f, const std::vector<ObjectState*>& s, int direction) {
        std::vector<cv::Mat> r;
        for (auto* o : s) r.push_back(track(f, *o, direction));
        return r;
    }
    virtual size_t cacheBytes() const { return 0; }
};

struct ModelEntry { QString dir, name; };
QVector<ModelEntry> findModels(const QStringList& roots);
QStringList availableProviders();
bool useCuda(const QString& dir);  // Windows: take ONNX Runtime from this folder; call it before anything uses the AI
bool usingCuda();
std::unique_ptr<SegmentationBackend> createBackend(const AiOptions& o);  // throws on failure

std::unique_ptr<SegmentationBackend> createSam2(const AiOptions& o);
std::unique_ptr<SegmentationBackend> createClassic();

// A model's uncertainty is not transparency: pixels away from the boundary of a mask field become
// fully inside or fully outside, so only the edge itself can be soft.
void confineSoftness(cv::Mat& field);

// Prompt strokes become evenly spaced point prompts.
QVector<PromptPoint> promptPoints(const FramePrompts& p, int maxPerStroke);
}  // namespace roto
