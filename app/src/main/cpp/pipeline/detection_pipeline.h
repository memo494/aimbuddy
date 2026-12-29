#ifndef AIMBUDDY_PIPELINE_DETECTION_PIPELINE_H
#define AIMBUDDY_PIPELINE_DETECTION_PIPELINE_H

#include <array>
#include <atomic>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../capture/roi_capture.h"
#include "../core/camera_motion.h"
#include "../core/colour_blobs.h"
#include "../core/detection_batch.h"
#include "../core/exclusion_zone.h"
#include "../core/frame_thinner.h"
#include "../core/gate_policy.h"
#include "../core/global_motion.h"
#include "../core/model_profile.h"
#include "../core/processor_choice.h"
#include "../core/response_window.h"
#include "../core/self_zone.h"
#include "../core/tracker.h"
#include "../detector/litert_gpu_detector.h"
#include "../detector/tflite_detector.h"
#include "../detector/yolo_detector.h"

namespace aimbuddy {

/**
 * Turns captured frames into tracked targets.
 *
 * It owns the chain  capture mailbox -> detector -> tracker  and the thread that runs it. Before
 * each frame is detected, how far the whole picture slid since the frame before is measured and
 * recorded, so the tracker knows how much of a target's apparent motion was the camera's. The
 * thread always takes the newest frame, so when the phone cannot keep up the pipeline drops
 * frames instead of falling behind, and what it reports is never older than one detection.
 *
 * Other parts of the app read the result through tracker() and are told about every new batch
 * through the observer, so the pipeline does not depend on whoever uses the targets.
 */
class DetectionPipeline {
public:
    /// Called on the pipeline thread after every detection; must return quickly.
    using BatchObserver = std::function<void(const DetectionBatch&)>;

    /// Measurements of the running pipeline, smoothed over the last second or so.
    struct Stats {
        float inferenceMs = 0.0f;           ///< Time to preprocess, run the network and decode.
        float frameAgeMs = 0.0f;            ///< From the frame being on screen to its result being ready.
        float worstFrameAgeMs = 0.0f;       ///< The oldest single frame result in the interval the line reports on.
        float worstGapMs = 0.0f;            ///< The longest wait between two results in that interval.
        float copyMs = 0.0f;                ///< Time the capture thread spent copying the detector's region.
        float waitMs = 0.0f;                ///< Time the pipeline thread spent waiting for the newest frame.
        float detectionsPerSecond = 0.0f;
        float maxRatePerSecond = 0.0f;      ///< The thermal limit in force, 0 when the phone is cool.
        uint64_t replacedFrames = 0;        ///< Frames skipped because a newer one arrived first.
        uint64_t lockLost = 0;              ///< Confirmed targets forgotten after coasting.
        uint64_t lockReacquired = 0;        ///< Forgotten targets recognised again on return.
        const char* backend = "";
    };

    DetectionPipeline();
    ~DetectionPipeline() { stop(); }
    DetectionPipeline(const DetectionPipeline&) = delete;
    DetectionPipeline& operator=(const DetectionPipeline&) = delete;

    /// What the colour detector looks for, as the player has set it.
    struct ColourTarget {
        bool learned = false;          ///< A colour has been learned; without one nothing is found.
        ColourRange range;
        float minHeightScreenPx = 40.0f;   ///< Patches shorter than this are not targets.
    };

    /// What came of the latest request to learn the colour the player tapped.
    enum class ColourLearning { kNone, kLearned, kNotFound };

    /// Told, on the pipeline thread, what the colour the player tapped is (or that there was none).
    using ColourSink = std::function<void(bool found, const ColourRange& range)>;

    /// Loads the model. Must not be called while running. Returns false if the model is unusable.
    bool loadModel(const std::string& paramPath, const std::string& binPath, const ModelProfile& profile);
    bool loadTFLiteModel(const std::string& modelPath, const ModelProfile& profile);
    bool isModelLoaded() const { return detector_.isLoaded() || (tfliteDetector_ && tfliteDetector_->isLoaded()); }

    /**
     * Chooses what finds the targets: the loaded model (the default) or a colour, which needs no model.
     * Must not be called while running; the choice is taken when the pipeline starts.
     */
    void setColourDetection(bool on);
    bool detectsByColour() const { return colourMode_.load(std::memory_order_acquire); }

    /// True when there is something to detect with: the model is loaded, or the colour detector is chosen.
    bool canStart() const { return detectsByColour() || isModelLoaded(); }

    /// What the colour detector looks for. Thread safe.
    void setColourTarget(const ColourTarget& target);

    /// Asks for the colour at a place on the screen (display pixels) to be learned from the next frame. Thread safe.
    void requestColourPick(float screenX, float screenY) {
        pickX_.store(screenX, std::memory_order_relaxed);
        pickY_.store(screenY, std::memory_order_relaxed);
        learningResult_.store(static_cast<int>(ColourLearning::kNone), std::memory_order_release);
        learnRequested_.store(true, std::memory_order_release);
    }
    ColourLearning colourLearning() const { return static_cast<ColourLearning>(learningResult_.load(std::memory_order_acquire)); }

    /// Sets where a learned colour is reported. Must be called while stopped.
    void setColourSink(ColourSink sink) { colourSink_ = std::move(sink); }

    /// Starts the pipeline thread. Does nothing if it is running or there is nothing to detect with.
    void start();

    /// Stops the pipeline thread and waits for it. Safe to call when not running.
    void stop();

    /// The screen turned: where the targets were, and the picture the camera's slide is measured against, mean nothing now.
    void forgetScene();

    bool isRunning() const { return running_.load(std::memory_order_acquire); }

    /// Sets the observer. Must be called while stopped.
    void setObserver(BatchObserver observer) { observer_ = std::move(observer); }

    /// Sets where the camera's movement between frames is recorded. Must be called while stopped.
    void setCameraMotion(CameraMotion* motion) { cameraMotion_ = motion; }

    /// The player's "minimum confidence" setting; retunes the detector and the tracker. Thread safe.
    void setConfidenceThreshold(float threshold) { confidence_.store(threshold, std::memory_order_relaxed); }

    /// The player's "ignore your own character" setting; leaves out detections where the player's
    /// own character stands. Thread safe. It only takes effect for models without an ignore class
    /// of their own (see suppressOwnCharacter_).
    void setIgnoreOwnCharacter(bool on) { ignoreOwnCharacter_.store(on, std::memory_order_relaxed); }

    /// The player's "ignore teammates" setting; leaves out detections with a teammate's green
    /// marker above their head. Thread safe. Unlike the own-character rule it is not gated on
    /// the model having an ignore class: the ignore class only suppresses bodies, never heads,
    /// and the marker check covers both.
    void setIgnoreTeammates(bool on) { ignoreTeammates_.store(on, std::memory_order_relaxed); }

    /// The player's processor setting (0 Automatic, 1 CPU, 2 GPU; see Processor). Thread safe. A change
    /// while running is taken up on the pipeline thread before the next frame: the model moves to the
    /// chosen processor (loading it onto the GPU takes a second or two with no detections), and a line
    /// saying what was chosen and why goes to the session log.
    void setProcessor(int value) { processor_.store(value, std::memory_order_relaxed); }
    /// The player's CPU thread setting (0 Automatic, else an exact count). Thread safe. A change
    /// while running is taken up on the pipeline thread before the next frame, like the processor:
    /// the NCNN CPU net uses the new count at once, a TFLite model uses it when it next loads,
    /// and a line saying what was set goes to the session log.
    void setCpuThreads(int value) { cpuThreads_.store(value, std::memory_order_relaxed); }
    /// The player's exclusion zone: detections whose box centre sits in a place the player marked
    /// on the screen are left out before they reach the tracker. Thread safe; the text is only
    /// re-read when it changes, so calling it every frame costs one string comparison. A zone
    /// covering more than 80% of the screen is treated as unset, and the change is written to the
    /// session log.
    void setExclusionZone(bool enabled, const std::string& zonesText);

    /// The most detections a second to run, for when the phone is getting hot. Zero or less lifts the limit. Thread safe.
    /// The camera is looked at no more often than that either.
    void setMaxRate(float perSecond) {
        thinner_.setMaxRate(perSecond);
        maxRate_.store(perSecond, std::memory_order_relaxed);
    }

    /// What each class of the loaded model means; one body class when a colour is looked for.
    const ModelProfile& profile() const { return profile_; }

#ifdef AIMBUDDY_DEBUG_HOOKS
    /// Testing only: with this on, targets come from a test scene (see feedSynthetic) instead of the model.
    void setSyntheticMode(bool on) { syntheticMode_.store(on, std::memory_order_release); }

    /// Testing only: the scene's true targets, in screen pixels, as they are at `sceneNs` (steady clock).
    void feedSynthetic(const Detection* detections, int count, int64_t sceneNs);

    /// Testing only: starts keeping every measurement of how the picture slid between frames.
    void startMotionTrace();

    /// Testing only: writes the measurements kept since startMotionTrace to `path` as CSV and stops keeping them.
    /// The reduced pictures the measurements were made from go to `path` + ".grey" as raw floats, for replaying them.
    bool writeMotionTrace(const std::string& path);

    /// Testing only: the next frame the detector's region is copied from is written to `path` as a PPM picture,
    /// exactly as the detector will see it (the app's own overlay included).
    void requestFrameDump(const std::string& path);
#endif

    RoiCapture& capture() { return capture_; }
    Tracker& tracker() { return tracker_; }
    Stats stats() const;

    /// The session's Pipeline lines (one every five seconds while running), with a header saying
    /// which processor ran the model and how many locks were lost and won back. Kept whether or
    /// not logcat shows them — release builds log errors only — so the player can export them.
    std::string sessionLog() const;

    /// Adds a line to the session log the player can export (thread safe): for other parts of the
    /// assist, such as the aim loop, to say what they decided.
    void noteSessionLine(const char* line) { keepSessionLine(line); }

private:
    void run();
    void applyConfidenceIfChanged(float& applied);
    /// Works out, from the loaded model's classes, whether the screen-position rule for the
    /// player's own character applies: only when the model has no ignore class of its own.
    /// Called whenever the profile changes, while stopped.
    void updateOwnCharacterSuppression() { suppressOwnCharacter_ = !profile_.hasIgnoreClass(); }
    /// Times the LiteRT CompiledModel detector against the TFLite CPU
    /// detector on a probe picture and picks the winner by the same rule as
    /// the NCNN backend choice: only if clearly faster and giving the same
    /// answer. Runs on the pipeline thread, like YoloDetector::chooseBackend.
    GateMeasurement chooseTfliteBackend(Processor processor);
    /// Puts the model on the processor the player chose (or the one Automatic picks) and writes a
    /// session-log line saying which and why. Pipeline thread only.
    void applyProcessor(Processor processor);
    /// Hands the player's CPU thread count to the detectors and writes it to the session log,
    /// so an exported log says which count its numbers were measured with. Pipeline thread only.
    void applyCpuThreads(int threads);
    /// The TFLite detector in use: the LiteRT GPU one when the gate picked
    /// it, else the CPU one.
    Detector* activeTfliteDetector();
    /// Evaluates the gate policy after a batch and, when it says so, re-times
    /// the backend in use on this thread, between frames. Pipeline thread only.
    void maybeRetimeGate(int64_t nowNs);
    /// Re-times the NCNN backend (CPU vs Vulkan) and flips it on a confirmed
    /// margined win. Pipeline thread only.
    void retimeNcnnBackend(int64_t nowNs);
    /// Re-times the LiteRT backend (TFLite CPU vs LiteRT GPU) and flips it on
    /// a confirmed margined win. Pipeline thread only.
    void retimeTfliteBackend(int64_t nowNs);
    /// Times one TFLite-family detector end to end on a probe picture: the
    /// median of the timed runs, or -1 if a run failed or the pipeline stopped.
    float medianTfliteDetectMs(Detector* detector, const RoiFrame& probe);
    /// Whether the LiteRT detector still gives the TFLite CPU detector's
    /// answer on the probe picture; the largest difference, as a share of the
    /// range, in `error` when given.
    bool tfliteOutputsAgree(const RoiFrame& probe, float* error);
    bool detectByColour(const RoiFrame& frame, DetectionBatch& batch);
    void learnColourFrom(const RoiFrame& frame);
    void measureCameraMotion(const RoiFrame& frame);
    /// Reads one scope probe and switches the camera's scoped state on it (capture thread).
    void onScopeProbe(const ScopeProbe& probe);
#ifdef AIMBUDDY_DEBUG_HOOKS
    bool detectSynthetic(const RoiFrame& frame, DetectionBatch& batch);
    void dumpFrameIfAsked(const RoiFrame& frame);
#endif
    void recordStats(const DetectionBatch& batch, int64_t finishedNs);

    RoiCapture capture_;
    FrameThinner thinner_;
    YoloDetector detector_;
    std::unique_ptr<TFLiteDetector> tfliteDetector_;
    /// LiteRT CompiledModel detector for the same .tflite file, built lazily
    /// on the pipeline thread (compiling GPU kernels takes seconds, so it
    /// does not happen at load time, like the NCNN Vulkan net). Only used
    /// when chooseTfliteBackend() measures it faster with a matching answer.
    std::unique_ptr<LiteRtGpuDetector> litertGpuDetector_;
    bool useLitertGpu_ = false;
    bool litertGpuAttempted_ = false;
    /// When the backend gate is re-timed, and when a re-timing flips it.
    /// Pipeline thread only.
    GatePolicy gatePolicy_;
    std::string tfliteModelPath_;
    ModelProfile tfliteProfile_;
    ModelProfile profile_;                ///< What the detections mean; the model's, or one body class for a colour. Fixed while running.
    ColourBlobFinder colourFinder_;       ///< Pipeline thread only.
    std::atomic<bool> colourMode_{false};
    std::mutex colourMutex_;              ///< Guards colourTarget_, which the capture thread sets and the pipeline thread reads.
    ColourTarget colourTarget_;
    std::atomic<bool> learnRequested_{false};
    std::atomic<float> pickX_{0.0f};      ///< Where on the screen the colour is to be read, while learnRequested_ is set.
    std::atomic<float> pickY_{0.0f};
    std::atomic<int> learningResult_{static_cast<int>(ColourLearning::kNone)};
    ColourSink colourSink_;
    Tracker tracker_;
    BatchObserver observer_;
    CameraMotion* cameraMotion_ = nullptr;
    std::mutex motionMutex_;              ///< Guards everything about reading the picture's slide: it runs on the capture thread, the log line on the pipeline's.
    GlobalMotionEstimator sceneMotion_;   ///< Reads how the picture slid between frames.
    int64_t lastFrameNs_ = 0;             ///< The last frame it was read on.
    float slideSum_ = 0.0f;               ///< Over the frames since the last log line: summed slide (screen pixels)...
    float qualitySum_ = 0.0f;             ///< ...summed quality...
    float lookMsSum_ = 0.0f;              ///< ...summed time the look took (milliseconds)...
    float lookMsMax_ = 0.0f;              ///< ...the longest of them...
    int slideFrames_ = 0;                 ///< ...and how many frames that is.
    std::atomic<float> maxRate_{0.0f};
    std::thread worker_;
    std::atomic<bool> running_{false};
    std::atomic<float> confidence_{0.5f};
    std::atomic<bool> ignoreOwnCharacter_{true};
    std::atomic<bool> ignoreTeammates_{true};
    std::atomic<int> processor_{0};        ///< The player's processor setting, as set; see setProcessor().
    Processor appliedProcessor_ = Processor::kAuto;   ///< The setting the backend was last chosen for. Pipeline thread only.
    std::atomic<int> cpuThreads_{0};       ///< The player's CPU thread setting, as set; see setCpuThreads().
    int appliedCpuThreads_ = -1;           ///< The thread setting the detectors were last given. Pipeline thread only.
    GateVerdict tfliteVerdict_;            ///< What the last TFLite backend choice decided, and why. Pipeline thread only.
    std::atomic<bool> exclusionZoneEnabled_{false};
    /// The marked places, as parsed from the settings text. Guarded by exclusionMutex_: the UI
    /// thread writes them when the settings change, the pipeline thread reads them once a frame.
    /// Mutable so the session log, which is built from a const method, can read them too.
    mutable std::mutex exclusionMutex_;
    mutable ExclusionZone exclusionZones_[kMaxExclusionZones];
    mutable int exclusionZoneCount_ = 0;
    mutable std::string exclusionZonesText_;
    std::atomic<uint64_t> exclusionDropped_{0};   ///< Boxes the zone has dropped since the run started.
    /// The loaded model has no ignore class, so detections where the player's own character
    /// stands are left out before they reach the tracker. Set when the profile changes, while
    /// stopped; read on the pipeline thread.
    bool suppressOwnCharacter_ = false;
    /// Detections below this score are not checked for a teammate's marker: the tracker's low score,
    /// set with the confidence. Pipeline thread only.
    float teammateMinScore_ = 0.0f;
#ifdef AIMBUDDY_DEBUG_HOOKS
    struct SyntheticScene {
        int64_t sceneNs = 0;
        int count = 0;
        Detection detections[kMaxDetections];
    };
    std::mutex syntheticMutex_;
    std::deque<SyntheticScene> synthetic_;
    std::atomic<bool> syntheticMode_{false};
    std::mutex dumpMutex_;
    std::string dumpPath_;   ///< Where the next frame is to be written; empty when none is wanted.

    /// Boxes kept with each recorded measurement.
    static constexpr int kTracedMovers = 8;

    /// One measurement of the picture's slide between two frames, in screen pixels.
    struct MotionRow {
        int64_t fromNs = 0;
        int64_t toNs = 0;
        float dx = 0.0f;
        float dy = 0.0f;
        float quality = 0.0f;
        int movers = 0;   ///< How many detected enemies were left out of the measurement.
        std::array<MovingBox, kTracedMovers> boxes{};   ///< The first few of them, in pixels of the reduced picture.
        std::array<float, GlobalMotionEstimator::kGrid * GlobalMotionEstimator::kGrid> grey{};   ///< The frame the slide ends at, reduced.
    };
    std::mutex motionTraceMutex_;
    std::vector<MotionRow> motionTrace_;
    std::atomic<bool> tracingMotion_{false};
#endif

    std::atomic<float> inferenceMs_{0.0f};
    std::atomic<float> frameAgeMs_{0.0f};
    std::atomic<float> worstFrameAgeMs_{0.0f};   ///< The oldest frame result since the last stats line.
    std::atomic<float> worstGapMs_{0.0f};        ///< The longest wait between two results since the last stats line.
    std::atomic<float> copyMs_{0.0f};
    std::atomic<float> waitMs_{0.0f};
    std::atomic<float> teammateMs_{0.0f};  ///< Time the teammate-marker check took on a frame, smoothed.
    std::atomic<float> lastWaitMs_{0.0f};  ///< The last wait for the newest frame, milliseconds.
    std::atomic<float> detectionsPerSecond_{0.0f};
    std::atomic<const char*> backend_{""};
    std::atomic<int64_t> lastBatchNs_{0};   ///< When the newest result came; read by stats() from another thread.
    int64_t lastLogNs_ = 0;
    FrameClock::Source loggedSessionClockSource_ = FrameClock::Source::Unknown;  ///< Frame clock already written to the session log; pipeline thread only.

    /// The session log: the last few minutes of Pipeline lines, newest last. Written on the
    /// pipeline thread, read from the UI thread when the player exports it.
    static constexpr size_t kSessionLogLines = 480;   ///< 20 minutes at two lines (Pipeline, Camera) every 5 s.
    mutable std::mutex sessionLogMutex_;
    std::deque<std::string> sessionLog_;
    /// The camera response the aim used since the last log line, for the session log's Camera line.
    /// Pipeline thread only.
    ResponseWindow responseWindow_;
    /// Adds one line to the session log, dropping the oldest when it is full.
    void keepSessionLine(const char* line);
};

}  // namespace aimbuddy

#endif  // AIMBUDDY_PIPELINE_DETECTION_PIPELINE_H
