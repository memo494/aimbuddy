#include "detection_pipeline.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

#include "../core/output_agreement.h"
#include "../core/scope_detect.h"
#include "../core/teammate_marker.h"
#include "../utils/logger.h"

namespace aimbuddy {

namespace {

/// How long the pipeline thread waits for a frame before checking whether it should stop.
constexpr std::chrono::milliseconds kFrameWait{50};

/// Weight of the newest sample in the smoothed statistics (about the last 20 samples).
constexpr float kStatsSmoothing = 0.05f;

/// The camera is looked at on a frame at least this long after the last one it was looked at on. That is 30 times a second:
/// often enough that the newest reading is never more than a frame or two old when a box is drawn, and cheap enough
/// not to take much from the game.
constexpr int64_t kCameraLookIntervalNs = 30'000'000;

/// How often debug builds print the statistics to the log.
constexpr int64_t kStatsLogIntervalNs = 5'000'000'000;

/// No result for this long means the screen is not changing (the capture delivers a frame only when it does): the
/// rate is shown as 0 then, not the last one, and the average starts again with the next results.
constexpr int64_t kIdleAfterNs = 1'000'000'000;

/// With a colour to look for there is no model to say how large the region should be: it is sized as for a model this big.
constexpr int kColourModelSize = 256;

/// The score a patch of the colour is given, and the detection confidence the tracker works with for it. The score
/// does not vary: a patch that has the colour and the shape of a person is as certain as it gets.
constexpr float kColourScore = 0.9f;
constexpr float kColourConfidence = 0.5f;

/// Learning looks at the square of pixels this far from the place the player tapped, each way: a thin outline a
/// finger's width from where it landed is in it, and not so much round it that the scenery outweighs the outline.
constexpr int kPickHalfPx = 5;

/// A patch of the colour is never counted shorter than this, whatever the minimum height set in screen pixels comes to in the region.
constexpr int kLeastPatchHeightPx = 8;

#ifdef AIMBUDDY_DEBUG_HOOKS
/// A test scene is shown on screen about this long after it is drawn, and no more than this many are kept.
constexpr int64_t kSyntheticScreenLatencyNs = 8'000'000;
constexpr size_t kSyntheticBacklog = 16;

/// Rows reserved for a motion trace: a couple of minutes of frames.
constexpr size_t kMotionTraceReserve = 8000;
#endif

/// Runs thrown away before timing, so caches and GPU pipelines are warm.
constexpr int kBackendWarmupRuns = 3;
/// Timed runs per detector when choosing between the CPU and LiteRT backends.
constexpr int kBackendTimedRuns = 12;
/// The LiteRT backend must be faster than the CPU by this share, the same
/// rule as the NCNN Vulkan choice (YoloDetector::kGpuMustBeFasterBy).
constexpr float kLiteRtMustBeFasterBy = 0.80f;

int64_t steadyNowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/// Blends a new sample into a smoothed value; the first sample is taken as is.
float smooth(float current, float sample) {
    return current <= 0.0f ? sample : current + (sample - current) * kStatsSmoothing;
}

/// A probe picture at the given size, framed as a capture: the agreement
/// pattern, so the two TFLite-family detectors can be compared on it, with
/// the screen and capture grids the same.
RoiFrame makeAgreementProbeFrame(int side) {
    RoiFrame probe;
    probe.rgba.resize(static_cast<size_t>(side) * side * 4);
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            for (int channel = 0; channel < 3; ++channel) {
                probe.rgba[(static_cast<size_t>(y) * side + x) * 4 + channel] =
                    static_cast<uint8_t>(agreementPictureValue(x, y, channel) * 255.0f);
            }
            probe.rgba[(static_cast<size_t>(y) * side + x) * 4 + 3] = 255;
        }
    }
    probe.roi = {0, 0, side};
    probe.geometry = {side, side, side, side};
    probe.captureTimeNs = steadyNowNs();
    return probe;
}

}  // namespace

DetectionPipeline::DetectionPipeline() {
    capture_.setFrameObserver([this](const RoiFrame& frame) { measureCameraMotion(frame); });
    capture_.setScopeProbeObserver([this](const ScopeProbe& probe) { onScopeProbe(probe); });
}

bool DetectionPipeline::loadModel(const std::string& paramPath, const std::string& binPath, const ModelProfile& profile) {
    if (isRunning()) {
        LOGE("Cannot load a model while the pipeline is running");
        return false;
    }
    detector_.setCpuThreads(cpuThreads_.load(std::memory_order_relaxed));
    if (!detector_.load(paramPath.c_str(), binPath.c_str(), profile)) {
        return false;
    }
    tfliteDetector_.reset();
    litertGpuDetector_.reset();
    useLitertGpu_ = false;
    litertGpuAttempted_ = false;
    tfliteModelPath_.clear();
    tfliteProfile_ = ModelProfile();
    profile_ = detector_.profile();
    updateOwnCharacterSuppression();
    if (!detectsByColour()) {
        capture_.setModelSize(detector_.inputSize());
    }
    return true;
}

bool DetectionPipeline::loadTFLiteModel(const std::string& modelPath, const ModelProfile& profile) {
    if (isRunning()) {
        LOGE("Cannot load a model while the pipeline is running");
        return false;
    }
    auto candidate = std::make_unique<TFLiteDetector>();
    candidate->setCpuThreads(cpuThreads_.load(std::memory_order_relaxed));
    if (!candidate->load(modelPath.c_str(), profile)) {
        return false;
    }
    detector_.unload();
    litertGpuDetector_.reset();
    useLitertGpu_ = false;
    litertGpuAttempted_ = false;
    tfliteModelPath_ = modelPath;
    tfliteProfile_ = profile;
    tfliteDetector_ = std::move(candidate);
    profile_ = tfliteDetector_->profile();
    updateOwnCharacterSuppression();
    if (!detectsByColour()) {
        capture_.setModelSize(tfliteDetector_->inputSize());
    }
    return true;
}

Detector* DetectionPipeline::activeTfliteDetector() {
    if (useLitertGpu_ && litertGpuDetector_ && litertGpuDetector_->isLoaded()) {
        return litertGpuDetector_.get();
    }
    return tfliteDetector_.get();
}

GateMeasurement DetectionPipeline::chooseTfliteBackend(Processor processor) {
    useLitertGpu_ = false;
    GateMeasurement m;
    if (processor == Processor::kCpu) {
        tfliteVerdict_ = decideBackend(processor, m, kLiteRtMustBeFasterBy);
        return m;
    }
    if (processor == Processor::kGpu && !litertGpuDetector_) {
        // A choice made in the settings is a fresh try, even after a failed load.
        litertGpuAttempted_ = false;
    }
    if (!litertGpuAttempted_) {
        litertGpuAttempted_ = true;
        auto candidate = std::make_unique<LiteRtGpuDetector>();
        if (candidate->load(tfliteModelPath_.c_str(), tfliteProfile_)) {
            litertGpuDetector_ = std::move(candidate);
            // Same confidence floor as the CPU detector, so the timed runs
            // decode the same way on both.
            float applied = -1.0f;
            applyConfidenceIfChanged(applied);
            LOGI("LiteRT detector loaded (%s); timing it against TFLite CPU",
                 litertGpuDetector_->backendName());
        } else {
            LOGI("LiteRT detector unavailable (%s); TFLite CPU stays", candidate->error().c_str());
        }
    }
    const bool ready = litertGpuDetector_ && litertGpuDetector_->isLoaded() && tfliteDetector_ &&
                       tfliteDetector_->isLoaded() &&
                       litertGpuDetector_->inputSize() == tfliteDetector_->inputSize() &&
                       litertGpuDetector_->outputRows() == tfliteDetector_->outputRows() &&
                       litertGpuDetector_->outputCols() == tfliteDetector_->outputCols();
    if (ready) {
        const RoiFrame probe = makeAgreementProbeFrame(tfliteDetector_->inputSize());
        m.cpuMs = medianTfliteDetectMs(tfliteDetector_.get(), probe);
        if (!running_.load(std::memory_order_acquire)) return m;
        m.gpuMs = medianTfliteDetectMs(litertGpuDetector_.get(), probe);
        if (!running_.load(std::memory_order_acquire)) return m;
        // A GPU chosen in the settings means the GPU: LiteRT that fell back to its CPU step is not it.
        const bool onAccelerator = litertGpuDetector_->accelerator() != LiteRtGpuDetector::Accelerator::kCpu;
        m.gpuReady = m.gpuMs > 0.0f && (processor != Processor::kGpu || onAccelerator);
        if (m.gpuMs > 0.0f) {
            // Parity on the same probe picture, raw outputs, like the NCNN GPU check.
            m.agreement = tfliteOutputsAgree(probe, &m.agreementError) ? 1 : 0;
        }
    } else if (litertGpuDetector_ && litertGpuDetector_->isLoaded()) {
        LOGI("LiteRT output shape differs from TFLite CPU; TFLite CPU stays");
    }
    tfliteVerdict_ = decideBackend(processor, m, kLiteRtMustBeFasterBy);
    useLitertGpu_ = tfliteVerdict_.useGpu;
    LOGI("LiteRT backend: %s (TFLite CPU %.1f ms, LiteRT %.1f ms): %s", useLitertGpu_ ? "LiteRT" : "TFLite CPU",
         m.cpuMs, m.gpuMs, tfliteVerdict_.reason);
    return m;
}

void DetectionPipeline::applyProcessor(Processor processor) {
    appliedProcessor_ = processor;
    gatePolicy_ = GatePolicy();   // a new baseline for the backend now in use
    const auto shouldStop = [this] { return !running_.load(std::memory_order_acquire); };
    GateMeasurement m;
    const char* reason = "";
    const char* backend = "";
    const char* gpuName = "";
    std::string gpuDetail;
    if (tfliteDetector_ && tfliteDetector_->isLoaded()) {
        m = chooseTfliteBackend(processor);
        reason = tfliteVerdict_.reason;
        backend = activeTfliteDetector()->backendName();
        if (!litertGpuDetector_) {
            gpuName = "LiteRT not loaded";
        } else if (litertGpuDetector_->gpuFailure().empty()) {
            gpuName = litertGpuDetector_->backendName();
        } else {
            // Why the GPU step failed, so a phone that never reaches the GPU says why.
            gpuDetail = std::string(litertGpuDetector_->backendName()) + "; GPU step failed: " +
                        litertGpuDetector_->gpuFailure();
            gpuName = gpuDetail.c_str();
        }
    } else if (detector_.isLoaded()) {
        m = detector_.chooseBackend(processor, shouldStop);
        reason = detector_.lastVerdict().reason;
        backend = detector_.backendName();
        if (detector_.gpuCheckFailure()[0] != '\0') {
            gpuDetail = std::string(detector_.gpuDeviceName()) + "; " + detector_.gpuCheckFailure();
            gpuName = gpuDetail.c_str();
        } else {
            gpuName = detector_.gpuDeviceName();
        }
    } else {
        return;
    }
    if (shouldStop()) {
        return;
    }
    backend_.store(backend, std::memory_order_relaxed);
    char agreement[48] = "answer not checked";
    if (m.agreement >= 0) {
        std::snprintf(agreement, sizeof(agreement), "answer %s (%.1f%%)", m.agreement == 1 ? "matches" : "differs",
                      100.0f * m.agreementError);
    }
    char line[512];
    std::snprintf(line, sizeof(line), "Processor: %s -> %s, %s (CPU %.1f ms, GPU %.1f ms on %s, %s)",
                  processorName(processor), backend, reason, m.cpuMs, m.gpuMs, gpuName, agreement);
    keepSessionLine(line);
    LOGI("%s", line);
}

void DetectionPipeline::applyCpuThreads(int threads) {
    appliedCpuThreads_ = threads;
    detector_.setCpuThreads(threads);
    if (tfliteDetector_) {
        // The interpreter is built with its count, so this one counts from the next model load.
        tfliteDetector_->setCpuThreads(threads);
    }
    char line[128];
    if (threads > 0) {
        std::snprintf(line, sizeof(line), "CPU threads: %d, set in the settings", threads);
    } else {
        std::snprintf(line, sizeof(line), "CPU threads: automatic");
    }
    keepSessionLine(line);
    LOGI("%s", line);
}

float DetectionPipeline::medianTfliteDetectMs(Detector* detector, const RoiFrame& probe) {
    DetectionBatch batch;
    for (int i = 0; i < kBackendWarmupRuns; ++i) {
        if (!running_.load(std::memory_order_acquire) || !detector->detect(probe, batch)) {
            return -1.0f;
        }
    }
    std::vector<float> times;
    for (int i = 0; i < kBackendTimedRuns; ++i) {
        if (!running_.load(std::memory_order_acquire) || !detector->detect(probe, batch)) {
            return -1.0f;
        }
        times.push_back(batch.inferenceMs);
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

bool DetectionPipeline::tfliteOutputsAgree(const RoiFrame& probe, float* error) {
    DetectionBatch cpuBatch;
    DetectionBatch litertBatch;
    if (!tfliteDetector_->detect(probe, cpuBatch) || !litertGpuDetector_->detect(probe, litertBatch)) {
        return false;
    }
    const std::vector<float>& cpuOut = tfliteDetector_->rawOutput();
    const std::vector<float>& litertOut = litertGpuDetector_->rawOutput();
    return outputsAgree(cpuOut.data(), litertOut.data(), static_cast<int>(cpuOut.size()), error);
}

void DetectionPipeline::maybeRetimeGate(int64_t nowNs) {
    // A processor the player chose is kept: only Automatic is ever re-timed.
    if (detectsByColour() || appliedProcessor_ != Processor::kAuto) {
        return;
    }
    const bool ncnn = detector_.isLoaded();
    const bool tflite = tfliteDetector_ && tfliteDetector_->isLoaded();
    if (!ncnn && !tflite) {
        return;
    }
    const float inferenceMs = inferenceMs_.load(std::memory_order_relaxed);
    if (inferenceMs <= 0.0f) {
        return;
    }
    const float frameAgeMs = frameAgeMs_.load(std::memory_order_relaxed);
    // A confirmed target is locked on: a re-time costs the lock after ~350 ms
    // of coast, and the trigger bot only fires when locked, so the lock is
    // also the proxy for firing -- the pipeline cannot see the aim loop's
    // firing state.
    TrackView views[kMaxTracks];
    const int count = tracker_.snapshot(nowNs, views, kMaxTracks, true);
    bool locked = false;
    for (int i = 0; i < count; ++i) {
        if (views[i].phase == TrackPhase::kTracked || views[i].phase == TrackPhase::kCoasting) {
            locked = true;
            break;
        }
    }
    // The pipeline only sees the thermal governor's rate limit: SEVERE caps
    // detections at 15/s, and a re-time's probe runs bypass the thinner.
    const float limit = maxRate_.load(std::memory_order_relaxed);
    const bool severeHot = limit > 0.0f && limit <= 15.5f;
    if (!gatePolicy_.shouldRetime(inferenceMs, frameAgeMs, locked, severeHot, nowNs)) {
        return;
    }
    gatePolicy_.noteRetime(nowNs);
    if (ncnn) {
        retimeNcnnBackend(nowNs);
    } else {
        retimeTfliteBackend(nowNs);
    }
}

void DetectionPipeline::retimeNcnnBackend(int64_t nowNs) {
    const float incumbentMs = inferenceMs_.load(std::memory_order_relaxed);
    const char* incumbentName = detector_.backendName();
    const float challengerMs =
        detector_.probeChallengerMs([this] { return !running_.load(std::memory_order_acquire); });
    if (!running_.load(std::memory_order_acquire)) {
        return;
    }
    if (!gatePolicy_.recordRetimeResult(challengerMs, incumbentMs, nowNs)) {
        if (challengerMs > 0.0f) {
            LOGI("Gate re-timed: %s %.1f ms keeps the lead (challenger %.1f ms)", incumbentName,
                 incumbentMs, challengerMs);
        }
        return;
    }
    const YoloDetector::Backend challenger = detector_.backend() == YoloDetector::Backend::kCpu
                                                 ? YoloDetector::Backend::kVulkan
                                                 : YoloDetector::Backend::kCpu;
    if (!detector_.useBackend(challenger)) {
        return;  // the challenger went away mid re-time; stay put
    }
    backend_.store(detector_.backendName(), std::memory_order_relaxed);
    char line[192];
    std::snprintf(line, sizeof(line), "Gate re-timed: %s %.1f ms -> %s %.1f ms", incumbentName,
                  incumbentMs, detector_.backendName(), challengerMs);
    keepSessionLine(line);
    LOGI("%s", line);
}

void DetectionPipeline::retimeTfliteBackend(int64_t nowNs) {
    if (!tfliteDetector_ || !tfliteDetector_->isLoaded() || !litertGpuDetector_ ||
        !litertGpuDetector_->isLoaded()) {
        // No challenger to time: LiteRT was never loaded, or failed at startup,
        // and a failed load is never retried in the session.
        return;
    }
    const float incumbentMs = inferenceMs_.load(std::memory_order_relaxed);
    const char* incumbentName = activeTfliteDetector()->backendName();
    const RoiFrame probe = makeAgreementProbeFrame(tfliteDetector_->inputSize());
    Detector* challenger = useLitertGpu_ ? static_cast<Detector*>(tfliteDetector_.get())
                                         : static_cast<Detector*>(litertGpuDetector_.get());
    const float challengerMs = medianTfliteDetectMs(challenger, probe);
    if (!running_.load(std::memory_order_acquire)) {
        return;
    }
    if (challengerMs <= 0.0f) {
        gatePolicy_.recordRetimeResult(-1.0f, incumbentMs, nowNs);
        return;
    }
    if (!useLitertGpu_ && !tfliteOutputsAgree(probe, nullptr)) {
        // Switching to LiteRT on a disagreeing answer would be fast and wrong.
        gatePolicy_.recordRetimeResult(-1.0f, incumbentMs, nowNs);
        return;
    }
    if (!gatePolicy_.recordRetimeResult(challengerMs, incumbentMs, nowNs)) {
        LOGI("Gate re-timed: %s %.1f ms keeps the lead (challenger %.1f ms)", incumbentName,
             incumbentMs, challengerMs);
        return;
    }
    useLitertGpu_ = !useLitertGpu_;
    backend_.store(activeTfliteDetector()->backendName(), std::memory_order_relaxed);
    char line[192];
    std::snprintf(line, sizeof(line), "Gate re-timed: %s %.1f ms -> %s %.1f ms", incumbentName,
                  incumbentMs, activeTfliteDetector()->backendName(), challengerMs);
    keepSessionLine(line);
    LOGI("%s", line);
}

void DetectionPipeline::setColourDetection(bool on) {
    if (isRunning()) {
        LOGE("Cannot change what finds the targets while running");
        return;
    }
    colourMode_.store(on, std::memory_order_release);
    if (on) {
        profile_ = ModelProfile::defaultsFor(1);   // a patch of the colour is one enemy body
        capture_.setModelSize(kColourModelSize);
    } else if (tfliteDetector_ && tfliteDetector_->isLoaded()) {
        profile_ = tfliteDetector_->profile();
        capture_.setModelSize(tfliteDetector_->inputSize());
    } else if (detector_.isLoaded()) {
        profile_ = detector_.profile();
        capture_.setModelSize(detector_.inputSize());
    }
    updateOwnCharacterSuppression();
}

void DetectionPipeline::setColourTarget(const ColourTarget& target) {
    std::lock_guard<std::mutex> lock(colourMutex_);
    colourTarget_ = target;
}

void DetectionPipeline::start() {
    if (isRunning() || !canStart()) {
        return;
    }
    capture_.mailbox().reopen();
    tracker_.reset();
    {
        std::lock_guard<std::mutex> lock(motionMutex_);
        sceneMotion_.reset();
        lastFrameNs_ = 0;
    }
    lastBatchNs_ = 0;
    running_.store(true, std::memory_order_release);
    worker_ = std::thread([this] { run(); });
}

void DetectionPipeline::stop() {
    if (!running_.exchange(false, std::memory_order_acq_rel) && !worker_.joinable()) {
        return;
    }
    capture_.mailbox().close();
    if (worker_.joinable()) {
        worker_.join();
    }
}

void DetectionPipeline::forgetScene() {
    tracker_.reset();
    std::lock_guard<std::mutex> lock(motionMutex_);
    sceneMotion_.reset();
    lastFrameNs_ = 0;
}

void DetectionPipeline::applyConfidenceIfChanged(float& applied) {
    const float requested = confidence_.load(std::memory_order_relaxed);
    if (std::fabs(requested - applied) < 1e-4f) {
        return;
    }
    const TrackerConfig config = TrackerConfig::forConfidence(requested);
    tracker_.setConfig(config);
    // The detector floor is the locked-low score, so a confirmed target's faint box reaches the
    // tracker at all. The tracker still only lets such a box keep a confirmed target alive.
    detector_.setMinScore(config.lockedLowScore);
    teammateMinScore_ = config.lowScore;
    if (tfliteDetector_) {
        tfliteDetector_->setMinScore(config.lockedLowScore);
    }
    if (litertGpuDetector_) {
        litertGpuDetector_->setMinScore(config.lockedLowScore);
    }
    applied = requested;
}

/**
 * Measures how the picture slid since the last frame it was looked at on, 30 times a second at
 * most. This runs on the capture thread, for frames the detector never sees as well: a box found
 * in a frame is drawn well over a tenth of a second later, and the camera must be known up to
 * that moment, not only up to the picture the box was found in. The enemies being followed move
 * by themselves, so they are left out: a large one crossing the middle of the view would otherwise
 * be taken for the camera turning.
 */
void DetectionPipeline::measureCameraMotion(const RoiFrame& frame) {
#ifdef AIMBUDDY_DEBUG_HOOKS
    dumpFrameIfAsked(frame);
#endif
    if (cameraMotion_ == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(motionMutex_);
    // The scope state comes from the once-a-second probe, not from this frame: the detector's
    // small region sits inside the scope circle and cannot see its ring (see scope_detect.h).
    const float limit = maxRate_.load(std::memory_order_relaxed);
    const int64_t intervalNs = std::max(kCameraLookIntervalNs, limit > 0.0f ? static_cast<int64_t>(1e9f / limit) : int64_t{0});
    // A frame stamped no later than the last one looked at cannot be placed after it: after a stall one frame takes
    // the time it arrived and the next its own, earlier time. The next newer frame is compared with the last one looked
    // at, so no slide is lost.
    if (lastFrameNs_ > 0 && (frame.captureTimeNs <= lastFrameNs_ || frame.captureTimeNs - lastFrameNs_ < intervalNs)) {
        return;
    }
    const int64_t lookStartNs = steadyNowNs();

    // Where the targets are in this frame, in pixels of the region the odometry is given.
    // The movers are taken at the newest measured time, not this frame's time, so their boxes come
    // from measured odometry alone. Extrapolating them with the model/momentum ahead term (which
    // leans on the very gains this measurement will refine) would feed the estimate back into its own
    // input. One camera-look interval of staleness is nothing against a mover box's size.
    MovingBox movers[kMaxTracks];
    int moverCount = 0;
    TrackView views[kMaxTracks];
    int64_t moverNs = cameraMotion_->measuredUntilNs();
    if (moverNs <= 0) {
        moverNs = frame.captureTimeNs;  // no measured history yet (first frames)
    }
    const int viewCount = tracker_.snapshot(moverNs, views, kMaxTracks, true);
    const float captureOfScreen = 1.0f / frame.geometry.screenPerCapture();
    for (int i = 0; i < viewCount; ++i) {
        const TrackView& view = views[i];
        const float left = (view.centerX - view.width * 0.5f) * captureOfScreen - static_cast<float>(frame.roi.x);
        const float top = (view.centerY - view.height * 0.5f) * captureOfScreen - static_cast<float>(frame.roi.y);
        movers[moverCount++] = {left, top, left + view.width * captureOfScreen, top + view.height * captureOfScreen};
    }
    // While scoped the reticle is glued to the screen: seed its pixels as static at once instead
    // of waiting for the usual learning, so the first measured slide after scoping in is not
    // pulled towards zero by the crosshair. Seeding runs before every look while scoped, so a
    // change of region size (which clears the scores) cannot leave the reticle unmasked.
    if (cameraMotion_->isScoped()) {
        sceneMotion_.seedStaticReticle();
    }
    const GlobalShift shift = sceneMotion_.push(frame.rgba.data(), frame.roi.side, frame.roi.side * 4, movers, moverCount);
    if (lastFrameNs_ > 0) {
        // The measurement is in capture pixels; everything else works in screen pixels.
        const float scale = frame.geometry.screenPerCapture();
        cameraMotion_->addMeasurement(lastFrameNs_, frame.captureTimeNs, shift.dx * scale, shift.dy * scale, shift.quality);
#ifdef AIMBUDDY_DEBUG_HOOKS
        if (tracingMotion_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(motionTraceMutex_);
            MotionRow row;
            row.fromNs = lastFrameNs_;
            row.toNs = frame.captureTimeNs;
            row.dx = shift.dx * scale;
            row.dy = shift.dy * scale;
            row.quality = shift.quality;
            row.movers = moverCount;
            const float toGrid = static_cast<float>(GlobalMotionEstimator::kGrid) / static_cast<float>(frame.roi.side);
            for (int i = 0; i < moverCount && i < kTracedMovers; ++i) {
                row.boxes[i] = {movers[i].left * toGrid, movers[i].top * toGrid, movers[i].right * toGrid, movers[i].bottom * toGrid};
            }
            row.grey = sceneMotion_.lastGrey();
            motionTrace_.push_back(row);
        }
#endif
#if ENABLE_INFO_LOGGING
        slideSum_ += std::hypot(shift.dx, shift.dy) * scale;
        qualitySum_ += shift.quality;
        const float lookMs = static_cast<float>(steadyNowNs() - lookStartNs) * 1e-6f;
        lookMsSum_ += lookMs;
        lookMsMax_ = std::max(lookMsMax_, lookMs);
        ++slideFrames_;
#endif
    }
    lastFrameNs_ = frame.captureTimeNs;
}

/**
 * Reads one scope probe — the centre square downscaled to greyscale, once a second — and
 * switches the camera's scoped state on what its dark ring says. The camera answers the
 * finger differently scoped, so the motion keeps a learned gain per state and switches on
 * this; the zoom-aware region (fix #4) reads the same state.
 *
 * A change of state is written to the session log as its own line, not only into the
 * five-second Camera line: a look through a scope often lasts a second or two, and the
 * five-second line samples the state at the end of its interval, so it mostly misses it.
 * The session log is kept whether or not logcat shows it, so the change is visible in the
 * exported log in release builds too.
 */
void DetectionPipeline::onScopeProbe(const ScopeProbe& probe) {
    if (cameraMotion_ == nullptr) {
        return;
    }
    // The probe runs whether or not the player placed the scope button. A placed button used
    // to switch this off entirely (the picture misses red dots and holo sights, so the button
    // was the only source): a player who placed it and never tapped it kept the hipfire gain
    // — and the hipfire recoil rate — through a scope, because nothing ever said they were
    // scoped. The button is an override now, not a gate: it can say scoped on its own (a red
    // dot), and the motion ORs the two sources, so the probe can no longer be silenced by a
    // button that is never pressed. The capture still follows the probe alone — only a
    // magnified scope widens the region, a red dot does not.
    std::lock_guard<std::mutex> lock(motionMutex_);
    const bool wasScoped = cameraMotion_->isScoped();
    const bool scoped = looksScopedProbe(probe.grey.data(), probe.side);
    cameraMotion_->setScoped(scoped);
    capture_.setScoped(scoped);
    const bool nowScoped = cameraMotion_->isScoped();
    if (nowScoped == wasScoped) {
        return;
    }
    // The gain in use at the change, so the exported log shows which gain the switch picked
    // without waiting for the next five-second Camera line: a scope-in that still plans with
    // the hipfire gain, or a scope-out that keeps the scoped one, is visible here at once.
    const CameraResponse response = cameraMotion_->response();
    char line[96];
    std::snprintf(line, sizeof(line), "%s (gain %.2f/%.2f)",
                  nowScoped ? "looking through a scope" : "no longer looking through a scope", response.gainX,
                  response.gainY);
    keepSessionLine(line);
}

#ifdef AIMBUDDY_DEBUG_HOOKS
void DetectionPipeline::requestFrameDump(const std::string& path) {
    std::lock_guard<std::mutex> lock(dumpMutex_);
    dumpPath_ = path;
}

/// Writes the frame as a binary PPM (RGB, no alpha) if a dump was asked for, once.
void DetectionPipeline::dumpFrameIfAsked(const RoiFrame& frame) {
    std::string path;
    {
        std::lock_guard<std::mutex> lock(dumpMutex_);
        path.swap(dumpPath_);
    }
    if (path.empty()) {
        return;
    }
    FILE* file = std::fopen(path.c_str(), "wb");
    if (file == nullptr) {
        LOGE("Could not write the frame to %s", path.c_str());
        return;
    }
    const int side = frame.roi.side;
    std::fprintf(file, "P6\n%d %d\n255\n", side, side);
    std::vector<uint8_t> row(static_cast<size_t>(side) * 3);
    for (int y = 0; y < side; ++y) {
        const uint8_t* source = frame.rgba.data() + static_cast<size_t>(y) * side * 4;
        for (int x = 0; x < side; ++x) {
            row[x * 3] = source[x * 4];
            row[x * 3 + 1] = source[x * 4 + 1];
            row[x * 3 + 2] = source[x * 4 + 2];
        }
        std::fwrite(row.data(), 1, row.size(), file);
    }
    std::fclose(file);
    LOGI("Wrote the %dx%d frame to %s", side, side, path.c_str());
}

void DetectionPipeline::feedSynthetic(const Detection* detections, int count, int64_t sceneNs) {
    std::lock_guard<std::mutex> lock(syntheticMutex_);
    synthetic_.emplace_back();
    SyntheticScene& scene = synthetic_.back();
    scene.sceneNs = sceneNs;
    scene.count = std::min(count, kMaxDetections);
    std::copy(detections, detections + scene.count, scene.detections);
    while (synthetic_.size() > kSyntheticBacklog) {
        synthetic_.pop_front();
    }
}

void DetectionPipeline::startMotionTrace() {
    std::lock_guard<std::mutex> lock(motionTraceMutex_);
    motionTrace_.clear();
    motionTrace_.reserve(kMotionTraceReserve);
    tracingMotion_.store(true, std::memory_order_release);
}

bool DetectionPipeline::writeMotionTrace(const std::string& path) {
    tracingMotion_.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lock(motionTraceMutex_);
    FILE* file = std::fopen(path.c_str(), "w");
    if (file == nullptr) {
        return false;
    }
    std::fprintf(file, "from_ns,to_ns,dx,dy,quality,movers\n");
    for (const MotionRow& row : motionTrace_) {
        std::fprintf(file, "%lld,%lld,%.3f,%.3f,%.3f,%d\n", static_cast<long long>(row.fromNs), static_cast<long long>(row.toNs),
                     row.dx, row.dy, row.quality, row.movers);
    }
    std::fclose(file);

    // The pictures: for each row the time it ends at, then its values.
    FILE* pictures = std::fopen((path + ".grey").c_str(), "wb");
    if (pictures != nullptr) {
        for (const MotionRow& row : motionTrace_) {
            std::fwrite(&row.toNs, sizeof(row.toNs), 1, pictures);
            std::fwrite(row.grey.data(), sizeof(float), row.grey.size(), pictures);
            const int kept = std::min(row.movers, kTracedMovers);
            std::fwrite(&kept, sizeof(kept), 1, pictures);
            std::fwrite(row.boxes.data(), sizeof(MovingBox), static_cast<size_t>(kept), pictures);
        }
        std::fclose(pictures);
    }
    motionTrace_.clear();
    return true;
}

bool DetectionPipeline::detectSynthetic(const RoiFrame& frame, DetectionBatch& batch) {
    // The frame shows the scene as it was drawn a moment before it was composed: take the newest
    // scene at least that old, like a detector that looked at this very frame.
    SyntheticScene scene;
    bool found = false;
    {
        std::lock_guard<std::mutex> lock(syntheticMutex_);
        while (!synthetic_.empty() && synthetic_.front().sceneNs <= frame.captureTimeNs - kSyntheticScreenLatencyNs) {
            scene = synthetic_.front();
            synthetic_.pop_front();
            found = true;
        }
    }
    if (!found) {
        return false;
    }
    const float scale = frame.geometry.screenPerCapture();
    batch.scanned.left = static_cast<float>(frame.roi.x) * scale;
    batch.scanned.top = static_cast<float>(frame.roi.y) * scale;
    batch.scanned.right = static_cast<float>(frame.roi.x + frame.roi.side) * scale;
    batch.scanned.bottom = static_cast<float>(frame.roi.y + frame.roi.side) * scale;
    batch.count = 0;
    for (int i = 0; i < scene.count; ++i) {
        const Detection& d = scene.detections[i];
        if (batch.scanned.contains(d.x + d.width * 0.5f, d.y + d.height * 0.5f)) {
            batch.detections[batch.count++] = d;
        }
    }
    batch.captureNs = frame.captureTimeNs;
    batch.inferenceMs = 0.0f;
    return true;
}
#endif

/// Finds the patches of the learned colour that could be players, and reports them as the model would.
bool DetectionPipeline::detectByColour(const RoiFrame& frame, DetectionBatch& batch) {
    const int side = frame.roi.side;
    if (side <= 0 || frame.rgba.size() < static_cast<size_t>(side) * static_cast<size_t>(side) * 4) {
        return false;
    }
    const auto start = std::chrono::steady_clock::now();
    ColourTarget target;
    {
        std::lock_guard<std::mutex> lock(colourMutex_);
        target = colourTarget_;
    }
    const float screenPerCapture = frame.geometry.screenPerCapture();
    batch.count = 0;
    if (target.learned) {
        BlobFilter filter;
        filter.minHeightPx = std::max(kLeastPatchHeightPx, static_cast<int>(std::lround(target.minHeightScreenPx / screenPerCapture)));
        ColourBlob blobs[ColourBlobFinder::kMaxBlobs];
        const int found = colourFinder_.find(frame.rgba.data(), side, side * 4, target.range, filter, blobs, ColourBlobFinder::kMaxBlobs);
        for (int i = 0; i < found && batch.count < kMaxDetections; ++i) {
            const ColourBlob& blob = blobs[i];
            Detection detection;
            detection.x = static_cast<float>(frame.roi.x + blob.left) * screenPerCapture;
            detection.y = static_cast<float>(frame.roi.y + blob.top) * screenPerCapture;
            detection.width = static_cast<float>(blob.width()) * screenPerCapture;
            detection.height = static_cast<float>(blob.height()) * screenPerCapture;
            detection.score = kColourScore;
            detection.classId = 0;
            // A patch that reaches the edge of the region goes on beyond it: its box is cut off there.
            detection.clipFlags = static_cast<uint8_t>((blob.left <= 0 ? kClipLeft : 0) | (blob.right >= side ? kClipRight : 0) |
                                                       (blob.top <= 0 ? kClipTop : 0) | (blob.bottom >= side ? kClipBottom : 0));
            batch.detections[batch.count++] = detection;
        }
    }
    batch.scanned.left = static_cast<float>(frame.roi.x) * screenPerCapture;
    batch.scanned.top = static_cast<float>(frame.roi.y) * screenPerCapture;
    batch.scanned.right = static_cast<float>(frame.roi.x + frame.roi.side) * screenPerCapture;
    batch.scanned.bottom = static_cast<float>(frame.roi.y + frame.roi.side) * screenPerCapture;
    batch.captureNs = frame.captureTimeNs;
    batch.inferenceMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count();
    return true;
}

/// Takes the most vivid colour round the place the player tapped as the one to look for.
void DetectionPipeline::learnColourFrom(const RoiFrame& frame) {
    const int side = frame.roi.side;
    ColourRange range;
    {
        std::lock_guard<std::mutex> lock(colourMutex_);
        range = colourTarget_.range;   // keeps the player's tolerance
    }
    // The tap is in display pixels; the frame is the region of the capture image the detector reads.
    const float screenPerCapture = frame.geometry.screenPerCapture();
    const int pickX = static_cast<int>(std::lround(pickX_.load(std::memory_order_relaxed) / screenPerCapture)) - frame.roi.x;
    const int pickY = static_cast<int>(std::lround(pickY_.load(std::memory_order_relaxed) / screenPerCapture)) - frame.roi.y;
    const bool inside = pickX >= 0 && pickY >= 0 && pickX < side && pickY < side;
    const bool found = inside && frame.rgba.size() >= static_cast<size_t>(side) * static_cast<size_t>(side) * 4 &&
                       learnColour(frame.rgba.data(), side, side * 4, pickX, pickY, kPickHalfPx, &range);
    if (found) {
        LOGI("Learned the colour: hue %.0f, saturation from %.2f, brightness from %.2f", range.hueDegrees, range.minSaturation,
             range.minValue);
    } else {
        LOGI("No vivid colour where the player tapped (%s)", inside ? "it is dull" : "outside the region");
    }
    if (colourSink_) {
        colourSink_(found, range);
    }
    learningResult_.store(static_cast<int>(found ? ColourLearning::kLearned : ColourLearning::kNotFound), std::memory_order_release);
}

void DetectionPipeline::recordStats(const DetectionBatch& batch, int64_t finishedNs) {
    inferenceMs_.store(smooth(inferenceMs_.load(std::memory_order_relaxed), batch.inferenceMs),
                       std::memory_order_relaxed);
    const float ageMs = static_cast<float>(finishedNs - batch.captureNs) * 1e-6f;
    frameAgeMs_.store(smooth(frameAgeMs_.load(std::memory_order_relaxed), ageMs), std::memory_order_relaxed);
    // The worst single frame of the interval, kept beside the smoothed age: the smoothed number
    // hides the one long stall a player feels as a freeze, and the session log is all he can send.
    if (ageMs > worstFrameAgeMs_.load(std::memory_order_relaxed)) {
        worstFrameAgeMs_.store(ageMs, std::memory_order_relaxed);
    }
    // The stage split of that age: the region copy on the capture thread, and the wait for the
    // newest frame on this thread. What is left over after inference, copy and wait is the time
    // the frame spent in the compositor and the ImageReader before the app ever saw it.
    copyMs_.store(smooth(copyMs_.load(std::memory_order_relaxed), capture_.lastCopyMs()),
                  std::memory_order_relaxed);
    waitMs_.store(smooth(waitMs_.load(std::memory_order_relaxed),
                         lastWaitMs_.load(std::memory_order_relaxed)),
                  std::memory_order_relaxed);
    const int64_t previousNs = lastBatchNs_.load(std::memory_order_relaxed);
    if (previousNs > 0 && finishedNs > previousNs) {
        if (finishedNs - previousNs > kIdleAfterNs) {
            detectionsPerSecond_.store(0.0f, std::memory_order_relaxed);   // the rate over a pause says nothing about now
        } else {
            const float perSecond = 1e9f / static_cast<float>(finishedNs - previousNs);
            detectionsPerSecond_.store(smooth(detectionsPerSecond_.load(std::memory_order_relaxed), perSecond),
                                       std::memory_order_relaxed);
            // The longest wait between two results in the interval: the gap a freeze shows up as.
            // A pause (above) is the player away from the game, not a gap, so it is not counted.
            const float gapMs = static_cast<float>(finishedNs - previousNs) * 1e-6f;
            if (gapMs > worstGapMs_.load(std::memory_order_relaxed)) {
                worstGapMs_.store(gapMs, std::memory_order_relaxed);
            }
        }
    }
    lastBatchNs_.store(finishedNs, std::memory_order_relaxed);
    if (cameraMotion_ != nullptr) {
        responseWindow_.add(cameraMotion_->response(), cameraMotion_->confidence());
    }

    if (finishedNs - lastLogNs_ >= kStatsLogIntervalNs) {
        const Stats snapshot = stats();
        // The line is kept for the session-log export whether or not logcat shows it: release
        // builds log errors only, so without the buffer there would be nothing to export.
        char line[320];
        std::snprintf(line, sizeof(line),
                      "Pipeline: %.1f detections/s, inference %.1f ms, teammate check %.1f ms, frame age %.1f ms (copy %.1f ms, wait %.1f ms), oldest frame %.1f ms, longest gap %.1f ms, %llu frames replaced, %s",
                      snapshot.detectionsPerSecond, snapshot.inferenceMs,
                      teammateMs_.load(std::memory_order_relaxed), snapshot.frameAgeMs, snapshot.copyMs,
                      snapshot.waitMs, snapshot.worstFrameAgeMs, snapshot.worstGapMs,
                      static_cast<unsigned long long>(snapshot.replacedFrames), snapshot.backend);
        keepSessionLine(line);
        LOGI("%s", line);
        // The two worsts belong to the interval the line just reported; the next one starts empty.
        worstFrameAgeMs_.store(0.0f, std::memory_order_relaxed);
        worstGapMs_.store(0.0f, std::memory_order_relaxed);
        // The frame clock the capture decided on, once per session (or when it changes):
        // the player reads this from the exported session log, where logcat is not available.
        const FrameClock::Source clockSource = capture_.frameClockSource();
        if (clockSource != FrameClock::Source::Unknown && clockSource != loggedSessionClockSource_) {
            loggedSessionClockSource_ = clockSource;
            char clockLine[48];
            std::snprintf(clockLine, sizeof(clockLine), "FrameClock: %s",
                          clockSource == FrameClock::Source::Monotonic ? "CLOCK_MONOTONIC" : "CLOCK_BOOTTIME");
            keepSessionLine(clockLine);
        }
        // The sensitivity the aim planned with over the same five seconds, as a range: a look
        // through a scope is often shorter than the interval and would be missed by one reading.
        char cameraLine[160];
        if (responseWindow_.format(cameraLine, sizeof(cameraLine))) {
            keepSessionLine(cameraLine);
            LOGI("%s", cameraLine);
        }
        responseWindow_.clear();
        float bestScore = 0.0f;
        for (int i = 0; i < batch.count; ++i) {
            bestScore = std::max(bestScore, batch.detections[i].score);
        }
        LOGI("Last frame: %d detections, best score %.2f", batch.count, bestScore);
#if ENABLE_INFO_LOGGING
        if (cameraMotion_ != nullptr) {
            float slidePx = 0.0f;
            float quality = 0.0f;
            float lookMs = 0.0f;
            float worstLookMs = 0.0f;
            int frames = 0;
            {
                std::lock_guard<std::mutex> lock(motionMutex_);
                frames = slideFrames_;
                slidePx = frames > 0 ? slideSum_ / static_cast<float>(frames) : 0.0f;
                quality = frames > 0 ? qualitySum_ / static_cast<float>(frames) : 0.0f;
                lookMs = frames > 0 ? lookMsSum_ / static_cast<float>(frames) : 0.0f;
                worstLookMs = lookMsMax_;
                slideSum_ = 0.0f;
                qualitySum_ = 0.0f;
                lookMsSum_ = 0.0f;
                lookMsMax_ = 0.0f;
                slideFrames_ = 0;
            }
            if (frames > 0) {
                const CameraResponse response = cameraMotion_->response();
                const CameraMotion::LearnedResponses learned = cameraMotion_->learnedResponses();
                char scopedText[96] = "";
                if (learned.scopedConfidence > 0.0f) {
                    std::snprintf(scopedText, sizeof(scopedText), "; scoped gain %.2f/%.2f%s",
                                  learned.scoped.gainX, learned.scoped.gainY,
                                  cameraMotion_->isScoped() ? " (in use)" : "");
                } else if (cameraMotion_->isScoped()) {
                    std::snprintf(scopedText, sizeof(scopedText), "; looking through a scope");
                }
                LOGI("Camera: scene slid %.1f px a look on average (measurement quality %.2f, %d looks, %.1f ms each, %.1f ms at most); response gain %.2f/%.2f, delay %.0f ms, confidence %.2f%s",
                     slidePx, quality, frames, lookMs, worstLookMs, response.gainX, response.gainY, response.delayS * 1000.0f,
                     cameraMotion_->confidence(), scopedText);
            }
        }
#endif
        lastLogNs_ = finishedNs;
    }
}

void DetectionPipeline::run() {
    LOGI("Detection pipeline started");
    // Pins this thread to the fast cores and times the CPU against the GPU. It runs here, not at
    // load time, because the thread that does it is the one that gets pinned. A stop does not have
    // to wait for the timing to end: it takes seconds on a slow phone.
    if (detectsByColour()) {
        backend_.store("Colour", std::memory_order_relaxed);
    } else {
        applyProcessor(processorFrom(processor_.load(std::memory_order_relaxed)));
        applyCpuThreads(cpuThreads_.load(std::memory_order_relaxed));
    }

    DetectionBatch batch;
    float appliedConfidence = -1.0f;
    while (running_.load(std::memory_order_acquire)) {
        // The player switched processor in the menu: move the model before the next frame.
        const Processor requested = processorFrom(processor_.load(std::memory_order_relaxed));
        if (requested != appliedProcessor_ && !detectsByColour()) {
            applyProcessor(requested);
            continue;
        }
        // The player changed the CPU thread count in the menu: hand it to the detectors. It costs
        // nothing to apply (the NCNN CPU net picks it up on the next frame), so the frame below
        // is still worked on.
        const int requestedThreads = cpuThreads_.load(std::memory_order_relaxed);
        if (requestedThreads != appliedCpuThreads_ && !detectsByColour()) {
            applyCpuThreads(requestedThreads);
        }
        const int64_t waitStartNs = steadyNowNs();
        RoiFrame* frame = capture_.mailbox().waitForLatest(kFrameWait);
        if (frame == nullptr) {
            continue;
        }
        // Only a wait that ended with a frame counts: a timeout means no frame arrived at all.
        lastWaitMs_.store(static_cast<float>(steadyNowNs() - waitStartNs) * 1e-6f,
                          std::memory_order_relaxed);
        if (!thinner_.accept(frame->captureTimeNs)) {
            capture_.mailbox().endRead();   // the phone asked for fewer detections: this frame is left out
            continue;
        }
        const bool byColour = detectsByColour();
        if (byColour) {
            if (appliedConfidence != kColourConfidence) {
                tracker_.setConfig(TrackerConfig::forConfidence(kColourConfidence));   // the player's confidence is for the model
                appliedConfidence = kColourConfidence;
            }
            if (learnRequested_.exchange(false, std::memory_order_acq_rel)) {
                learnColourFrom(*frame);
            }
        } else {
            applyConfidenceIfChanged(appliedConfidence);
        }
#ifdef AIMBUDDY_DEBUG_HOOKS
        const bool detected = syntheticMode_.load(std::memory_order_acquire)
                                  ? detectSynthetic(*frame, batch)
                                  : (byColour ? detectByColour(*frame, batch)
                                              : (tfliteDetector_ && tfliteDetector_->isLoaded()
                                                     ? activeTfliteDetector()->detect(*frame, batch)
                                                     : detector_.detect(*frame, batch)));
#else
        const bool detected = byColour ? detectByColour(*frame, batch)
                                       : (tfliteDetector_ && tfliteDetector_->isLoaded()
                                              ? activeTfliteDetector()->detect(*frame, batch)
                                              : detector_.detect(*frame, batch));
#endif
        // A teammate's green disc sits above their head in the picture itself; a model with no
        // teammate class reports a teammate as an enemy, and the aim would lock onto them.
        // Detections with a disc above their head never reach the tracker. This must run before
        // endRead() below: it reads the frame's pixels, and endRead() gives the slot back to the
        // capture thread. Skipped when the screen size is not known yet: with no scale factor,
        // the boxes cannot be mapped onto the frame's pixels.
        //
        // Only boxes that can start or confirm a target are checked (score at least the tracker's
        // low score). The weaker ones, down to the locked-low floor, can only keep an already
        // confirmed target alive, and there are many of them: checking them all cost most of the
        // check's time. A teammate whose strong boxes are left out never becomes a target.
        if (ignoreTeammates_.load(std::memory_order_relaxed) && detected) {
            const int64_t teammateStartNs = steadyNowNs();
            const CaptureGeometry geometry = capture_.geometry();
            const float screenPerCapture = geometry.screenPerCapture();
            if (geometry.isValid() && screenPerCapture > 0.0f && frame->roi.side > 0) {
                int kept = 0;
                for (int i = 0; i < batch.count; ++i) {
                    const Detection& detection = batch.detections[i];
                    const TeammateMarkerBox box{
                        detection.x / screenPerCapture - static_cast<float>(frame->roi.x),
                        detection.y / screenPerCapture - static_cast<float>(frame->roi.y),
                        detection.width / screenPerCapture,
                        detection.height / screenPerCapture,
                    };
                    const bool isHead = profile_.roleOf(detection.classId) == ClassRole::kHead;
                    if (detection.score < teammateMinScore_ ||
                        !hasTeammateMarker(frame->rgba.data(), frame->roi.side, box, isHead)) {
                        batch.detections[kept++] = detection;
                    }
                }
                batch.count = kept;
            }
            const float teammateMs = static_cast<float>(steadyNowNs() - teammateStartNs) * 1e-6f;
            teammateMs_.store(smooth(teammateMs_.load(std::memory_order_relaxed), teammateMs),
                              std::memory_order_relaxed);
        }
        capture_.mailbox().endRead();  // the pixels are consumed; let the capture thread reuse the slot
        if (!detected) {
            continue;
        }

        const int64_t arrivedNs = steadyNowNs();
        // The player's own character stands low centre on the screen; a model without an ignore
        // class reports it as an enemy, and the aim would lock onto it. Detections in that place
        // never reach the tracker, so a track never forms there — and the moment a real enemy
        // walks out of the place its detections reach the tracker and it confirms normally.
        // Skipped when the screen size is not known yet: with no fractions, nothing is suppressed.
        if (ignoreOwnCharacter_.load(std::memory_order_relaxed) && suppressOwnCharacter_) {
            const CaptureGeometry geometry = capture_.geometry();
            if (geometry.isValid()) {
                int kept = 0;
                for (int i = 0; i < batch.count; ++i) {
                    const Detection& detection = batch.detections[i];
                    if (!isOwnCharacter(detection, profile_.roleOf(detection.classId),
                                        static_cast<float>(geometry.screenWidth),
                                        static_cast<float>(geometry.screenHeight))) {
                        batch.detections[kept++] = detection;
                    }
                }
                batch.count = kept;
            }
        }
        // A place the player marked on the screen: detections whose box centre sits in it never
        // reach the tracker. The boxes are already in screen pixels, so the rule behaves the
        // same whether the detector looked at the whole screen or a scoped region of it.
        // Skipped when the screen size is not known yet, as above, and while the player looks through a
        // scope: the own character the zone is drawn over is not on the screen then, and the zone would
        // only hide real enemies under the crosshair.
        const bool scoped = cameraMotion_ != nullptr && cameraMotion_->isScoped();
        if (exclusionZoneEnabled_.load(std::memory_order_relaxed) && !scoped) {
            const CaptureGeometry geometry = capture_.geometry();
            std::lock_guard<std::mutex> lock(exclusionMutex_);
            if (geometry.isValid() && exclusionZoneCount_ > 0) {
                int dropped = 0;
                batch.count = filterExclusionZones(batch.detections, batch.count, exclusionZones_, exclusionZoneCount_,
                                                   static_cast<float>(geometry.screenWidth),
                                                   static_cast<float>(geometry.screenHeight), profile_, &dropped);
                if (dropped > 0) {
                    exclusionDropped_.fetch_add(static_cast<uint64_t>(dropped), std::memory_order_relaxed);
                }
            }
        }
        tracker_.update(batch.detections, batch.count, batch.captureNs, &batch.scanned, arrivedNs);
        if (observer_) {
            observer_(batch);
        }
        recordStats(batch, arrivedNs);
        // The backend that won the startup race may no longer be the fastest
        // once the game loads it: re-time the challenger when nothing is
        // locked, and flip only on a confirmed, margined win.
        maybeRetimeGate(arrivedNs);
    }
    LOGI("Detection pipeline stopped");
}

DetectionPipeline::Stats DetectionPipeline::stats() const {
    Stats stats;
    stats.inferenceMs = inferenceMs_.load(std::memory_order_relaxed);
    stats.frameAgeMs = frameAgeMs_.load(std::memory_order_relaxed);
    stats.worstFrameAgeMs = worstFrameAgeMs_.load(std::memory_order_relaxed);
    stats.worstGapMs = worstGapMs_.load(std::memory_order_relaxed);
    stats.copyMs = copyMs_.load(std::memory_order_relaxed);
    stats.waitMs = waitMs_.load(std::memory_order_relaxed);
    const int64_t lastNs = lastBatchNs_.load(std::memory_order_relaxed);
    const bool idle = lastNs > 0 && steadyNowNs() - lastNs > kIdleAfterNs;
    stats.detectionsPerSecond = idle ? 0.0f : detectionsPerSecond_.load(std::memory_order_relaxed);
    stats.maxRatePerSecond = maxRate_.load(std::memory_order_relaxed);
    stats.replacedFrames = capture_.mailbox().overwrittenCount();
    stats.lockLost = tracker_.lockLost();
    stats.lockReacquired = tracker_.lockReacquired();
    stats.backend = backend_.load(std::memory_order_relaxed);
    return stats;
}

void DetectionPipeline::keepSessionLine(const char* line) {
    std::lock_guard<std::mutex> lock(sessionLogMutex_);
    if (sessionLog_.size() >= kSessionLogLines) {
        sessionLog_.pop_front();
    }
    sessionLog_.push_back(line);
}

void DetectionPipeline::setExclusionZone(bool enabled, const std::string& zonesText) {
    const bool wasEnabled = exclusionZoneEnabled_.exchange(enabled, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(exclusionMutex_);
    if (zonesText == exclusionZonesText_) {
        // Only the switch changed: say so, so a log shows when the zone was on.
        if (wasEnabled != enabled && exclusionZoneCount_ > 0) {
            keepSessionLine(enabled ? "Exclusion zone: on" : "Exclusion zone: off");
        }
        return;
    }
    exclusionZonesText_ = zonesText;
    ExclusionZone zones[kMaxExclusionZones];
    const int parsed = parseExclusionZones(zonesText.c_str(), zones, kMaxExclusionZones);
    exclusionZoneCount_ = parsed;
    for (int i = 0; i < parsed; ++i) {
        exclusionZones_[i] = zones[i];
    }
    if (zonesText.empty() || parsed == 0) {
        // Empty, or nothing usable in it: the zone is off either way.
        keepSessionLine("Exclusion zone: none");
        return;
    }
    // How many entries the text held, so a damaged one can be reported: entries are ';'-separated,
    // and a trailing ';' leaves no entry after it. A zone the guard dropped counts here too.
    int entries = 0;
    for (size_t i = 0; i < zonesText.size(); ++i) {
        if (zonesText[i] == ';') {
            ++entries;
        }
    }
    if (zonesText.back() != ';') {
        ++entries;
    }
    if (parsed < entries) {
        keepSessionLine("Exclusion zone: some entries were not usable and were left out");
    }
    char line[192];
    std::snprintf(line, sizeof(line), "Exclusion zone: %s, %d zone%s", enabled ? "on" : "off", parsed,
                  parsed == 1 ? "" : "s");
    keepSessionLine(line);
}

std::string DetectionPipeline::sessionLog() const {
    const Stats snapshot = stats();
    std::string text = "AimBuddy session log\n";
    char limit[32];
    if (snapshot.maxRatePerSecond > 0.0f) {
        std::snprintf(limit, sizeof(limit), "at most %.0f detections/s", snapshot.maxRatePerSecond);
    } else {
        std::snprintf(limit, sizeof(limit), "none");
    }
    char header[256];
    std::snprintf(header, sizeof(header), "backend: %s, detections/s: %.1f, locks lost: %llu (re-acquired: %llu), thermal limit: %s\n",
                  snapshot.backend[0] == '\0' ? "none yet" : snapshot.backend, snapshot.detectionsPerSecond,
                  static_cast<unsigned long long>(snapshot.lockLost),
                  static_cast<unsigned long long>(snapshot.lockReacquired), limit);
    text += header;
    {
        std::lock_guard<std::mutex> lock(exclusionMutex_);
        char zone[192];
        std::snprintf(zone, sizeof(zone), "exclusion zone: %s, %d zone%s, %llu boxes dropped\n",
                      exclusionZoneEnabled_.load(std::memory_order_relaxed) ? "on" : "off", exclusionZoneCount_,
                      exclusionZoneCount_ == 1 ? "" : "s",
                      static_cast<unsigned long long>(exclusionDropped_.load(std::memory_order_relaxed)));
        text += zone;
    }
    std::lock_guard<std::mutex> lock(sessionLogMutex_);
    for (const std::string& line : sessionLog_) {
        text += line;
        text += '\n';
    }
    return text;
}

}  // namespace aimbuddy
