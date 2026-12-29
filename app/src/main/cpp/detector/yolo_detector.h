#ifndef AIMBUDDY_DETECTOR_YOLO_DETECTOR_H
#define AIMBUDDY_DETECTOR_YOLO_DETECTOR_H

#include <ncnn/allocator.h>
#include <ncnn/net.h>

#include <atomic>
#include <functional>
#include <string>

#include "../capture/roi_capture.h"
#include "../core/detection_batch.h"
#include "../core/detection_decoder.h"
#include "../core/model_profile.h"
#include "../core/processor_choice.h"
#include "detector.h"

namespace aimbuddy {

/**
 * Runs the user's detection model on the centre region of each captured frame.
 *
 * The model is an NCNN export of a YOLO-style detector. Because users train their own models,
 * nothing about the model is assumed beyond what it tells us: the input size, the output layout
 * and the coordinate units are worked out when it loads, and what each class means comes from
 * the ModelProfile.
 *
 * Phones differ a lot, so the detector loads the model for both the CPU and (if present) the
 * GPU and, on the inference thread, times both and keeps the faster. The GPU is shared with the
 * game, so it must be clearly faster to be chosen, and it must give the CPU's answer to a test
 * picture: a driver that is fast and wrong is not used.
 *
 * All methods except setMinScore() must be called from a single thread at a time.
 */
class YoloDetector final : public Detector {
public:
    enum class Backend { kCpu, kVulkan };

    YoloDetector() = default;
    ~YoloDetector() { unload(); }
    YoloDetector(const YoloDetector&) = delete;
    YoloDetector& operator=(const YoloDetector&) = delete;

    /**
     * Loads the model from its two files. Works out the network input size and the output layout
     * with a trial run. Returns false, leaving the detector unloaded, if the files are not there
     * or the model cannot be used.
     */
    bool load(const char* paramPath, const char* binPath, const ModelProfile& profile);

    /// Releases the model and every buffer it holds.
    void unload();

    bool isLoaded() const { return loaded_; }

    /**
     * Picks the processor the model runs on. Call it on the thread that will run detect(): it also
     * pins that thread, and the CPU worker threads, to the fast cores.
     *
     * Automatic times the model on the CPU and on the GPU and keeps the GPU only when it is clearly
     * faster and gives the CPU's answer. A chosen CPU is used without timing anything; a chosen GPU is
     * loaded, timed and checked for the log, and used whenever it runs at all. Returns what was measured;
     * lastVerdict() says what was decided and why.
     *
     * The timing takes seconds on a slow phone, and whoever stops the assist waits for it, so
     * `shouldStop` is asked between its steps: once it says true the timing ends and the CPU stays
     * the backend. A step already under way (loading the network onto the GPU) is not cut short.
     */
    GateMeasurement chooseBackend(Processor processor, const std::function<bool()>& shouldStop);

    /// What the last chooseBackend() decided, and why.
    const GateVerdict& lastVerdict() const { return lastVerdict_; }

    /// The Vulkan device's name, for the session log.
    const char* gpuDeviceName() const;

    /// Why the GPU's answer was refused at the last check, for the session log; empty when it matched.
    const char* gpuCheckFailure() const { return gpuCheckFailure_; }

    /**
     * Times the backend not currently in use, end to end on a grey probe picture (preprocess +
     * network + decode -- the same quantity the pipeline's smoothed inference time measures), and,
     * for the GPU, checks it still gives the CPU's answer. Returns the median milliseconds, or -1
     * if the timing failed, the run was stopped, or the GPU disagreed (its net is cleared then, as
     * chooseBackend() does, so the next re-time reloads it).
     *
     * This is the re-timing half of the backend gate: the pipeline calls it between frames, when
     * nothing is locked, and flips the backend only when the challenger is clearly faster. It
     * times only the challenger -- timing the incumbent too would double the ~1.5 s the pipeline
     * thread spends with no detections -- and the incumbent's live smoothed inference time is the
     * reference instead. Call it on the thread that runs detect().
     */
    float probeChallengerMs(const std::function<bool()>& shouldStop);

    /**
     * Detects targets in one captured region.
     *
     * Fills `batch` with boxes in screen pixels, strongest first. Returns false if the model is
     * not loaded or the network failed.
     */
    bool detect(const RoiFrame& frame, DetectionBatch& batch);

    /// Lowest score worth reporting; weaker candidates are dropped while decoding. Thread safe.
    void setMinScore(float score) { minScore_.store(score, std::memory_order_relaxed); }

    /**
     * Sets the player's CPU thread choice: 0 automatic, else an exact count for the CPU net.
     * Used when the model loads, and, while a model is loaded, from the next frame on: every
     * inference builds a fresh extractor from the net's options, so nothing has to load again.
     * Call on the thread that runs detect(), like chooseBackend().
     */
    void setCpuThreads(int threads);

    /// Width and height of the network input, in pixels.
    int inputSize() const { return inputSize_; }

    /// What each class means, with defaults filled in for a model that came without a description.
    const ModelProfile& profile() const { return profile_; }

    /**
     * Switches to an already loaded backend, for example back to the CPU when the phone gets hot.
     * Returns false if that backend is not available.
     */
    bool useBackend(Backend backend);

    Backend backend() const { return backend_; }
    const char* backendName() const { return backend_ == Backend::kVulkan ? "GPU (Vulkan)" : "CPU"; }

private:
    /// The CPU net's thread count under the player's choice: the exact count, or the automatic one.
    int resolvedCpuThreads() const;
    bool loadNet(ncnn::Net& net, const char* paramPath, const char* binPath) const;
    bool runOnce(ncnn::Net& net, const ncnn::Mat& input, ncnn::Mat& output) const;
    bool probeOutput(ncnn::Net& net);
    float medianLatencyMs(ncnn::Net& net, const std::function<bool()>& shouldStop);
    /// Runs one picture through both networks and says whether the GPU gave the CPU's answer (see outputsAgree).
    /// The largest difference, as a share of the CPU's range, goes to `largestError` when given.
    bool gpuAnswersLikeCpu(float* largestError);
    /// Loads the model onto the GPU unless it is there already, there is no real GPU, or it was rejected
    /// earlier for this model. False when there is no GPU net to run.
    bool ensureGpuNet();
    /// Drops the GPU net for the rest of this model's life (a wrong answer or a failed load), and falls
    /// back to the CPU if it was in use. A GPU chosen in the settings tries again.
    void rejectGpuNet();
    /// Detects targets in one captured region with the given network; detect() is this on the active net.
    bool detectOn(ncnn::Net& net, const RoiFrame& frame, DetectionBatch& batch);
    /// Times one network end to end on the probe picture (preprocess + network + decode): the
    /// median of the timed runs, or -1 if a run failed or the run was stopped.
    float medianDetectMs(ncnn::Net& net, const RoiFrame& probe, const std::function<bool()>& shouldStop);
    /// A flat grey picture at the network input size, framed as a capture, for timing a network
    /// end to end the way a real frame is timed.
    RoiFrame makeProbeFrame() const;

    ncnn::Net cpuNet_;
    ncnn::Net gpuNet_;
    ncnn::Net* active_ = nullptr;
    ncnn::UnlockedPoolAllocator inputPool_;  ///< Recycles the per-frame input image instead of reallocating it.

    bool loaded_ = false;
    bool gpuLoaded_ = false;
    bool gpuRejected_ = false;   ///< The GPU net failed to load or gave a wrong answer; not reloaded by Automatic.
    GateVerdict lastVerdict_;
    const char* gpuCheckFailure_ = "";   ///< Why the last GPU check failed; empty when it matched.
    Backend backend_ = Backend::kCpu;
    int inputIndex_ = 0;
    int outputIndex_ = 0;
    int inputSize_ = 0;
    int cpuThreads_ = 0;   ///< The player's CPU thread choice: 0 automatic, else an exact count.
    std::string paramPath_;
    std::string binPath_;
    ModelProfile profile_;
    DecodeSpec spec_;
    std::atomic<float> minScore_{0.12f};
};

}  // namespace aimbuddy

#endif  // AIMBUDDY_DETECTOR_YOLO_DETECTOR_H
