#ifndef AIMBUDDY_DETECTOR_LITERT_GPU_DETECTOR_H
#define AIMBUDDY_DETECTOR_LITERT_GPU_DETECTOR_H

#include <atomic>
#include <string>
#include <vector>

#include "../core/detection_decoder.h"
#include "../core/tflite_tensor.h"
#include "detector.h"
#include "litert_c_api.h"

namespace aimbuddy {

/// Runs a fixed-shape detection graph through the LiteRT 2.3 CompiledModel C
/// API, on the GPU when the device compiles it there. This is the port of
/// pose-trackermmm's Kotlin CompiledModel approach (Accelerator.GPU first,
/// CPU fallback, warm-up at creation, reused buffers) to AimBuddy's native
/// detector layer, so it stays behind the shared Detector interface and
/// reuses the same decode path as TFLiteDetector.
///
/// Accelerator ladder, in order: GPU, NPU, CPU. Each step must both compile
/// AND pass a warm-up invoke; a failure logs why and falls through. The NPU
/// step is an attempt, not a promise: on this phone (MediaTek Dimensity
/// 8400-Ultra) QNN cannot run at all (Snapdragon/Hexagon only), and the
/// MediaTek NeuroPilot path is a separate integration whose announced SoC
/// list does not include the 8400 — so NPU here only ever wins if the
/// LiteRT build on the device resolves it, and the pipeline gate still has
/// to measure it faster before it is used.
///
/// Only single-output models are served in this version; a six-output
/// EdgeFirst model or an output shape the decoder cannot read fails load
/// with a clear error, and the caller keeps the TFLite CPU detector.
class LiteRtGpuDetector final : public Detector {
public:
    enum class Accelerator { kCpu, kGpu, kNpu };

    LiteRtGpuDetector() = default;
    ~LiteRtGpuDetector() override { unload(); }
    LiteRtGpuDetector(const LiteRtGpuDetector&) = delete;
    LiteRtGpuDetector& operator=(const LiteRtGpuDetector&) = delete;

    bool load(const char* modelPath, const ModelProfile& profile);
    void unload() override;
    bool isLoaded() const override { return loaded_; }
    bool detect(const RoiFrame& frame, DetectionBatch& batch) override;
    void setMinScore(float score) override { minScore_.store(score, std::memory_order_relaxed); }
    int inputSize() const override { return inputSize_; }
    const ModelProfile& profile() const override { return profile_; }
    const char* backendName() const override;
    Accelerator accelerator() const { return accelerator_; }
    /// Why the GPU step of the accelerator ladder failed at the last load; empty when it ran.
    /// The usual reason on a build without the GPU accelerator library is that LiteRT could not
    /// compile for the GPU at all.
    const std::string& gpuFailure() const { return gpuFailure_; }
    const std::string& error() const { return error_; }

    /// Raw float output of the last run, for the pipeline's parity gate
    /// (same role as the raw tensor YoloDetector compares for Vulkan).
    const std::vector<float>& rawOutput() const { return output_; }
    int outputRows() const { return outputRows_; }
    int outputCols() const { return outputCols_; }

private:
    struct TensorInfo {
        LiteRtRankedTensorType type{};
        LiteRtQuantizationPerTensor quant{};
        bool quantized = false;
        TensorType tensorType = TensorType::kFloat32;
    };

    bool fail(const std::string& message);
    bool tryAccelerator(LiteRtHwAcceleratorSet accelerator, LiteRtCompiledModel* compiled);
    bool prepareTensors();
    bool prepareBuffers();
    bool warmUp();
    bool runOnce();
    bool lockInput(void** data);
    bool lockOutput(void** data);
    bool resize(const uint8_t* rgba, int side, int stride);

    LiteRtEnvironment environment_ = nullptr;
    LiteRtModel model_ = nullptr;
    LiteRtCompiledModel compiled_ = nullptr;
    LiteRtTensorBuffer inputBuffer_ = nullptr;
    LiteRtTensorBuffer outputBuffer_ = nullptr;
    TensorInfo inputInfo_;
    TensorInfo outputInfo_;
    bool inputChannelsFirst_ = false;
    std::vector<uint8_t> rgb_;
    RgbResizer resizer_;
    std::vector<float> output_;
    int inputSize_ = 0;
    int outputRows_ = 0;
    int outputCols_ = 0;
    ModelProfile profile_;
    DecodeSpec spec_;
    bool loaded_ = false;
    Accelerator accelerator_ = Accelerator::kCpu;
    bool partlyOnCpu_ = false;   ///< The GPU/NPU compile left some nodes on the CPU.
    std::string gpuFailure_;     ///< Why the GPU step failed at the last load; empty when it ran.
    std::string error_;
    std::atomic<float> minScore_{0.12f};
};

}  // namespace aimbuddy

#endif  // AIMBUDDY_DETECTOR_LITERT_GPU_DETECTOR_H
