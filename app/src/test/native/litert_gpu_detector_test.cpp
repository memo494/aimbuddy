#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "detector/litert_gpu_detector.h"
#include "test_harness.h"

using namespace aimbuddy;

namespace {

constexpr int kSide = 32;
constexpr int kInputElements = kSide * kSide * 3;
constexpr int kOutputElements = 300 * 6;
constexpr float kFloatBox[] = {4.0f, 6.0f, 28.0f, 30.0f, 0.9f, 0.0f};
constexpr float kQuantizedBox[] = {2.0f, 3.0f, 14.0f, 15.0f, 0.75f, 0.0f};

// Which accelerators fail to compile, as LiteRtHwAcceleratorSet bits.
int failAccelerators = 0;
LiteRtElementType inputElementType = kLiteRtElementTypeFloat32;
LiteRtElementType outputElementType = kLiteRtElementTypeFloat32;
bool channelsFirst = false;
int outputCount = 1;
int invocations = 0;
int bufferCreations = 0;
bool inputValid = true;
std::vector<uint8_t> frame;
std::vector<uint8_t> inputBytes;
std::vector<uint8_t> outputBytes;

LiteRtLayout makeLayout(std::initializer_list<int32_t> dims) {
    LiteRtLayout layout{};
    layout.rank = static_cast<unsigned int>(dims.size());
    layout.has_strides = 0;
    size_t i = 0;
    for (int32_t dim : dims) layout.dimensions[i++] = dim;
    return layout;
}

void resetFake() {
    failAccelerators = 0;
    inputElementType = kLiteRtElementTypeFloat32;
    outputElementType = kLiteRtElementTypeFloat32;
    channelsFirst = false;
    outputCount = 1;
    invocations = 0;
    bufferCreations = 0;
    inputValid = true;
    frame.resize(static_cast<size_t>(kSide) * kSide * 4);
    for (size_t pixel = 0; pixel < static_cast<size_t>(kSide) * kSide; ++pixel) {
        frame[pixel * 4] = static_cast<uint8_t>(pixel % 256);
        frame[pixel * 4 + 1] = static_cast<uint8_t>((pixel * 3) % 256);
        frame[pixel * 4 + 2] = static_cast<uint8_t>((255 - pixel) % 256);
        frame[pixel * 4 + 3] = 255;
    }
}

bool inputMatchesFrame() {
    for (size_t pixel = 0; pixel < static_cast<size_t>(kSide) * kSide; ++pixel) {
        for (size_t channel = 0; channel < 3; ++channel) {
            const uint8_t value = frame[pixel * 4 + channel];
            const size_t index =
                channelsFirst ? channel * kSide * kSide + pixel : pixel * 3 + channel;
            if (inputElementType == kLiteRtElementTypeFloat32) {
                if (reinterpret_cast<const float*>(inputBytes.data())[index] != value / 255.0f) {
                    return false;
                }
            } else {
                const int expected = std::clamp(
                    static_cast<int>(std::lround(value / 255.0f / (1.0f / 255.0f) - 128)), -128, 127);
                if (static_cast<int8_t>(inputBytes[index]) != expected) return false;
            }
        }
    }
    return true;
}

void runDetectorCase(LiteRtElementType inType, LiteRtElementType outType, bool planar) {
    resetFake();
    inputElementType = inType;
    outputElementType = outType;
    channelsFirst = planar;
    LiteRtGpuDetector detector;
    ModelProfile profile = ModelProfile::defaultsFor(1);
    profile.endToEndOutput = true;
    profile.normalizedCoordinates = 0;
    profile.inputSize = kSide;
    if (!detector.load("fake", profile)) {
        CHECK(false);
        return;
    }
    detector.setMinScore(0.25f);
    RoiFrame roi;
    roi.rgba = frame;
    roi.roi = {0, 0, kSide};
    roi.geometry = {kSide, kSide, kSide, kSide};
    DetectionBatch batch;
    CHECK(detector.detect(roi, batch));
    CHECK(invocations == 2);
    CHECK(inputValid);
    CHECK(batch.count == 1);
    if (batch.count == 1) {
        const float* expected =
            outputElementType == kLiteRtElementTypeInt8 ? kQuantizedBox : kFloatBox;
        CHECK_NEAR(batch.detections[0].x, expected[0], 1e-4);
        CHECK_NEAR(batch.detections[0].y, expected[1], 1e-4);
        CHECK_NEAR(batch.detections[0].width, expected[2] - expected[0], 1e-4);
        CHECK_NEAR(batch.detections[0].height, expected[3] - expected[1], 1e-4);
        CHECK_NEAR(batch.detections[0].score, expected[4], 1e-4);
    }
}

}  // namespace

TEST(litert_gpu_detector_loads_on_gpu_and_detects) {
    runDetectorCase(kLiteRtElementTypeFloat32, kLiteRtElementTypeFloat32, false);
    resetFake();
    LiteRtGpuDetector detector;
    ModelProfile profile = ModelProfile::defaultsFor(1);
    profile.endToEndOutput = true;
    profile.normalizedCoordinates = 0;
    profile.inputSize = kSide;
    CHECK(detector.load("fake", profile));
    CHECK(detector.accelerator() == LiteRtGpuDetector::Accelerator::kGpu);
    CHECK(std::string(detector.backendName()) == "LiteRT GPU");
}

TEST(litert_gpu_detector_falls_back_to_cpu_when_gpu_and_npu_fail) {
    resetFake();
    failAccelerators = kLiteRtHwAcceleratorGpu | kLiteRtHwAcceleratorNpu;
    LiteRtGpuDetector detector;
    ModelProfile profile = ModelProfile::defaultsFor(1);
    profile.endToEndOutput = true;
    profile.normalizedCoordinates = 0;
    profile.inputSize = kSide;
    CHECK(detector.load("fake", profile));
    CHECK(detector.accelerator() == LiteRtGpuDetector::Accelerator::kCpu);
    CHECK(std::string(detector.backendName()) == "LiteRT CPU");
    RoiFrame roi;
    roi.rgba = frame;
    roi.roi = {0, 0, kSide};
    roi.geometry = {kSide, kSide, kSide, kSide};
    DetectionBatch batch;
    CHECK(detector.detect(roi, batch));
    CHECK(batch.count == 1);
}

TEST(litert_gpu_detector_load_fails_when_all_accelerators_fail) {
    resetFake();
    failAccelerators =
        kLiteRtHwAcceleratorGpu | kLiteRtHwAcceleratorNpu | kLiteRtHwAcceleratorCpu;
    LiteRtGpuDetector detector;
    ModelProfile profile = ModelProfile::defaultsFor(1);
    profile.endToEndOutput = true;
    profile.normalizedCoordinates = 0;
    profile.inputSize = kSide;
    CHECK(!detector.load("fake", profile));
    CHECK(!detector.error().empty());
}

TEST(litert_gpu_detector_rejects_multi_output_models) {
    resetFake();
    outputCount = 2;
    LiteRtGpuDetector detector;
    ModelProfile profile = ModelProfile::defaultsFor(1);
    profile.endToEndOutput = true;
    profile.normalizedCoordinates = 0;
    profile.inputSize = kSide;
    CHECK(!detector.load("fake", profile));
}

TEST(litert_gpu_detector_reuses_buffers_across_detects) {
    resetFake();
    LiteRtGpuDetector detector;
    ModelProfile profile = ModelProfile::defaultsFor(1);
    profile.endToEndOutput = true;
    profile.normalizedCoordinates = 0;
    profile.inputSize = kSide;
    CHECK(detector.load("fake", profile));
    CHECK(bufferCreations == 2);  // one input buffer, one output buffer
    RoiFrame roi;
    roi.rgba = frame;
    roi.roi = {0, 0, kSide};
    roi.geometry = {kSide, kSide, kSide, kSide};
    DetectionBatch batch;
    for (int i = 0; i < 3; ++i) {
        CHECK(detector.detect(roi, batch));
    }
    CHECK(bufferCreations == 2);  // no buffer is recreated per frame
}

TEST(litert_gpu_detector_reads_quantized_int8_input_and_output) {
    runDetectorCase(kLiteRtElementTypeInt8, kLiteRtElementTypeInt8, true);
}

// Fake LiteRT C API: the structures the detector's header declares opaque,
// with just enough state for the tests.

struct LiteRtEnvironmentT {};
struct LiteRtModelT {};
struct LiteRtSignatureT {};
struct LiteRtTensorT {
    LiteRtRankedTensorType type{};
    LiteRtQuantizationPerTensor quant{};
};
struct LiteRtOptionsT {
    LiteRtHwAcceleratorSet accelerators = 0;
};
struct LiteRtCompiledModelT {
    LiteRtHwAcceleratorSet accelerators = 0;
};
struct LiteRtTensorBufferT {
    std::vector<uint8_t> data;
};
struct LiteRtTensorBufferRequirementsT {};

namespace {

LiteRtTensorT fakeInputTensor;
LiteRtTensorT fakeOutputTensor;
LiteRtTensorBufferRequirementsT fakeRequirements;

size_t fakeElementBytes(LiteRtElementType type) {
    switch (type) {
        case kLiteRtElementTypeFloat32: return 4;
        case kLiteRtElementTypeFloat16: return 2;
        default: return 1;
    }
}

size_t fakeTypeBytes(const LiteRtRankedTensorType* type) {
    size_t elements = 1;
    for (unsigned int i = 0; i < type->layout.rank; ++i) {
        elements *= static_cast<size_t>(type->layout.dimensions[i]);
    }
    return elements * fakeElementBytes(type->element_type);
}

void refreshFakeTensors() {
    // Runs when the detector opens the model, after the test set its knobs:
    // sizes the fake input/output byte stores and the canned output box.
    fakeInputTensor.type.element_type = inputElementType;
    fakeInputTensor.type.layout =
        channelsFirst ? makeLayout({1, 3, kSide, kSide}) : makeLayout({1, kSide, kSide, 3});
    fakeInputTensor.quant = {1.0f / 255.0f, -128};
    fakeOutputTensor.type.element_type = outputElementType;
    fakeOutputTensor.type.layout = makeLayout({1, 300, 6});
    fakeOutputTensor.quant = {0.25f, 0};
    inputBytes.assign(static_cast<size_t>(kInputElements) * fakeElementBytes(inputElementType), 0);
    outputBytes.assign(static_cast<size_t>(kOutputElements) * fakeElementBytes(outputElementType), 0);
    const float* expected = outputElementType == kLiteRtElementTypeInt8 ? kQuantizedBox : kFloatBox;
    for (int i = 0; i < 6; ++i) {
        if (outputElementType == kLiteRtElementTypeFloat32) {
            reinterpret_cast<float*>(outputBytes.data())[i] = expected[i];
        } else {
            outputBytes[i] = static_cast<uint8_t>(static_cast<int8_t>(std::lround(expected[i] / 0.25f)));
        }
    }
}

}  // namespace

extern "C" {

const char* LiteRtGetStatusString(LiteRtStatus status) {
    return status == kLiteRtStatusOk ? "ok" : "fake error";
}

LiteRtStatus LiteRtCreateEnvironment(int, const LiteRtEnvOption*, LiteRtEnvironment* environment) {
    *environment = new LiteRtEnvironmentT{};
    return kLiteRtStatusOk;
}

void LiteRtDestroyEnvironment(LiteRtEnvironment environment) { delete environment; }

LiteRtStatus LiteRtCreateModelFromFile(LiteRtEnvironment, const char*, LiteRtModel* model) {
    refreshFakeTensors();
    *model = new LiteRtModelT{};
    return kLiteRtStatusOk;
}

void LiteRtDestroyModel(LiteRtModel model) { delete model; }

LiteRtStatus LiteRtGetNumModelSignatures(LiteRtModel, LiteRtParamIndex* num_signatures) {
    *num_signatures = 1;
    return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetModelSignature(LiteRtModel, LiteRtParamIndex, LiteRtSignature* signature) {
    static LiteRtSignatureT fakeSignature;
    *signature = &fakeSignature;
    return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetNumSignatureInputs(LiteRtSignature, LiteRtParamIndex* num_inputs) {
    *num_inputs = 1;
    return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetSignatureInputTensorByIndex(LiteRtSignature, LiteRtParamIndex,
                                                  LiteRtTensor* tensor) {
    *tensor = &fakeInputTensor;
    return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetNumSignatureOutputs(LiteRtSignature, LiteRtParamIndex* num_outputs) {
    *num_outputs = static_cast<LiteRtParamIndex>(outputCount);
    return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetSignatureOutputTensorByIndex(LiteRtSignature, LiteRtParamIndex,
                                                   LiteRtTensor* tensor) {
    *tensor = &fakeOutputTensor;
    return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetRankedTensorType(LiteRtTensor tensor, LiteRtRankedTensorType* type) {
    *type = tensor->type;
    return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetPerTensorQuantization(LiteRtTensor tensor,
                                            LiteRtQuantizationPerTensor* quant) {
    *quant = tensor->quant;
    return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCreateOptions(LiteRtOptions* options) {
    *options = new LiteRtOptionsT{};
    return kLiteRtStatusOk;
}

void LiteRtDestroyOptions(LiteRtOptions options) { delete options; }

LiteRtStatus LiteRtSetOptionsHardwareAccelerators(LiteRtOptions options,
                                                  LiteRtHwAcceleratorSet accelerators) {
    options->accelerators = accelerators;
    return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCreateCompiledModel(LiteRtEnvironment, LiteRtModel, LiteRtOptions options,
                                       LiteRtCompiledModel* compiled_model) {
    if ((options->accelerators & failAccelerators) != 0) {
        return kLiteRtStatusErrorCompilation;
    }
    auto* compiled = new LiteRtCompiledModelT{};
    compiled->accelerators = options->accelerators;
    *compiled_model = compiled;
    return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompiledModelInputBufferRequirements(
    LiteRtCompiledModel, LiteRtParamIndex, LiteRtParamIndex,
    LiteRtTensorBufferRequirements* requirements) {
    *requirements = &fakeRequirements;
    return kLiteRtStatusOk;
}

LiteRtStatus LiteRtGetCompiledModelOutputBufferRequirements(
    LiteRtCompiledModel, LiteRtParamIndex, LiteRtParamIndex,
    LiteRtTensorBufferRequirements* requirements) {
    *requirements = &fakeRequirements;
    return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCreateManagedTensorBufferFromRequirements(
    LiteRtEnvironment, const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferRequirements, LiteRtTensorBuffer* buffer) {
    auto* created = new LiteRtTensorBufferT{};
    created->data.assign(fakeTypeBytes(tensor_type), 0);
    *buffer = created;
    ++bufferCreations;
    return kLiteRtStatusOk;
}

LiteRtStatus LiteRtLockTensorBuffer(LiteRtTensorBuffer buffer, void** host_mem_addr,
                                    LiteRtTensorBufferLockMode) {
    *host_mem_addr = buffer->data.data();
    return kLiteRtStatusOk;
}

LiteRtStatus LiteRtUnlockTensorBuffer(LiteRtTensorBuffer) { return kLiteRtStatusOk; }

void LiteRtDestroyTensorBuffer(LiteRtTensorBuffer buffer) { delete buffer; }

LiteRtStatus LiteRtRunCompiledModel(LiteRtCompiledModel, LiteRtParamIndex, size_t,
                                    LiteRtTensorBuffer* input_buffers, size_t,
                                    LiteRtTensorBuffer* output_buffers) {
    ++invocations;
    if (invocations > 1) {
        // The resized frame the detector wrote, checked against the frame.
        void* inputData = nullptr;
        LiteRtLockTensorBuffer(input_buffers[0], &inputData, kLiteRtTensorBufferLockModeRead);
        std::memcpy(inputBytes.data(), inputData, inputBytes.size());
        LiteRtUnlockTensorBuffer(input_buffers[0]);
        inputValid = inputMatchesFrame();
        if (!inputValid) return kLiteRtStatusErrorRuntimeFailure;
    }
    void* outputData = nullptr;
    LiteRtLockTensorBuffer(output_buffers[0], &outputData, kLiteRtTensorBufferLockModeWrite);
    std::memcpy(outputData, outputBytes.data(), outputBytes.size());
    LiteRtUnlockTensorBuffer(output_buffers[0]);
    return kLiteRtStatusOk;
}

LiteRtStatus LiteRtCompiledModelIsNonCpuFullyAccelerated(LiteRtCompiledModel compiled_model,
                                                         bool* non_cpu_fully_accelerated) {
    *non_cpu_fully_accelerated = (compiled_model->accelerators & kLiteRtHwAcceleratorCpu) == 0;
    return kLiteRtStatusOk;
}

void LiteRtDestroyCompiledModel(LiteRtCompiledModel compiled_model) { delete compiled_model; }

}  // extern "C"
