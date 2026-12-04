#include "litert_gpu_detector.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <new>
#include <sstream>

#include "../utils/logger.h"

namespace aimbuddy {

namespace {

constexpr int kMinimumInputSize = 32;
constexpr int kMaximumInputSize = 2048;
constexpr size_t kMaximumOutputElements = 2'000'000;

size_t elementSize(LiteRtElementType type) {
    switch (type) {
        case kLiteRtElementTypeFloat32: return sizeof(float);
        case kLiteRtElementTypeFloat16: return sizeof(uint16_t);
        case kLiteRtElementTypeInt8: return sizeof(int8_t);
        case kLiteRtElementTypeUInt8: return sizeof(uint8_t);
        default: return 0;
    }
}

bool toTensorType(LiteRtElementType type, TensorType* out) {
    switch (type) {
        case kLiteRtElementTypeFloat32: *out = TensorType::kFloat32; return true;
        case kLiteRtElementTypeFloat16: *out = TensorType::kFloat16; return true;
        case kLiteRtElementTypeInt8: *out = TensorType::kInt8; return true;
        case kLiteRtElementTypeUInt8: *out = TensorType::kUInt8; return true;
        default: return false;
    }
}

std::string layoutString(const LiteRtLayout& layout) {
    std::ostringstream out;
    out << '[';
    for (unsigned int i = 0; i < layout.rank; ++i) {
        if (i != 0) out << ',';
        out << layout.dimensions[i];
    }
    out << ']';
    return out.str();
}

}  // namespace

bool LiteRtGpuDetector::fail(const std::string& message) {
    error_ = message;
    LOGE("LiteRT GPU: %s", message.c_str());
    return false;
}

const char* LiteRtGpuDetector::backendName() const {
    switch (accelerator_) {
        case Accelerator::kGpu: return partlyOnCpu_ ? "LiteRT GPU+CPU" : "LiteRT GPU";
        case Accelerator::kNpu: return partlyOnCpu_ ? "LiteRT NPU+CPU" : "LiteRT NPU";
        case Accelerator::kCpu: return "LiteRT CPU";
    }
    return "LiteRT CPU";
}

bool LiteRtGpuDetector::load(const char* modelPath, const ModelProfile& profile) {
    unload();
    error_.clear();
    if (modelPath == nullptr || modelPath[0] == '\0') {
        return fail("No LiteRT model file was supplied");
    }
    LiteRtStatus status = LiteRtCreateEnvironment(0, nullptr, &environment_);
    if (status != kLiteRtStatusOk || environment_ == nullptr) {
        return fail(std::string("LiteRT could not create an environment: ") +
                    LiteRtGetStatusString(status));
    }
    status = LiteRtCreateModelFromFile(environment_, modelPath, &model_);
    if (status != kLiteRtStatusOk || model_ == nullptr) {
        return fail(std::string("LiteRT cannot open this file: ") + LiteRtGetStatusString(status) +
                    ". Check that it is a complete, valid TFLite export");
    }
    if (!prepareTensors()) {
        return false;
    }

    // Accelerator ladder: GPU first (the pose-tracker order), then NPU, then
    // CPU. A step must both compile AND pass a warm-up invoke; anything less
    // falls through to the next one with the reason logged.
    struct Attempt {
        LiteRtHwAcceleratorSet set;
        Accelerator accelerator;
    };
    static const Attempt kAttempts[] = {
        {kLiteRtHwAcceleratorGpu, Accelerator::kGpu},
        {kLiteRtHwAcceleratorNpu, Accelerator::kNpu},
        {kLiteRtHwAcceleratorCpu, Accelerator::kCpu},
    };
    std::string lastError = "no accelerator was tried";
    gpuFailure_.clear();
    for (const Attempt& attempt : kAttempts) {
        if (!tryAccelerator(attempt.set, &compiled_)) {
            lastError = error_;
            if (attempt.accelerator == Accelerator::kGpu) {
                gpuFailure_ = error_;
            }
            continue;
        }
        if (!prepareBuffers() || !warmUp()) {
            lastError = error_;
            if (outputBuffer_ != nullptr) {
                LiteRtDestroyTensorBuffer(outputBuffer_);
                outputBuffer_ = nullptr;
            }
            if (inputBuffer_ != nullptr) {
                LiteRtDestroyTensorBuffer(inputBuffer_);
                inputBuffer_ = nullptr;
            }
            if (compiled_ != nullptr) {
                LiteRtDestroyCompiledModel(compiled_);
                compiled_ = nullptr;
            }
            if (attempt.accelerator == Accelerator::kGpu) {
                gpuFailure_ = lastError;
            }
            continue;
        }
        accelerator_ = attempt.accelerator;
        // A GPU or NPU compile can still leave nodes on the CPU (an op the accelerator lacks):
        // say so in the backend's name, so the session log does not claim a pure GPU run.
        partlyOnCpu_ = false;
        if (accelerator_ != Accelerator::kCpu) {
            bool fully = false;
            if (LiteRtCompiledModelIsNonCpuFullyAccelerated(compiled_, &fully) == kLiteRtStatusOk) {
                partlyOnCpu_ = !fully;
            }
        }
        break;
    }
    if (compiled_ == nullptr) {
        return fail("LiteRT could not run this model on any accelerator (last error: " + lastError + ")");
    }

    if (profile.inputSize > 0 && profile.inputSize != inputSize_) {
        return fail("The model description inputSize does not match the LiteRT input tensor");
    }
    if (!inferDecodeSpec(output_.data(), outputRows_, outputCols_, profile.endToEndOutput,
                         profile.normalizedCoordinates, &spec_)) {
        return fail("The LiteRT output is not a supported YOLO raw, final-detection or pose tensor");
    }
    profile_ = profile;
    if (profile.declaredClassCount == 0) {
        profile_ = profileWithDefaultRoles(profile_, spec_);
    } else if (spec_.layout != OutputLayout::kEndToEnd &&
               profile_.declaredClassCount != spec_.classCount) {
        LOGW("LiteRT model has %d classes but its description lists %d", spec_.classCount,
             profile_.declaredClassCount);
    }
    profile_.endToEndOutput = spec_.layout == OutputLayout::kEndToEnd ||
                              spec_.layout == OutputLayout::kPoseEndToEnd;
    profile_.inputSize = inputSize_;
    loaded_ = true;
    bool fullyAccelerated = false;
    if (LiteRtCompiledModelIsNonCpuFullyAccelerated(compiled_, &fullyAccelerated) != kLiteRtStatusOk) {
        fullyAccelerated = false;
    }
    LOGI("Loaded LiteRT %dx%d input, output [%d,%d], %s%s", inputSize_, inputSize_, outputRows_,
         outputCols_, backendName(), fullyAccelerated ? ", fully accelerated" : "");
    return true;
}

bool LiteRtGpuDetector::tryAccelerator(LiteRtHwAcceleratorSet accelerator,
                                       LiteRtCompiledModel* compiled) {
    LiteRtOptions options = nullptr;
    LiteRtStatus status = LiteRtCreateOptions(&options);
    if (status != kLiteRtStatusOk || options == nullptr) {
        return fail(std::string("LiteRT could not create compilation options: ") +
                    LiteRtGetStatusString(status));
    }
    status = LiteRtSetOptionsHardwareAccelerators(options, accelerator);
    if (status != kLiteRtStatusOk) {
        LiteRtDestroyOptions(options);
        return fail(std::string("LiteRT could not select the accelerator: ") +
                    LiteRtGetStatusString(status));
    }
    status = LiteRtCreateCompiledModel(environment_, model_, options, compiled);
    LiteRtDestroyOptions(options);
    if (status != kLiteRtStatusOk || *compiled == nullptr) {
        if (*compiled != nullptr) {
            LiteRtDestroyCompiledModel(*compiled);
            *compiled = nullptr;
        }
        return fail(std::string("LiteRT could not compile the model for this accelerator: ") +
                    LiteRtGetStatusString(status));
    }
    return true;
}

bool LiteRtGpuDetector::prepareTensors() {
    LiteRtParamIndex signatureCount = 0;
    LiteRtStatus status = LiteRtGetNumModelSignatures(model_, &signatureCount);
    if (status != kLiteRtStatusOk || signatureCount == 0) {
        return fail("LiteRT could not read the model's signatures");
    }
    LiteRtSignature signature = nullptr;
    status = LiteRtGetModelSignature(model_, 0, &signature);
    if (status != kLiteRtStatusOk || signature == nullptr) {
        return fail("LiteRT could not read the model's default signature");
    }
    LiteRtParamIndex inputCount = 0;
    status = LiteRtGetNumSignatureInputs(signature, &inputCount);
    if (status != kLiteRtStatusOk || inputCount != 1) {
        return fail("The LiteRT model must have exactly one input tensor");
    }
    LiteRtTensor inputTensor = nullptr;
    status = LiteRtGetSignatureInputTensorByIndex(signature, 0, &inputTensor);
    if (status != kLiteRtStatusOk || inputTensor == nullptr) {
        return fail("LiteRT could not read the model's input tensor");
    }
    status = LiteRtGetRankedTensorType(inputTensor, &inputInfo_.type);
    if (status != kLiteRtStatusOk) {
        return fail("LiteRT could not read the model's input type (dynamic shapes are not supported)");
    }
    const LiteRtLayout& inputLayout = inputInfo_.type.layout;
    if (inputLayout.rank != 4 || inputLayout.dimensions[0] != 1) {
        return fail("The LiteRT input must be [1,height,height,3] (NHWC) or [1,3,height,height] (NCHW), but is " +
                    layoutString(inputLayout));
    }
    inputChannelsFirst_ = inputLayout.dimensions[1] == 3 &&
                          inputLayout.dimensions[2] == inputLayout.dimensions[3];
    const bool channelsLast = inputLayout.dimensions[3] == 3 &&
                              inputLayout.dimensions[1] == inputLayout.dimensions[2];
    if (!inputChannelsFirst_ && !channelsLast) {
        return fail("The LiteRT input must be square RGB in NHWC or NCHW layout, but is " +
                    layoutString(inputLayout));
    }
    inputSize_ = inputChannelsFirst_ ? inputLayout.dimensions[2] : inputLayout.dimensions[1];
    if (inputSize_ < kMinimumInputSize || inputSize_ > kMaximumInputSize) {
        return fail("The LiteRT input side must be between 32 and 2048 pixels");
    }
    if (!toTensorType(inputInfo_.type.element_type, &inputInfo_.tensorType)) {
        return fail("The LiteRT input type is not supported (use float32, float16, int8 or uint8)");
    }
    if (inputInfo_.tensorType == TensorType::kInt8 || inputInfo_.tensorType == TensorType::kUInt8) {
        status = LiteRtGetPerTensorQuantization(inputTensor, &inputInfo_.quant);
        if (status != kLiteRtStatusOk || !(inputInfo_.quant.scale > 0.0f) ||
            !std::isfinite(inputInfo_.quant.scale)) {
            return fail("A quantized LiteRT input has a missing or invalid scale");
        }
        inputInfo_.quantized = true;
    }
    const size_t inputCount_ = static_cast<size_t>(inputSize_) * inputSize_ * 3;
    try {
        rgb_.resize(inputCount_);
    } catch (const std::bad_alloc&) {
        return fail("Not enough memory to prepare the LiteRT input");
    }

    LiteRtParamIndex outputCount = 0;
    status = LiteRtGetNumSignatureOutputs(signature, &outputCount);
    if (status != kLiteRtStatusOk || outputCount != 1) {
        return fail("The LiteRT model must have exactly one detection output in this version");
    }
    LiteRtTensor outputTensor = nullptr;
    status = LiteRtGetSignatureOutputTensorByIndex(signature, 0, &outputTensor);
    if (status != kLiteRtStatusOk || outputTensor == nullptr) {
        return fail("LiteRT could not read the model's output tensor");
    }
    status = LiteRtGetRankedTensorType(outputTensor, &outputInfo_.type);
    if (status != kLiteRtStatusOk) {
        return fail("LiteRT could not read the model's output type (dynamic shapes are not supported)");
    }
    const LiteRtLayout& outputLayout = outputInfo_.type.layout;
    if (outputLayout.rank == 2) {
        outputRows_ = outputLayout.dimensions[0];
        outputCols_ = outputLayout.dimensions[1];
    } else if (outputLayout.rank == 3 && outputLayout.dimensions[0] == 1) {
        outputRows_ = outputLayout.dimensions[1];
        outputCols_ = outputLayout.dimensions[2];
    } else {
        return fail("The LiteRT detection output must have shape [rows,columns] or [1,rows,columns], but is " +
                    layoutString(outputLayout));
    }
    if (outputRows_ <= 0 || outputCols_ < 5 ||
        static_cast<size_t>(outputRows_) * static_cast<size_t>(outputCols_) > kMaximumOutputElements) {
        return fail("The LiteRT detection output has an invalid or excessive size");
    }
    if (!toTensorType(outputInfo_.type.element_type, &outputInfo_.tensorType)) {
        return fail("The LiteRT output type is not supported (use float32, float16, int8 or uint8)");
    }
    if (outputInfo_.tensorType == TensorType::kInt8 || outputInfo_.tensorType == TensorType::kUInt8) {
        status = LiteRtGetPerTensorQuantization(outputTensor, &outputInfo_.quant);
        if (status != kLiteRtStatusOk || !(outputInfo_.quant.scale > 0.0f) ||
            !std::isfinite(outputInfo_.quant.scale)) {
            return fail("A quantized LiteRT output has a missing or invalid scale");
        }
        outputInfo_.quantized = true;
    }
    try {
        output_.resize(static_cast<size_t>(outputRows_) * outputCols_);
    } catch (const std::bad_alloc&) {
        return fail("Not enough memory for the LiteRT output");
    }
    return true;
}

bool LiteRtGpuDetector::prepareBuffers() {
    LiteRtTensorBufferRequirements inputRequirements = nullptr;
    LiteRtStatus status =
        LiteRtGetCompiledModelInputBufferRequirements(compiled_, 0, 0, &inputRequirements);
    if (status != kLiteRtStatusOk || inputRequirements == nullptr) {
        return fail("LiteRT could not describe the input buffer requirements");
    }
    status = LiteRtCreateManagedTensorBufferFromRequirements(environment_, &inputInfo_.type,
                                                             inputRequirements, &inputBuffer_);
    if (status != kLiteRtStatusOk || inputBuffer_ == nullptr) {
        return fail(std::string("LiteRT could not allocate the input buffer: ") +
                    LiteRtGetStatusString(status));
    }
    LiteRtTensorBufferRequirements outputRequirements = nullptr;
    status = LiteRtGetCompiledModelOutputBufferRequirements(compiled_, 0, 0, &outputRequirements);
    if (status != kLiteRtStatusOk || outputRequirements == nullptr) {
        return fail("LiteRT could not describe the output buffer requirements");
    }
    status = LiteRtCreateManagedTensorBufferFromRequirements(environment_, &outputInfo_.type,
                                                             outputRequirements, &outputBuffer_);
    if (status != kLiteRtStatusOk || outputBuffer_ == nullptr) {
        return fail(std::string("LiteRT could not allocate the output buffer: ") +
                    LiteRtGetStatusString(status));
    }
    return true;
}

bool LiteRtGpuDetector::lockInput(void** data) {
    LiteRtStatus status = LiteRtLockTensorBuffer(inputBuffer_, data, kLiteRtTensorBufferLockModeWrite);
    if (status != kLiteRtStatusOk || *data == nullptr) {
        return fail(std::string("LiteRT could not lock the input buffer: ") +
                    LiteRtGetStatusString(status));
    }
    return true;
}

bool LiteRtGpuDetector::lockOutput(void** data) {
    LiteRtStatus status = LiteRtLockTensorBuffer(outputBuffer_, data, kLiteRtTensorBufferLockModeRead);
    if (status != kLiteRtStatusOk || *data == nullptr) {
        return fail(std::string("LiteRT could not lock the output buffer: ") +
                    LiteRtGetStatusString(status));
    }
    return true;
}

bool LiteRtGpuDetector::warmUp() {
    // A zeroed input primes the accelerator and catches drivers that compile
    // but fail on first run (the pose-tracker lesson). The output is read
    // into output_ so load() can infer the decode spec from it, exactly like
    // the TFLite detector's warm-up.
    void* inputData = nullptr;
    if (!lockInput(&inputData)) return false;
    const size_t bytes = static_cast<size_t>(inputSize_) * inputSize_ * 3 *
                         elementSize(inputInfo_.type.element_type);
    std::memset(inputData, 0, bytes);
    LiteRtUnlockTensorBuffer(inputBuffer_);
    if (!runOnce()) return false;
    void* outputData = nullptr;
    if (!lockOutput(&outputData)) return false;
    const float scale = outputInfo_.quantized ? outputInfo_.quant.scale : 0.0f;
    const int zeroPoint =
        outputInfo_.quantized ? static_cast<int>(outputInfo_.quant.zero_point) : 0;
    const bool ok = tensorToFloat(outputData, outputInfo_.tensorType, output_.size(), scale, zeroPoint,
                                  output_.data());
    LiteRtUnlockTensorBuffer(outputBuffer_);
    if (!ok) return fail("LiteRT could not read the warm-up output");
    return true;
}

bool LiteRtGpuDetector::runOnce() {
    LiteRtStatus status = LiteRtRunCompiledModel(compiled_, 0, 1, &inputBuffer_, 1, &outputBuffer_);
    if (status != kLiteRtStatusOk) {
        return fail(std::string("LiteRT inference failed: ") + LiteRtGetStatusString(status));
    }
    return true;
}

bool LiteRtGpuDetector::resize(const uint8_t* rgba, int side, int stride) {
    if (rgba == nullptr) {
        std::fill(rgb_.begin(), rgb_.end(), 114);
    } else {
        if (!resizer_.configure(side, inputSize_)) return fail("Not enough memory to prepare the image resize map");
        resizer_.resize(rgba, stride, rgb_.data());
    }
    void* inputData = nullptr;
    if (!lockInput(&inputData)) return false;
    const float scale = inputInfo_.quantized ? inputInfo_.quant.scale : 0.0f;
    const int zeroPoint = inputInfo_.quantized ? static_cast<int>(inputInfo_.quant.zero_point) : 0;
    const bool ok = rgbToTensor(rgb_.data(), static_cast<size_t>(inputSize_) * inputSize_,
                                inputInfo_.tensorType, scale, zeroPoint, inputChannelsFirst_, inputData);
    LiteRtUnlockTensorBuffer(inputBuffer_);
    if (!ok) return fail("Could not prepare the LiteRT input tensor");
    return true;
}

void LiteRtGpuDetector::unload() {
    loaded_ = false;
    if (outputBuffer_ != nullptr) LiteRtDestroyTensorBuffer(outputBuffer_);
    if (inputBuffer_ != nullptr) LiteRtDestroyTensorBuffer(inputBuffer_);
    if (compiled_ != nullptr) LiteRtDestroyCompiledModel(compiled_);
    if (model_ != nullptr) LiteRtDestroyModel(model_);
    if (environment_ != nullptr) LiteRtDestroyEnvironment(environment_);
    outputBuffer_ = nullptr;
    inputBuffer_ = nullptr;
    compiled_ = nullptr;
    model_ = nullptr;
    environment_ = nullptr;
    rgb_.clear();
    resizer_.clear();
    output_.clear();
    inputSize_ = 0;
    outputRows_ = 0;
    outputCols_ = 0;
    inputChannelsFirst_ = false;
    inputInfo_ = TensorInfo();
    outputInfo_ = TensorInfo();
    profile_ = ModelProfile();
    spec_ = DecodeSpec();
    accelerator_ = Accelerator::kCpu;
}

bool LiteRtGpuDetector::detect(const RoiFrame& frame, DetectionBatch& batch) {
    if (!loaded_) return false;
    const int side = frame.roi.side;
    if (side <= 0 || frame.rgba.size() < static_cast<size_t>(side) * side * 4) return false;
    const auto start = std::chrono::steady_clock::now();
    if (!resize(frame.rgba.data(), side, side * 4)) return false;
    if (!runOnce()) return false;
    void* outputData = nullptr;
    if (!lockOutput(&outputData)) return false;
    const float scale = outputInfo_.quantized ? outputInfo_.quant.scale : 0.0f;
    const int zeroPoint =
        outputInfo_.quantized ? static_cast<int>(outputInfo_.quant.zero_point) : 0;
    const bool ok = tensorToFloat(outputData, outputInfo_.tensorType, output_.size(), scale, zeroPoint,
                                  output_.data());
    LiteRtUnlockTensorBuffer(outputBuffer_);
    if (!ok) return fail("Could not read a LiteRT output tensor");
    DecodeParams params;
    params.minScore = minScore_.load(std::memory_order_relaxed);
    params.modelSize = inputSize_;
    ModelBox boxes[kMaxDetections];
    const int count = decodeDetections(output_.data(), outputRows_, outputCols_, spec_, params, profile_, boxes, kMaxDetections);
    const float screenPerCapture = frame.geometry.screenPerCapture();
    batch.count = count;
    for (int i = 0; i < count; ++i) batch.detections[i] = mapToScreen(boxes[i], frame.roi, frame.geometry, inputSize_);
    batch.scanned.left = static_cast<float>(frame.roi.x) * screenPerCapture;
    batch.scanned.top = static_cast<float>(frame.roi.y) * screenPerCapture;
    batch.scanned.right = static_cast<float>(frame.roi.x + frame.roi.side) * screenPerCapture;
    batch.scanned.bottom = static_cast<float>(frame.roi.y + frame.roi.side) * screenPerCapture;
    batch.captureNs = frame.captureTimeNs;
    batch.inferenceMs = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - start).count();
    return true;
}

}  // namespace aimbuddy
