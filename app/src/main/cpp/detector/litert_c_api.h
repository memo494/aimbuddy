// Minimal declarations for the LiteRT 2.3.2 CompiledModel C API.
//
// Only the functions and types this detector calls, transcribed from the
// official headers (Apache-2.0, google-ai-edge/LiteRT tag v2.3.2):
//   litert/c/litert_common.h, litert_environment.h, litert_model.h,
//   litert_model_types.h, litert_layout.h, litert_options.h,
//   litert_compiled_model.h, litert_tensor_buffer.h,
//   litert_tensor_buffer_requirements.h
// The full headers were not vendored: litert_tensor_buffer.h alone pulls in
// six more headers (GL/OpenCL/WebGPU type headers) that this detector never
// touches. The declarations below are ABI-identical to the official ones:
// opaque handles are pointers, LiteRtLayout / LiteRtRankedTensorType /
// LiteRtQuantizationPerTensor are copied verbatim (including the bit-field
// note and the static_assert sizes from the official headers).
//
// Linked from the same libLiteRt.so 2.3.2 the TFLite C API already uses;
// no new AAR. The repo CI link is the proof the symbols are exported.

#ifndef AIMBUDDY_DETECTOR_LITERT_C_API_H
#define AIMBUDDY_DETECTOR_LITERT_C_API_H

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Opaque handles (LITERT_DEFINE_HANDLE in the official headers).
typedef struct LiteRtAcceleratorT* LiteRtAccelerator;
typedef struct LiteRtCompiledModelT* LiteRtCompiledModel;
typedef struct LiteRtEnvironmentT* LiteRtEnvironment;
typedef struct LiteRtEnvironmentOptionsT* LiteRtEnvironmentOptions;
typedef struct LiteRtModelT* LiteRtModel;
typedef struct LiteRtOpT* LiteRtOp;
typedef struct LiteRtOptionsT* LiteRtOptions;
typedef struct LiteRtSignatureT* LiteRtSignature;
typedef struct LiteRtSubgraphT* LiteRtSubgraph;
typedef struct LiteRtTensorT* LiteRtTensor;
typedef struct LiteRtTensorBufferT* LiteRtTensorBuffer;
typedef struct LiteRtTensorBufferRequirementsT* LiteRtTensorBufferRequirements;
typedef struct LiteRtWeightsT* LiteRtWeights;

// Environment options are only ever passed as (0, nullptr) here; the type is
// deliberately incomplete.
struct LiteRtEnvOption;

typedef enum {
    kLiteRtStatusOk = 0,
    kLiteRtStatusErrorInvalidArgument = 1,
    kLiteRtStatusErrorMemoryAllocationFailure = 2,
    kLiteRtStatusErrorRuntimeFailure = 3,
    kLiteRtStatusErrorMissingInputTensor = 4,
    kLiteRtStatusErrorUnsupported = 5,
    kLiteRtStatusErrorNotFound = 6,
    kLiteRtStatusErrorTimeoutExpired = 7,
    kLiteRtStatusErrorWrongVersion = 8,
    kLiteRtStatusErrorUnknown = 9,
    kLiteRtStatusErrorAlreadyExists = 10,
    kLiteRtStatusCancelled = 100,
    kLiteRtStatusErrorFileIO = 500,
    kLiteRtStatusErrorInvalidFlatbuffer = 501,
    kLiteRtStatusErrorDynamicLoading = 502,
    kLiteRtStatusErrorSerialization = 503,
    kLiteRtStatusErrorCompilation = 504,
    kLiteRtStatusErrorIndexOOB = 1000,
    kLiteRtStatusErrorInvalidIrType = 1001,
    kLiteRtStatusErrorInvalidGraphInvariant = 1002,
    kLiteRtStatusErrorGraphModification = 1003,
    kLiteRtStatusErrorInvalidToolConfig = 1500,
    kLiteRtStatusLegalizeNoMatch = 2000,
    kLiteRtStatusErrorInvalidLegalization = 2001,
    kLiteRtStatusPatternNoMatch = 3000,
    kLiteRtStatusInvalidTransformation = 3001,
    kLiteRtStatusErrorUnsupportedRuntimeVersion = 4000,
    kLiteRtStatusErrorUnsupportedCompilerVersion = 4001,
    kLiteRtStatusErrorIncompatibleByteCodeVersion = 4002,
    kLiteRtStatusErrorUnsupportedOpShapeInferer = 5000,
    kLiteRtStatusErrorShapeInferenceFailed = 5001,
} LiteRtStatus;

const char* LiteRtGetStatusString(LiteRtStatus status);

typedef enum LiteRtHwAccelerators {
    kLiteRtHwAcceleratorNone = 0,
    kLiteRtHwAcceleratorCpu = 1 << 0,
    kLiteRtHwAcceleratorGpu = 1 << 1,
    kLiteRtHwAcceleratorNpu = 1 << 2,
} LiteRtHwAccelerators;

typedef int LiteRtHwAcceleratorSet;
typedef size_t LiteRtParamIndex;

typedef enum {
    kLiteRtTensorBufferLockModeRead = 0,
    kLiteRtTensorBufferLockModeWrite = 1,
    kLiteRtTensorBufferLockModeReadWrite = 2,
} LiteRtTensorBufferLockMode;

// Max number of dimensions in any ranked tensor type.
#define LITERT_TENSOR_MAX_RANK 8

// Copied verbatim from litert/c/litert_layout.h (ABI stable, see the note
// there about the shared underlying type of the two bit-fields).
typedef struct {
    unsigned int rank : 7;
    unsigned int has_strides : 1;
    int32_t dimensions[LITERT_TENSOR_MAX_RANK];
    uint32_t strides[LITERT_TENSOR_MAX_RANK];
} LiteRtLayout;

#if defined(__cplusplus) && defined(__SIZEOF_POINTER__) && __SIZEOF_POINTER__ == 8
static_assert(sizeof(LiteRtLayout) == 68, "LiteRtLayout size mismatch");
static_assert(offsetof(LiteRtLayout, dimensions) == 4, "LiteRtLayout dimensions offset mismatch");
static_assert(offsetof(LiteRtLayout, strides) == 36, "LiteRtLayout strides offset mismatch");
#endif

typedef enum {
    kLiteRtElementTypeNone = 0,
    kLiteRtElementTypeBool = 6,
    kLiteRtElementTypeInt2 = 20,
    kLiteRtElementTypeInt4 = 18,
    kLiteRtElementTypeInt8 = 9,
    kLiteRtElementTypeInt16 = 7,
    kLiteRtElementTypeInt32 = 2,
    kLiteRtElementTypeInt64 = 4,
    kLiteRtElementTypeUInt4 = 21,
    kLiteRtElementTypeUInt8 = 3,
    kLiteRtElementTypeUInt16 = 17,
    kLiteRtElementTypeUInt32 = 16,
    kLiteRtElementTypeUInt64 = 13,
    kLiteRtElementTypeFloat8E4M3FN = 22,
    kLiteRtElementTypeFloat8E5M2 = 23,
    kLiteRtElementTypeFloat16 = 10,
    kLiteRtElementTypeBFloat16 = 19,
    kLiteRtElementTypeFloat32 = 1,
    kLiteRtElementTypeFloat64 = 11,
    kLiteRtElementTypeComplex64 = 8,
    kLiteRtElementTypeComplex128 = 12,
    kLiteRtElementTypeTfResource = 14,
    kLiteRtElementTypeTfString = 5,
    kLiteRtElementTypeTfVariant = 15,
} LiteRtElementType;

// Copied verbatim from litert/c/litert_model_types.h (ABI stable).
typedef struct {
    LiteRtElementType element_type;
    LiteRtLayout layout;
} LiteRtRankedTensorType;

#if defined(__cplusplus) && defined(__SIZEOF_POINTER__) && __SIZEOF_POINTER__ == 8
static_assert(sizeof(LiteRtRankedTensorType) == 72, "LiteRtRankedTensorType size mismatch");
static_assert(offsetof(LiteRtRankedTensorType, layout) == 4,
              "LiteRtRankedTensorType layout offset mismatch");
#endif

// Copied verbatim from litert/c/litert_model_types.h (ABI stable).
typedef struct {
    float scale;
    int64_t zero_point;
} LiteRtQuantizationPerTensor;

#if defined(__cplusplus) && defined(__SIZEOF_POINTER__) && __SIZEOF_POINTER__ == 8
static_assert(sizeof(LiteRtQuantizationPerTensor) == 16,
              "LiteRtQuantizationPerTensor size mismatch");
static_assert(offsetof(LiteRtQuantizationPerTensor, scale) == 0,
              "LiteRtQuantizationPerTensor scale offset mismatch");
static_assert(offsetof(LiteRtQuantizationPerTensor, zero_point) == 8,
              "LiteRtQuantizationPerTensor zero_point offset mismatch");
#endif

// Environment (litert_environment.h).
LiteRtStatus LiteRtCreateEnvironment(int num_options, const LiteRtEnvOption* options,
                                     LiteRtEnvironment* environment);
void LiteRtDestroyEnvironment(LiteRtEnvironment environment);

// Model (litert_model.h).
LiteRtStatus LiteRtCreateModelFromFile(LiteRtEnvironment environment, const char* filename,
                                       LiteRtModel* model);
void LiteRtDestroyModel(LiteRtModel model);
LiteRtStatus LiteRtGetNumModelSignatures(LiteRtModel model, LiteRtParamIndex* num_signatures);
LiteRtStatus LiteRtGetModelSignature(LiteRtModel model, LiteRtParamIndex signature_index,
                                     LiteRtSignature* signature);
LiteRtStatus LiteRtGetNumSignatureInputs(LiteRtSignature signature, LiteRtParamIndex* num_inputs);
LiteRtStatus LiteRtGetSignatureInputTensorByIndex(LiteRtSignature signature,
                                                  LiteRtParamIndex input_idx, LiteRtTensor* tensor);
LiteRtStatus LiteRtGetNumSignatureOutputs(LiteRtSignature signature, LiteRtParamIndex* num_outputs);
LiteRtStatus LiteRtGetSignatureOutputTensorByIndex(LiteRtSignature signature,
                                                   LiteRtParamIndex output_idx, LiteRtTensor* tensor);
LiteRtStatus LiteRtGetRankedTensorType(LiteRtTensor tensor,
                                       LiteRtRankedTensorType* ranked_tensor_type);
LiteRtStatus LiteRtGetPerTensorQuantization(LiteRtTensor tensor,
                                            LiteRtQuantizationPerTensor* per_tensor_quantization);

// Compilation options (litert_options.h).
LiteRtStatus LiteRtCreateOptions(LiteRtOptions* options);
void LiteRtDestroyOptions(LiteRtOptions options);
LiteRtStatus LiteRtSetOptionsHardwareAccelerators(LiteRtOptions options,
                                                  LiteRtHwAcceleratorSet hardware_accelerators);

// Compiled model (litert_compiled_model.h).
LiteRtStatus LiteRtCreateCompiledModel(LiteRtEnvironment environment, LiteRtModel model,
                                       LiteRtOptions compilation_options,
                                       LiteRtCompiledModel* compiled_model);
LiteRtStatus LiteRtGetCompiledModelInputBufferRequirements(
    LiteRtCompiledModel compiled_model, LiteRtParamIndex signature_index,
    LiteRtParamIndex input_index, LiteRtTensorBufferRequirements* buffer_requirements);
LiteRtStatus LiteRtGetCompiledModelOutputBufferRequirements(
    LiteRtCompiledModel compiled_model, LiteRtParamIndex signature_index,
    LiteRtParamIndex output_index, LiteRtTensorBufferRequirements* buffer_requirements);
LiteRtStatus LiteRtRunCompiledModel(LiteRtCompiledModel compiled_model,
                                    LiteRtParamIndex signature_index, size_t num_input_buffers,
                                    LiteRtTensorBuffer* input_buffers, size_t num_output_buffers,
                                    LiteRtTensorBuffer* output_buffers);
LiteRtStatus LiteRtCompiledModelIsNonCpuFullyAccelerated(LiteRtCompiledModel compiled_model,
                                                         bool* non_cpu_fully_accelerated);
void LiteRtDestroyCompiledModel(LiteRtCompiledModel compiled_model);
// True when the whole graph runs on a GPU or NPU, with no node left on the CPU.
LiteRtStatus LiteRtCompiledModelIsNonCpuFullyAccelerated(LiteRtCompiledModel compiled_model,
                                                         bool* non_cpu_fully_accelerated);

// Tensor buffers (litert_tensor_buffer.h).
LiteRtStatus LiteRtCreateManagedTensorBufferFromRequirements(
    LiteRtEnvironment env, const LiteRtRankedTensorType* tensor_type,
    LiteRtTensorBufferRequirements requirements, LiteRtTensorBuffer* buffer);
LiteRtStatus LiteRtLockTensorBuffer(LiteRtTensorBuffer tensor_buffer, void** host_mem_addr,
                                    LiteRtTensorBufferLockMode lock_mode);
LiteRtStatus LiteRtUnlockTensorBuffer(LiteRtTensorBuffer buffer);
void LiteRtDestroyTensorBuffer(LiteRtTensorBuffer buffer);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // AIMBUDDY_DETECTOR_LITERT_C_API_H
