#ifndef AIMBUDDY_CORE_PROCESSOR_CHOICE_H
#define AIMBUDDY_CORE_PROCESSOR_CHOICE_H

namespace aimbuddy {

/// Which processor the player wants the detection model on. Automatic times the CPU against the
/// GPU and keeps the clearly faster one; the other two choices are obeyed without timing anything.
enum class Processor : int {
    kAuto = 0,
    kCpu = 1,
    kGpu = 2,
};

/// The setting's number as a Processor; anything out of range is Automatic.
inline Processor processorFrom(int value) {
    switch (value) {
        case 1: return Processor::kCpu;
        case 2: return Processor::kGpu;
        default: return Processor::kAuto;
    }
}

inline const char* processorName(Processor processor) {
    switch (processor) {
        case Processor::kCpu: return "CPU (chosen)";
        case Processor::kGpu: return "GPU (chosen)";
        case Processor::kAuto: break;
    }
    return "Automatic";
}

/// What the gate measured, for the decision and for the session log. A time below zero was not
/// measured; `agreement` is -1 when the GPU's answer was not checked, else 0 or 1.
struct GateMeasurement {
    bool gpuReady = false;      ///< A GPU network (Vulkan or LiteRT) is loaded and ran.
    float cpuMs = -1.0f;
    float gpuMs = -1.0f;
    int agreement = -1;
    float agreementError = 0.0f;   ///< Largest difference, as a share of the CPU's range.
};

/// The gate's decision and the reason for it, in words for the session log.
struct GateVerdict {
    bool useGpu = false;
    const char* reason = "";
};

/**
 * Chooses the processor. A chosen CPU is obeyed. A chosen GPU is used whenever it runs and gives the
 * CPU's answer, even when it is slower; a GPU whose answer is wrong is not used even when chosen, since
 * the detector would then see nobody (on a Mali-G720 the NCNN Vulkan path returned an unusable answer),
 * and the reason says so. Automatic uses the GPU only when it is loaded, gives the CPU's answer, and is
 * faster than `mustBeFasterBy` times the CPU's time.
 */
inline GateVerdict decideBackend(Processor processor, const GateMeasurement& m, float mustBeFasterBy) {
    if (processor == Processor::kCpu) {
        return {false, "CPU chosen in the settings"};
    }
    if (processor == Processor::kGpu) {
        if (!m.gpuReady) {
            return {false, "GPU chosen but it could not run the model; the CPU is used"};
        }
        if (m.agreement == 0) {
            return {false, "GPU chosen, but its answer is wrong on this phone; the CPU is used"};
        }
        return {true, "GPU chosen in the settings"};
    }
    if (!m.gpuReady) {
        return {false, "no usable GPU for this model"};
    }
    if (m.cpuMs <= 0.0f || m.gpuMs <= 0.0f) {
        return {false, "timing failed"};
    }
    if (m.gpuMs >= m.cpuMs * mustBeFasterBy) {
        return {false, "the GPU is not clearly faster"};
    }
    if (m.agreement == 0) {
        return {false, "the GPU's answer differs from the CPU's"};
    }
    return {true, "the GPU is clearly faster"};
}

}  // namespace aimbuddy

#endif  // AIMBUDDY_CORE_PROCESSOR_CHOICE_H
