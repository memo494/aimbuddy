#include "core/processor_choice.h"
#include "test_harness.h"

using namespace aimbuddy;

namespace {

GateMeasurement measured(float cpuMs, float gpuMs, int agreement) {
    GateMeasurement m;
    m.gpuReady = gpuMs > 0.0f;
    m.cpuMs = cpuMs;
    m.gpuMs = gpuMs;
    m.agreement = agreement;
    return m;
}

}  // namespace

TEST(processor_setting_numbers_map_to_choices) {
    CHECK(processorFrom(0) == Processor::kAuto);
    CHECK(processorFrom(1) == Processor::kCpu);
    CHECK(processorFrom(2) == Processor::kGpu);
    CHECK(processorFrom(3) == Processor::kAuto);
    CHECK(processorFrom(-1) == Processor::kAuto);
}

TEST(processor_auto_takes_the_gpu_only_when_clearly_faster_and_right) {
    CHECK(decideBackend(Processor::kAuto, measured(20.0f, 10.0f, 1), 0.8f).useGpu);
    // Faster, but not by the margin: the GPU is shared with the game.
    CHECK(!decideBackend(Processor::kAuto, measured(20.0f, 17.0f, 1), 0.8f).useGpu);
    // Faster and wrong is no use.
    CHECK(!decideBackend(Processor::kAuto, measured(20.0f, 10.0f, 0), 0.8f).useGpu);
    // No GPU, or a failed timing.
    CHECK(!decideBackend(Processor::kAuto, measured(20.0f, -1.0f, -1), 0.8f).useGpu);
    CHECK(!decideBackend(Processor::kAuto, measured(-1.0f, 10.0f, 1), 0.8f).useGpu);
}

TEST(processor_chosen_gpu_is_used_even_when_slower_but_not_when_wrong) {
    CHECK(decideBackend(Processor::kGpu, measured(-1.0f, 40.0f, 1), 0.8f).useGpu);
    CHECK(decideBackend(Processor::kGpu, measured(10.0f, 40.0f, 1), 0.8f).useGpu);
    // A wrong answer would leave the detector blind: the CPU stays, and the reason says why.
    const GateVerdict differs = decideBackend(Processor::kGpu, measured(-1.0f, 40.0f, 0), 0.8f);
    CHECK(!differs.useGpu);
    CHECK(differs.reason[0] != '\0');
    // A GPU that cannot run the model at all leaves the CPU in use, and says so.
    const GateVerdict missing = decideBackend(Processor::kGpu, measured(-1.0f, -1.0f, -1), 0.8f);
    CHECK(!missing.useGpu);
    CHECK(missing.reason[0] != '\0');
}

TEST(processor_chosen_cpu_is_always_the_cpu) {
    CHECK(!decideBackend(Processor::kCpu, measured(40.0f, 5.0f, 1), 0.8f).useGpu);
}
