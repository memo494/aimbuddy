// Tests for the detector-backend preference (core/detector_backend.h): which
// processor runs the detector, and the rule that turns the choice, two startup
// timings and an output check into a backend.
//
// The timing and the agreement check themselves live in YoloDetector and
// DetectionPipeline, which need ncnn / Android and cannot run on the host;
// what is tested here is the exact decision both of them use, so a forced
// mode cannot silently behave like automatic. The re-time gate's side of the
// rule -- a forced backend never flips -- is the same predicate the pipeline
// checks in maybeRetimeGate().

#include <cstring>

#include "core/detector_backend.h"
#include "test_harness.h"

using namespace aimbuddy;

namespace {

constexpr int kAuto = static_cast<int>(DetectorBackendPreference::kAutomatic);
constexpr int kCpu = static_cast<int>(DetectorBackendPreference::kCpu);
constexpr int kGpu = static_cast<int>(DetectorBackendPreference::kGpu);

}  // namespace

TEST(detector_backend_preference_names_and_clamps) {
    CHECK(std::strcmp(detectorBackendPreferenceName(kAuto), "automatic") == 0);
    CHECK(std::strcmp(detectorBackendPreferenceName(kCpu), "forced CPU") == 0);
    CHECK(std::strcmp(detectorBackendPreferenceName(kGpu), "forced GPU") == 0);
    CHECK(std::strcmp(detectorBackendPreferenceName(99), "automatic") == 0);   // an unknown value reads as automatic

    CHECK(clampDetectorBackendPreference(kAuto) == kAuto);
    CHECK(clampDetectorBackendPreference(kCpu) == kCpu);
    CHECK(clampDetectorBackendPreference(kGpu) == kGpu);
    CHECK(clampDetectorBackendPreference(9) == kGpu);
    CHECK(clampDetectorBackendPreference(-1) == kAuto);
}

TEST(detector_backend_forced_cpu_never_attempts_the_gpu) {
    // Forced CPU skips loading the GPU net entirely: no attempt, and no use even if the
    // GPU would have been faster and agreeing.
    CHECK(!shouldAttemptGpu(kCpu));
    CHECK(!useGpuBackend(20.0f, 5.0f, true, kCpu));
    CHECK(!useGpuBackend(20.0f, 5.0f, false, kCpu));
    CHECK(detectorBackendIsForced(kCpu));
}

TEST(detector_backend_forced_gpu_uses_the_gpu_however_slow) {
    CHECK(shouldAttemptGpu(kGpu));
    CHECK(detectorBackendIsForced(kGpu));
    // The 0.80 bar is skipped: the point of forcing the GPU is the comparison, so even a GPU
    // five times slower than the CPU is used -- provided it loads, times and agrees.
    CHECK(useGpuBackend(10.0f, 50.0f, true, kGpu));
    CHECK(useGpuBackend(10.0f, 10.5f, true, kGpu));
    CHECK(useGpuBackend(10.0f, 5.0f, true, kGpu));
}

TEST(detector_backend_forced_gpu_falls_back_to_cpu_on_parity_failure) {
    // Fast and wrong is no use, in any mode: a GPU whose answer disagrees with the CPU's is
    // never used, even when forced and even when faster.
    CHECK(!useGpuBackend(10.0f, 5.0f, false, kGpu));
    CHECK(!useGpuBackend(10.0f, 50.0f, false, kGpu));
}

TEST(detector_backend_forced_gpu_falls_back_when_a_timing_failed) {
    // A backend that could not be timed (-1) cannot be chosen, forced or not: the fallback is
    // the CPU, which did time.
    CHECK(!useGpuBackend(10.0f, -1.0f, true, kGpu));
    CHECK(!useGpuBackend(-1.0f, 5.0f, true, kGpu));
    CHECK(!useGpuBackend(-1.0f, -1.0f, true, kGpu));
}

TEST(detector_backend_automatic_keeps_todays_gate) {
    CHECK(shouldAttemptGpu(kAuto));
    CHECK(!detectorBackendIsForced(kAuto));
    // Today's rule, unchanged: clearly faster (below 80% of the CPU) and agreeing.
    CHECK(useGpuBackend(20.0f, 10.0f, true, kAuto));
    CHECK(useGpuBackend(20.0f, 15.9f, true, kAuto));
    CHECK(!useGpuBackend(20.0f, 16.5f, true, kAuto));   // at the bar is not clearly faster
    CHECK(!useGpuBackend(20.0f, 25.0f, true, kAuto));   // slower loses
    CHECK(!useGpuBackend(20.0f, 5.0f, false, kAuto));   // faster but disagreeing loses
    CHECK(!useGpuBackend(20.0f, -1.0f, true, kAuto));   // untimed loses
}

TEST(detector_backend_a_forced_backend_never_re_times) {
    // maybeRetimeGate() returns early on this predicate, so a forced backend never flips
    // mid-session; automatic leaves the gate alone. The gate policy tests cover what the
    // gate does once it is allowed to run.
    CHECK(detectorBackendIsForced(kCpu));
    CHECK(detectorBackendIsForced(kGpu));
    CHECK(!detectorBackendIsForced(kAuto));
}
