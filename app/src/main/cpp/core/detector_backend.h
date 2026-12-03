// Copyright (c) 2026 AimBuddy contributors.
// SPDX-License-Identifier: Apache-2.0
//
// Which processor runs the detector: the player's choice, and the rule that
// turns that choice, two startup timings and an output check into a backend.
//
// The choice is 0 automatic, 1 CPU, 2 GPU (the "detectorBackend" setting).
// Automatic is today's behaviour: the GPU is used only when it is clearly
// faster than the CPU and gives the CPU's answer. Forcing a backend is the
// comparison tool for a phone that stutters in fights: forced CPU never even
// loads the GPU net, forced GPU uses it whenever it loads and agrees, however
// slow -- fast and wrong is still no use, so the agreement check is never
// skipped. A forced backend never flips mid-session; the re-time gate stays
// shut while one is forced (see DetectionPipeline::maybeRetimeGate).
//
// This is the decision part only, header-only so the host tests can drive the
// exact same decision the pipeline and YoloDetector use; the timing and the
// agreement check themselves live there.
#pragma once

#include <algorithm>

namespace aimbuddy {

/// The player's choice of processor for the detector: 0 automatic, 1 CPU, 2 GPU.
enum class DetectorBackendPreference : int {
    kAutomatic = 0,
    kCpu = 1,
    kGpu = 2,
};

/// The GPU is shared with the game, so in automatic mode it must beat the
/// CPU by this share to be used: the GPU time below this multiple of the CPU
/// time. The same margin the re-time gate uses to flip (GatePolicy::kFlipMargin).
constexpr float kGpuMustBeFasterBy = 0.80f;

/// What the setting says, in words, for the session log.
inline const char* detectorBackendPreferenceName(int preference) {
    switch (preference) {
        case static_cast<int>(DetectorBackendPreference::kCpu): return "forced CPU";
        case static_cast<int>(DetectorBackendPreference::kGpu): return "forced GPU";
        case static_cast<int>(DetectorBackendPreference::kAutomatic): return "automatic";
        default: return "automatic";
    }
}

/// Brings a stored preference into its allowed range, 0 to 2.
inline int clampDetectorBackendPreference(int preference) {
    return std::clamp(preference, static_cast<int>(DetectorBackendPreference::kAutomatic),
                      static_cast<int>(DetectorBackendPreference::kGpu));
}

/// True when the player picked a backend, so the startup choice is final and
/// the re-time gate must never flip it mid-session.
inline bool detectorBackendIsForced(int preference) {
    return preference == static_cast<int>(DetectorBackendPreference::kCpu) ||
           preference == static_cast<int>(DetectorBackendPreference::kGpu);
}

/// Whether the GPU is even attempted at startup: forced CPU skips loading the
/// GPU net entirely, which saves the seconds its load takes and the memory it
/// holds. Automatic and forced GPU both attempt it.
inline bool shouldAttemptGpu(int preference) {
    return preference != static_cast<int>(DetectorBackendPreference::kCpu);
}

/// Whether the GPU runs the detector, from the two startup timings (median
/// milliseconds, or -1 when a timing failed) and whether the GPU gave the
/// CPU's answer on the probe picture.
///
/// Forced CPU never uses the GPU. Forced GPU uses it whenever it loaded, was
/// timed and agreed, however slow: the 0.80 bar is skipped, because the point
/// is the comparison. Automatic keeps today's rule: clearly faster and
/// agreeing. A disagreeing GPU is never used, in any mode.
inline bool useGpuBackend(float cpuMs, float gpuMs, bool outputsAgree, int preference) {
    if (!outputsAgree || cpuMs <= 0.0f || gpuMs <= 0.0f) {
        return false;
    }
    if (preference == static_cast<int>(DetectorBackendPreference::kCpu)) {
        return false;
    }
    if (preference == static_cast<int>(DetectorBackendPreference::kGpu)) {
        return true;
    }
    return gpuMs < cpuMs * kGpuMustBeFasterBy;
}

}  // namespace aimbuddy
