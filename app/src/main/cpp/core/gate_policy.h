// Copyright (c) 2026 AimBuddy contributors.
// SPDX-License-Identifier: Apache-2.0
//
// Decides when the backend gate (NCNN CPU vs Vulkan, or TFLite CPU vs LiteRT GPU)
// should be re-timed, and when a re-timing flips the backend.
//
// The two gates run once, at pipeline start, and never again. That is wrong when the
// load changes mid-session: the game saturates the GPU while the player fights, or the
// phone heats up, and the backend that won the startup race is no longer the fastest.
// This policy is the decision part only; the timing itself lives in YoloDetector and
// DetectionPipeline, and the bench drives a copy of this policy directly.
//
// Design (see docs, "Backend gate re-timing"):
//  * Re-time only the challenger, on the pipeline thread, between frames. One full
//    re-timing costs ~3 s of pipeline-thread time with no detections (the tracker
//    coasts 350 ms and then forgets); the challenger-only half is ~1.5 s, which is
//    still a lost lock -- so a re-time is only ever started when nothing is locked.
//  * The incumbent is never timed again: its live, smoothed inference time is the
//    reference, and a re-time must compare like with like (end-to-end detect() time,
//    the quantity recordStats() smooths), not the NCNN gate's network-only time.
//  * A flip needs a confirmed, margined win: the challenger below 80% of the
//    incumbent, confirmed twice, with at least 60 s between switches. A single
//    winning measurement flips only if the dwell has elapsed since the last switch.
//  * The trigger fires on degradation (smoothed inference time 1.5x the startup
//    baseline, or frame age over 100 ms) on two consecutive 5 s evaluations, or on
//    the 60 s cooldown since the session started -- a backend that was never re-timed
//    is re-timed once a minute even when it has not degraded, in case the other
//    backend got faster.
//  * The caller suppresses a re-time while locked (a confirmed or coasting track --
//    and the trigger bot only fires when locked, so the lock is also the proxy for
//    firing: the pipeline cannot see the aim loop's firing state) and while the
//    thermal governor has thinned detections to 15/s (SEVERE). A degradation counter
//    is not reset by a suppressed evaluation, so the re-time fires at the next lull.
#pragma once

#include <cstdint>

namespace aimbuddy {

/// When to re-time the backend gate, and when a re-timing flips the backend.
/// Header-only so the bench can drive the exact same decision the pipeline uses.
class GatePolicy {
public:
    /// How often the trigger is evaluated, in nanoseconds (5 s, matching the
    /// Pipeline: stats line). Shorter would thrash; longer would miss the lull.
    static constexpr int64_t kEvalIntervalNs = 5'000'000'000LL;
    /// Degradation: the smoothed inference time reaches this multiple of the
    /// startup baseline, or the frame age reaches kFrameAgeTriggerMs.
    static constexpr float kDegradationFactor = 1.5f;
    static constexpr float kFrameAgeTriggerMs = 100.0f;
    /// Consecutive degraded evaluations before the trigger fires.
    static constexpr int kConfirmTicks = 2;
    /// How long after a re-time (and after session start) before the trigger may
    /// fire again, in nanoseconds (60 s). The trigger also fires once per 60 s
    /// even without degradation, so a backend is re-timed on a schedule.
    static constexpr int64_t kRetimeCooldownNs = 60'000'000'000LL;
    /// A challenger must beat the incumbent by this margin to flip: challenger
    /// below kFlipMargin times the incumbent (0.80, the margin the startup gates
    /// already use). A smaller win is not worth the 1.5 s blackout.
    static constexpr float kFlipMargin = 0.80f;
    /// Minimum time between backend switches, in nanoseconds (60 s). A flip is
    /// expensive (it costs a lock), so two switches must never be close together.
    static constexpr int64_t kDwellNs = 60'000'000'000LL;

    /// Evaluates the trigger. Returns true when a re-time should start now.
    ///
    /// `inferenceMs` and `frameAgeMs` are the pipeline's smoothed values from
    /// recordStats(). `locked` means a confirmed or coasting track is being
    /// followed (and, as a proxy, the trigger bot may be firing); `severeHot`
    /// means the thermal governor has thinned detections to 15/s. Either one
    /// suppresses the re-time, but does not reset the degradation counter.
    bool shouldRetime(float inferenceMs, float frameAgeMs, bool locked, bool severeHot,
                      int64_t nowNs) {
        if (inferenceMs <= 0.0f) {
            return false;
        }
        if (baselineMs_ <= 0.0f) {
            // First sample: the startup latency is the baseline everything later
            // is compared against. It is also the first evaluation's input, so
            // the very first call can never fire (it cannot be degraded against
            // itself).
            baselineMs_ = inferenceMs;
            firstSeenNs_ = nowNs;
        }
        if (nowNs - lastEvalNs_ < kEvalIntervalNs) {
            return false;
        }
        lastEvalNs_ = nowNs;
        if (inferenceMs >= baselineMs_ * kDegradationFactor || frameAgeMs >= kFrameAgeTriggerMs) {
            ++degradedTicks_;
        } else {
            degradedTicks_ = 0;
        }
        if (locked || severeHot) {
            return false;
        }
        const bool retimeDue =
            lastRetimeNs_ < 0 || nowNs - lastRetimeNs_ >= kRetimeCooldownNs;
        if (!retimeDue) {
            return false;
        }
        const bool cooldownDue = nowNs - firstSeenNs_ >= kRetimeCooldownNs;
        return degradedTicks_ >= kConfirmTicks || cooldownDue;
    }

    /// Records the outcome of a re-timing. Returns true when the backend should
    /// flip to the challenger now.
    ///
    /// A win needs confirming: two consecutive wins flip, or one win flips if the
    /// dwell since the last switch has elapsed (the usual case -- the last switch
    /// was more than 60 s ago, or there has never been one). A loss, or a failed
    /// timing (non-positive), resets the confirmation count.
    bool recordRetimeResult(float challengerMs, float incumbentMs, int64_t nowNs) {
        if (challengerMs <= 0.0f || incumbentMs <= 0.0f) {
            confirmations_ = 0;
            return false;
        }
        if (challengerMs >= incumbentMs * kFlipMargin) {
            confirmations_ = 0;
            return false;
        }
        ++confirmations_;
        const bool dwellElapsed = lastSwitchNs_ < 0 || nowNs - lastSwitchNs_ >= kDwellNs;
        if (confirmations_ >= 2 || dwellElapsed) {
            confirmations_ = 0;
            lastSwitchNs_ = nowNs;
            return true;
        }
        return false;
    }

    /// Records that a re-timing just ran, so the trigger does not fire again
    /// until the cooldown has passed. Call this when the re-time starts, whether
    /// or not it flips.
    void noteRetime(int64_t nowNs) { lastRetimeNs_ = nowNs; }

    float baselineMs() const { return baselineMs_; }
    int degradedTicks() const { return degradedTicks_; }
    int confirmations() const { return confirmations_; }
    int64_t lastRetimeNs() const { return lastRetimeNs_; }
    int64_t lastSwitchNs() const { return lastSwitchNs_; }

private:
    float baselineMs_ = 0.0f;      ///< Smoothed inference time at startup.
    int64_t firstSeenNs_ = 0;      ///< When the first sample arrived.
    int64_t lastEvalNs_ = 0;       ///< When the trigger was last evaluated.
    int degradedTicks_ = 0;        ///< Consecutive degraded evaluations.
    int confirmations_ = 0;        ///< Consecutive re-timing wins.
    int64_t lastRetimeNs_ = -1;    ///< When the last re-timing ran (-1: never).
    int64_t lastSwitchNs_ = -1;    ///< When the backend last switched (-1: never).
};

}  // namespace aimbuddy
