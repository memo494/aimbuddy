// Copyright (c) 2026 AimBuddy contributors.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "core/gate_policy.h"
#include "test_harness.h"

using namespace aimbuddy;

namespace {

constexpr int64_t kNsPerSec = 1'000'000'000LL;

/// Simulated time: the policy only ever sees nanoseconds, so whole seconds keep
/// the 5 s evaluation grid exact.
int64_t at(int seconds) { return static_cast<int64_t>(seconds) * kNsPerSec; }

/// Drives the policy through one 5 s evaluation with healthy values.
bool healthyTick(GatePolicy& policy, int seconds) {
    return policy.shouldRetime(100.0f, 50.0f, false, false, at(seconds));
}

/// Drives the policy through one 5 s evaluation with degraded values (the GPU
/// slowed under the game: inference time nearly doubled, frame age over 100 ms).
bool degradedTick(GatePolicy& policy, int seconds) {
    return policy.shouldRetime(180.0f, 150.0f, false, false, at(seconds));
}

}  // namespace

TEST(gate_policy_first_call_sets_the_baseline_and_never_fires) {
    GatePolicy policy;
    CHECK(!policy.shouldRetime(100.0f, 50.0f, false, false, at(0)));
    CHECK_NEAR(policy.baselineMs(), 100.0f, 0.001f);
    // Even a terrible first sample cannot fire: it is degraded against itself.
    GatePolicy cold;
    CHECK(!cold.shouldRetime(400.0f, 300.0f, false, false, at(0)));
    CHECK_NEAR(cold.baselineMs(), 400.0f, 0.001f);
}

TEST(gate_policy_single_spike_does_not_fire_and_a_healthy_reading_resets_it) {
    GatePolicy policy;
    CHECK(!healthyTick(policy, 0));
    CHECK(!healthyTick(policy, 5));
    // One degraded evaluation arms the counter but does not fire.
    CHECK(!degradedTick(policy, 10));
    CHECK(policy.degradedTicks() == 1);
    // The next reading is healthy again: the counter resets, no re-time.
    CHECK(!healthyTick(policy, 15));
    CHECK(policy.degradedTicks() == 0);
}

TEST(gate_policy_two_consecutive_degraded_ticks_fire) {
    GatePolicy policy;
    CHECK(!healthyTick(policy, 0));
    CHECK(!healthyTick(policy, 5));
    CHECK(!degradedTick(policy, 10));
    CHECK(degradedTick(policy, 15));
    CHECK(policy.degradedTicks() == 2);
}

TEST(gate_policy_frame_age_alone_is_degradation) {
    GatePolicy policy;
    CHECK(!healthyTick(policy, 0));
    CHECK(!healthyTick(policy, 5));
    // Inference time is fine, but the frame is 120 ms old: the detector is slow.
    CHECK(!policy.shouldRetime(100.0f, 120.0f, false, false, at(10)));
    CHECK(policy.degradedTicks() == 1);
    CHECK(policy.shouldRetime(100.0f, 120.0f, false, false, at(15)));
}

TEST(gate_policy_locked_suppresses_but_the_counter_survives_to_the_lull) {
    GatePolicy policy;
    CHECK(!healthyTick(policy, 0));
    CHECK(!healthyTick(policy, 5));
    CHECK(!degradedTick(policy, 10));
    // Degraded again, but a target is locked: no re-time mid-fight, and the
    // trigger bot only fires when locked, so the lock is the firing proxy too.
    CHECK(!policy.shouldRetime(180.0f, 150.0f, true, false, at(15)));
    CHECK(policy.degradedTicks() == 2);
    // The lull: the lock is gone, the counter is still armed, it fires now.
    CHECK(degradedTick(policy, 20));
}

TEST(gate_policy_severe_heat_suppresses_but_the_counter_survives) {
    GatePolicy policy;
    CHECK(!healthyTick(policy, 0));
    CHECK(!healthyTick(policy, 5));
    CHECK(!degradedTick(policy, 10));
    // Degraded again, but the thermal governor has thinned detections to 15/s:
    // a re-time's probe runs bypass the thinner, so it waits.
    CHECK(!policy.shouldRetime(180.0f, 150.0f, false, true, at(15)));
    CHECK(policy.degradedTicks() == 2);
    CHECK(degradedTick(policy, 20));
}

TEST(gate_policy_cooldown_fires_once_a_minute_even_without_degradation) {
    GatePolicy policy;
    CHECK(!healthyTick(policy, 0));
    for (int t = 5; t < 60; t += 5) {
        CHECK(!healthyTick(policy, t));
    }
    // 60 s in, still healthy -- but the other backend may have got faster, so
    // it is re-timed on a schedule.
    CHECK(healthyTick(policy, 60));
}

TEST(gate_policy_no_second_retime_inside_the_cooldown) {
    GatePolicy policy;
    CHECK(!healthyTick(policy, 0));
    CHECK(!healthyTick(policy, 5));
    CHECK(!degradedTick(policy, 10));
    CHECK(degradedTick(policy, 15));
    policy.noteRetime(at(15));
    // Degraded every tick from here, but the trigger may not fire again until
    // 60 s after the re-time at t=15 s, i.e. at t=75 s.
    for (int t = 20; t < 75; t += 5) {
        CHECK(!degradedTick(policy, t));
    }
    CHECK(degradedTick(policy, 75));
}

TEST(gate_policy_flip_needs_a_margined_win) {
    GatePolicy policy;
    // 0.79x the incumbent flips; 0.81x does not; exactly 0.80x does not.
    CHECK(policy.recordRetimeResult(79.0f, 100.0f, at(0)));
    GatePolicy close;
    CHECK(!close.recordRetimeResult(81.0f, 100.0f, at(0)));
    CHECK(close.confirmations() == 0);
    GatePolicy exact;
    CHECK(!exact.recordRetimeResult(80.0f, 100.0f, at(0)));
    // A failed timing never flips.
    GatePolicy failed;
    CHECK(!failed.recordRetimeResult(-1.0f, 100.0f, at(0)));
    CHECK(!failed.recordRetimeResult(79.0f, -1.0f, at(0)));
}

TEST(gate_policy_second_confirmation_required_after_a_switch) {
    GatePolicy policy;
    // First win flips: there has never been a switch, so the dwell has elapsed.
    CHECK(policy.recordRetimeResult(79.0f, 100.0f, at(0)));
    // One win 30 s later does not flip: the dwell (60 s) has not elapsed.
    CHECK(!policy.recordRetimeResult(79.0f, 100.0f, at(30)));
    CHECK(policy.confirmations() == 1);
    // The second consecutive win flips, even inside the dwell.
    CHECK(policy.recordRetimeResult(79.0f, 100.0f, at(30)));
    CHECK(policy.confirmations() == 0);
}

TEST(gate_policy_a_loss_resets_the_confirmation_count) {
    GatePolicy policy;
    CHECK(policy.recordRetimeResult(79.0f, 100.0f, at(0)));
    CHECK(!policy.recordRetimeResult(79.0f, 100.0f, at(30)));
    // The challenger loses this one: the single confirmation is gone.
    CHECK(!policy.recordRetimeResult(95.0f, 100.0f, at(30)));
    CHECK(policy.confirmations() == 0);
    // And a failed timing resets it too.
    CHECK(!policy.recordRetimeResult(79.0f, 100.0f, at(30)));
    CHECK(!policy.recordRetimeResult(-1.0f, 100.0f, at(30)));
    CHECK(policy.confirmations() == 0);
    CHECK(!policy.recordRetimeResult(79.0f, 100.0f, at(30)));
    CHECK(policy.recordRetimeResult(79.0f, 100.0f, at(30)));
}
