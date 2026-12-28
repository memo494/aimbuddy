#include <cstdio>
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

#include "core/look_watch.h"
#include "simulated_game.h"
#include "test_harness.h"

using namespace simulation;

namespace {

/// A target confirmed by the real tracker and far enough away to demand a large correction.
void prepareLargeTarget(AimController* controller, Tracker* tracker, const ModelProfile& profile) {
    controller->setCrosshair(1200.0f, 540.0f);
    for (int i = 0; i < 6; ++i) {
        Detection d;
        d.x = 1600.0f;
        d.y = 5000.0f;
        d.width = 60.0f;
        d.height = 10000.0f;
        d.score = 0.9f;
        tracker->update(&d, 1, i * 16 * kMs, nullptr);
    }
    CHECK(controller->step(100 * kMs, *tracker, profile, PlayerInput()).action == AimAction::kTouchDown);
}

}  // namespace

TEST(an_enormous_vertical_target_error_cannot_make_a_runaway_touch_delta) {
    AimSettings settings = baseSettings();
    settings.fovRadiusPx = 20000.0f;    // let the fixture acquire its deliberately enormous target
    settings.anchorRadiusPx = 100000.0f;  // isolate delta limiting from the normal touch-area re-centre
    CameraMotion motion;
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, false);
    AimController controller(settings, &motion);
    controller.setCrosshair(1200.0f, 540.0f);
    Tracker tracker;
    const ModelProfile profile = ModelProfile::defaultsFor(1);
    controller.setCrosshair(1200.0f, -200000.0f);
    prepareLargeTarget(&controller, &tracker, profile);
    controller.setCrosshair(1200.0f, 540.0f);

    float fingerX = settings.anchorX;
    float fingerY = settings.anchorY;
    float firstVerticalMove = -1.0f;
    for (int i = 0; i < 50; ++i) {
        const AimOutput out = controller.step((108 + i * 8) * kMs, tracker, profile, PlayerInput());
        CHECK(std::isfinite(out.x) && std::isfinite(out.y));
        if (out.action == AimAction::kTouchMove) {
            const float dx = out.x - fingerX;
            const float dy = out.y - fingerY;
            CHECK(std::fabs(dx) <= settings.maxFingerStepXPx);
            CHECK(std::fabs(dy) <= settings.maxFingerStepYPx);
            if (firstVerticalMove < 0.0f) firstVerticalMove = std::fabs(dy);
            fingerX = out.x;
            fingerY = out.y;
        }
    }
    CHECK(firstVerticalMove > 0.0f);
    // Existing speed limiting can saturate the vertical cap before the low-pass filter.
    CHECK(firstVerticalMove <= settings.maxFingerStepYPx);
}

TEST(a_finite_camera_response_and_corrupt_y_gain_cannot_move_the_finger) {
    constexpr float invalid[] = {
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
    };
    for (const float gainY : invalid) {
        AimSettings settings = baseSettings();
        settings.fovRadiusPx = 20000.0f;  // fixture-only acquisition range
        CameraMotion motion;
        motion.setPrior({1.5f, gainY, 0.05f, false}, false);
        AimController controller(settings, &motion);
        controller.setCrosshair(1200.0f, 540.0f);
        Tracker tracker;
        const ModelProfile profile = ModelProfile::defaultsFor(1);
        controller.setCrosshair(1200.0f, -200000.0f);
        prepareLargeTarget(&controller, &tracker, profile);
        controller.setCrosshair(1200.0f, 540.0f);
        const AimOutput out = controller.step(108 * kMs, tracker, profile, PlayerInput());
        CHECK(out.action != AimAction::kTouchMove);
        CHECK_NEAR(controller.telemetry().fingerY, settings.anchorY, 0.0f);
    }
}

TEST(vertical_damping_releases_as_soon_as_the_correction_decelerates) {
    AimSettings settings = baseSettings();
    settings.zone = AimZone::kCenter;
    settings.anchorRadiusPx = 100000.0f;
    CameraMotion motion;
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, false);
    AimController controller(settings, &motion);
    controller.setCrosshair(1200.0f, 540.0f);
    Tracker tracker;
    const ModelProfile profile = ModelProfile::defaultsFor(1);
    for (int i = 0; i < 6; ++i) {
        Detection d;
        d.x = 1170.0f;
        d.y = 240.0f;
        d.width = 60.0f;
        d.height = 180.0f;
        d.score = 0.9f;
        tracker.update(&d, 1, i * 16 * kMs, nullptr);
    }
    CHECK(controller.step(100 * kMs, tracker, profile, PlayerInput()).action == AimAction::kTouchDown);
    controller.step(108 * kMs, tracker, profile, PlayerInput());

    // Once on target, the existing dynamic dead zone must stop all movement immediately. In
    // particular, no previous vertical filter sample may keep pulling the pointer upwards.
    controller.setCrosshair(1200.0f, 330.0f);
    const float yBeforeStop = controller.telemetry().fingerY;
    const AimOutput stopped = controller.step(116 * kMs, tracker, profile, PlayerInput());
    CHECK(stopped.action != AimAction::kTouchMove);
    CHECK_NEAR(controller.telemetry().fingerY, yBeforeStop, 0.001f);
}

namespace {

/// One engagement on a target 15 px below the crosshair; returns where the finger ended up (y).
/// The target sits just below the crosshair, so without a drag the finger settles a little below its anchor.
float recoilEngagement(float recoilPxS, float scopedRecoilPxS, bool firing, bool scoped) {
    AimSettings settings = baseSettings();
    settings.zone = AimZone::kCenter;
    settings.anchorRadiusPx = 100000.0f;
    settings.recoilControlPxS = recoilPxS;
    settings.recoilControlScopedPxS = scopedRecoilPxS;
    CameraMotion motion;
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, false);
    motion.setScoped(scoped);
    AimController controller(settings, &motion);
    controller.setCrosshair(1200.0f, 525.0f);   // target centre (540) sits 15 px below
    Tracker tracker;
    const ModelProfile profile = ModelProfile::defaultsFor(1);
    for (int i = 0; i < 6; ++i) {
        Detection d;
        d.x = 1170.0f;
        d.y = 450.0f;
        d.width = 60.0f;
        d.height = 180.0f;
        d.score = 0.9f;
        tracker.update(&d, 1, i * 16 * kMs, nullptr);
    }
    PlayerInput player;
    player.firing = firing;
    for (int i = 0; i < 12; ++i) {
        controller.step((100 + i * 16) * kMs, tracker, profile, player);
    }
    return controller.telemetry().fingerY;
}

}  // namespace

TEST(recoil_control_adds_a_downward_drag_while_the_player_fires) {
    const float plain = recoilEngagement(0.0f, 0.0f, true, false);
    const float withRecoil = recoilEngagement(400.0f, 0.0f, true, false);
    CHECK(withRecoil > plain + 15.0f);   // the steady drag pulls the finger clearly further down
}

TEST(recoil_control_does_not_pull_while_the_player_only_watches_a_target) {
    // Not firing: no climb to counter, so the drag must not pull the aim below the target.
    const float plain = recoilEngagement(0.0f, 0.0f, false, false);
    const float withRecoil = recoilEngagement(400.0f, 400.0f, false, false);
    CHECK_NEAR(withRecoil, plain, 0.5f);
}

TEST(recoil_control_through_a_scope_uses_its_own_rate) {
    const float plain = recoilEngagement(0.0f, 0.0f, true, true);
    // Scoped: only the scoped rate counts, the hipfire one does not.
    CHECK_NEAR(recoilEngagement(400.0f, 0.0f, true, true), plain, 0.5f);
    CHECK(recoilEngagement(0.0f, 400.0f, true, true) > plain + 15.0f);
}

TEST(a_still_target_within_the_dynamic_deadzone_does_not_start_a_touch) {
    AimSettings settings = baseSettings();
    settings.zone = AimZone::kCenter;
    CameraMotion motion;
    AimController controller(settings, &motion);
    controller.setCrosshair(1200.0f, 540.0f);
    Tracker tracker;
    const ModelProfile profile = ModelProfile::defaultsFor(1);
    for (int i = 0; i < 6; ++i) {
        Detection d;
        d.x = 1170.0f;
        d.y = 450.0f;  // head at 450: exactly at the crosshair
        d.width = 60.0f;
        d.height = 180.0f;
        d.score = 0.9f;
        tracker.update(&d, 1, i * 16 * kMs, nullptr);
    }
    CHECK(controller.step(100 * kMs, tracker, profile, PlayerInput()).action == AimAction::kNone);
    CHECK(!controller.isTouching());
}

TEST(aim_settles_on_a_still_target_without_wobble) {
    SimulatedGame game({1.5f, 0.05f}, baseSettings(), stationary(300.0f, -150.0f));
    const Outcome result = measure(game, 3.0f, 300.0f);
    CHECK(result.settleSeconds >= 0.0f);
    CHECK(result.settleSeconds < 1.0f);        // on target within a second
    CHECK(result.finalRms < 6.0f);             // and then it stays there
    CHECK(result.zeroCrossings <= 1);          // at most one pass through zero
    CHECK(result.maxOvershoot < 25.0f);
}

TEST(aim_stays_stable_when_the_gain_estimate_is_wrong) {
    // The controller believes the scene slides 1.5 px per finger px; in reality it slides from
    // 0.6 to 2.5 px. The loop stays stable while the real gain is under twice the believed one.
    // Being wrong costs time and some overshoot, never a lost target or a growing swing.
    const float truths[] = {0.6f, 1.0f, 1.5f, 2.5f};
    for (const float truth : truths) {
        SimulatedGame game({truth, 0.05f}, baseSettings(), stationary(280.0f, 120.0f));
        const Outcome result = measure(game, 4.0f, 280.0f);
        CHECK(result.settleSeconds >= 0.0f);
        CHECK(result.settleSeconds < 2.5f);
        CHECK(result.finalRms < 8.0f);
        CHECK(result.maxOvershoot < 0.3f * 280.0f);
    }
}

TEST(aim_stays_stable_when_the_delay_estimate_is_wrong) {
    // The controller assumes 50 ms; the game really takes between 15 and 110 ms. A target standing
    // still is settled on in every case; moving targets are covered by the next test.
    const float truths[] = {0.015f, 0.03f, 0.08f, 0.11f};
    for (const float truth : truths) {
        SimulatedGame game({1.5f, truth}, baseSettings(), stationary(-260.0f, 90.0f));
        const Outcome result = measure(game, 4.0f, -260.0f);
        CHECK(result.finalRms < 10.0f);
        CHECK(result.zeroCrossings <= 3);
    }
}

TEST(aim_follows_a_target_running_sideways) {
    // The target runs at 300 px/s. The camera follows it, so on screen it barely moves; its real
    // speed can only be known by removing the camera's own movement.
    SimulatedGame::Path running = [](float t, float* x, float* y) {
        *x = 1100.0f + 300.0f * t;
        *y = 540.0f;
    };
    SimulatedGame game({1.5f, 0.05f}, baseSettings(), running);
    double sumSquares = 0.0;
    int samples = 0;
    game.run(4.0f, [&](float t, float ex, float ey) {
        if (t > 1.2f) {
            sumSquares += static_cast<double>(ex) * ex + static_cast<double>(ey) * ey;
            ++samples;
        }
    });
    CHECK(std::sqrt(sumSquares / samples) < 18.0);   // within about 18 px while it keeps running
}

TEST(aim_tracks_a_target_that_strafes_back_and_forth) {
    // 0.5 Hz with a 140 px swing: the target reverses every second and reaches 440 px/s.
    SimulatedGame game({1.5f, 0.05f}, baseSettings(), strafingPath(0.5f, 140.0f));
    CHECK(rmsError(game, 5.0f, 1.5f) < 40.0);
}

TEST(aim_keeps_following_a_moving_target_when_the_delay_estimate_is_off) {
    // The same strafe, with the game taking 20 ms and 80 ms where 50 ms is assumed. The aim is
    // somewhat worse, never lost.
    const float truths[] = {0.02f, 0.08f};
    for (const float truth : truths) {
        SimulatedGame game({1.5f, truth}, baseSettings(), strafingPath(0.5f, 140.0f));
        CHECK(rmsError(game, 5.0f, 1.5f) < 45.0);
    }
}

TEST(aim_helps_even_against_a_violent_strafe) {
    // 0.9 Hz with the same swing reaches 790 px/s and reverses in a quarter of a second. A detector
    // that sees the target 30 times a second cannot follow it all the way, but the assist must
    // still bring the crosshair clearly closer than leaving the camera alone.
    AimSettings off = baseSettings();
    off.fovRadiusPx = 0.0f;   // nothing is ever in range, so the assist never moves the finger
    SimulatedGame unassisted({1.5f, 0.05f}, off, strafingPath(0.9f, 140.0f));
    SimulatedGame assisted({1.5f, 0.05f}, baseSettings(), strafingPath(0.9f, 140.0f));
    const double without = rmsError(unassisted, 5.0f, 1.5f);
    const double with = rmsError(assisted, 5.0f, 1.5f);
    CHECK(with < 0.85 * without);
}

TEST(aim_lets_go_when_no_target_is_left) {
    CameraMotion motion;
    AimController controller(baseSettings(), &motion);
    controller.setCrosshair(1200.0f, 540.0f);
    Tracker tracker;
    const ModelProfile profile = ModelProfile::defaultsFor(1);
    for (int i = 0; i < 6; ++i) {
        Detection d;
        d.x = 1400.0f;
        d.y = 400.0f;
        d.width = 60.0f;
        d.height = 180.0f;
        d.score = 0.9f;
        tracker.update(&d, 1, i * 16 * kMs, nullptr);
    }
    AimOutput out = controller.step(100 * kMs, tracker, profile, PlayerInput());
    CHECK(out.action == AimAction::kTouchDown);
    CHECK(controller.isTouching());
    CHECK(controller.lockedTrackId() >= 0);

    // The target disappears for good; once the grace period is over the finger must be up and the lock gone.
    for (int i = 0; i < 200; ++i) {
        tracker.update(nullptr, 0, (7 + i) * 16 * kMs, nullptr);
        controller.step((101 + i * 8) * kMs, tracker, profile, PlayerInput());
    }
    CHECK(!controller.isTouching());
    CHECK(controller.lockedTrackId() == -1);
}

TEST(aim_release_lifts_the_finger_at_once) {
    CameraMotion motion;
    AimController controller(baseSettings(), &motion);
    controller.setCrosshair(1200.0f, 540.0f);
    Tracker tracker;
    const ModelProfile profile = ModelProfile::defaultsFor(1);
    for (int i = 0; i < 6; ++i) {
        Detection d;
        d.x = 1400.0f;
        d.y = 400.0f;
        d.width = 60.0f;
        d.height = 180.0f;
        d.score = 0.9f;
        tracker.update(&d, 1, i * 16 * kMs, nullptr);
    }
    CHECK(controller.step(100 * kMs, tracker, profile, PlayerInput()).action == AimAction::kTouchDown);
    controller.release();
    CHECK(controller.step(108 * kMs, tracker, profile, PlayerInput()).action == AimAction::kTouchUp);
    CHECK(!controller.isTouching());
    controller.release();   // releasing when nothing is held does nothing
    CHECK(controller.step(116 * kMs, tracker, profile, PlayerInput()).action == AimAction::kNone);
}

TEST(aim_closes_more_gently_while_the_player_steers) {
    // The same target 40 px from the crosshair, and the first move the finger makes. The more the player's
    // own finger is steering the camera, the less of the gap the assist closes in that step.
    const auto firstMove = [](float steering) {
        AimSettings settings = baseSettings();
        settings.touchPriority = false;   // legacy mode still helps during a swipe
        settings.zone = AimZone::kCenter;
        CameraMotion motion;
        AimController controller(settings, &motion);
        controller.setCrosshair(1200.0f, 540.0f);
        Tracker tracker;
        const ModelProfile profile = ModelProfile::defaultsFor(1);
        for (int i = 0; i < 6; ++i) {
            Detection d;
            d.x = 1240.0f;
            d.y = 540.0f;
            d.width = 60.0f;
            d.height = 180.0f;
            d.score = 0.9f;
            tracker.update(&d, 1, i * 16 * kMs, nullptr);
        }
        PlayerInput player;
        player.steering = steering;
        controller.step(100 * kMs, tracker, profile, player);   // the finger goes down at the anchor
        const AimOutput move = controller.step(108 * kMs, tracker, profile, player);
        return move.action == AimAction::kTouchMove ? std::fabs(move.x - settings.anchorX) : -1.0f;
    };
    const float alone = firstMove(0.0f);
    const float halfway = firstMove(0.5f);
    const float steering = firstMove(1.0f);
    CHECK(steering > 0.0f);   // it still helps a little
    CHECK(halfway > steering);
    CHECK(alone > halfway);
}

namespace {

/// What happened to the lock when a second enemy came to stand `ratio` times as far from the crosshair as the first.
struct SwitchResult {
    bool switched = false;
    float secondsAfterItArrived = 0.0f;
};

/// Two enemies stand still, 200 px apart. The crosshair starts near the right one, which is taken as the target, and
/// then slides left (over 0.3 s) to the place where the left one is `ratio` times as far from it as the right one.
SwitchResult switchAfterRivalIsCloser(Switching switching, float ratio) {
    AimSettings settings = baseSettings();
    settings.zone = AimZone::kCenter;
    settings.deadzoneMinPx = 2000.0f;   // the crosshair always counts as on target, so the finger never moves: only the lock is looked at
    settings.setSwitching(switching);
    CameraMotion motion;
    AimController controller(settings, &motion);
    Tracker tracker;
    const ModelProfile profile = ModelProfile::defaultsFor(1);
    const float rightX = 1300.0f;
    const float leftX = 1100.0f;
    const float startX = 1250.0f;
    const float endX = (leftX + rightX * ratio) / (1.0f + ratio);   // where the left one is `ratio` times as far as the right one
    const auto feed = [&](int64_t atMs) {
        Detection d[2];
        d[0].x = rightX - 30.0f; d[0].y = 450; d[0].width = 60; d[0].height = 180; d[0].score = 0.9f;
        d[1].x = leftX - 30.0f; d[1].y = 450; d[1].width = 60; d[1].height = 180; d[1].score = 0.9f;
        tracker.update(d, 2, atMs * kMs, nullptr);
    };
    controller.setCrosshair(startX, 540.0f);
    for (int64_t atMs = 0; atMs < 100; atMs += 16) {
        feed(atMs);
    }
    controller.step(100 * kMs, tracker, profile, PlayerInput());
    const int firstTarget = controller.lockedTrackId();
    SwitchResult result;
    const int64_t arrivedMs = 400;
    for (int64_t atMs = 104; atMs < 2400; atMs += 8) {
        if (atMs % 16 == 0) {
            feed(atMs);
        }
        const float slid = std::clamp(static_cast<float>(atMs - 100) / 300.0f, 0.0f, 1.0f);
        controller.setCrosshair(startX + (endX - startX) * slid, 540.0f);
        controller.step(atMs * kMs, tracker, profile, PlayerInput());
        if (!result.switched && controller.lockedTrackId() != firstTarget) {
            result.switched = true;
            result.secondsAfterItArrived = static_cast<float>(atMs - arrivedMs) * 0.001f;
        }
    }
    return result;
}

}  // namespace

TEST(aim_switching_presets_say_how_much_closer_a_rival_must_be) {
    // A rival 5% closer is never worth leaving the target for.
    CHECK(!switchAfterRivalIsCloser(Switching::kSticky, 0.95f).switched);
    CHECK(!switchAfterRivalIsCloser(Switching::kBalanced, 0.95f).switched);
    CHECK(!switchAfterRivalIsCloser(Switching::kQuick, 0.95f).switched);
    // One 20% closer is enough for the quick preset only; 40% closer for the balanced one too; half as far for all.
    CHECK(!switchAfterRivalIsCloser(Switching::kSticky, 0.8f).switched);
    CHECK(!switchAfterRivalIsCloser(Switching::kBalanced, 0.8f).switched);
    CHECK(switchAfterRivalIsCloser(Switching::kQuick, 0.8f).switched);
    CHECK(!switchAfterRivalIsCloser(Switching::kSticky, 0.6f).switched);
    CHECK(switchAfterRivalIsCloser(Switching::kBalanced, 0.6f).switched);
    CHECK(switchAfterRivalIsCloser(Switching::kSticky, 0.4f).switched);
}

TEST(aim_switching_presets_say_how_long_the_rival_must_stay_closer) {
    const SwitchResult sticky = switchAfterRivalIsCloser(Switching::kSticky, 0.4f);
    const SwitchResult balanced = switchAfterRivalIsCloser(Switching::kBalanced, 0.4f);
    const SwitchResult quick = switchAfterRivalIsCloser(Switching::kQuick, 0.4f);
    CHECK(quick.switched && balanced.switched && sticky.switched);
    CHECK(quick.secondsAfterItArrived < balanced.secondsAfterItArrived - 0.05f);
    CHECK(balanced.secondsAfterItArrived < sticky.secondsAfterItArrived - 0.05f);
    CHECK(quick.secondsAfterItArrived < 0.25f);   // "snap between players": a quarter of a second at the most
}

TEST(aim_ignores_targets_outside_the_field_of_view) {
    AimSettings settings = baseSettings();
    settings.fovRadiusPx = 150.0f;
    CameraMotion motion;
    AimController controller(settings, &motion);
    controller.setCrosshair(1200.0f, 540.0f);
    Tracker tracker;
    const ModelProfile profile = ModelProfile::defaultsFor(1);
    for (int i = 0; i < 6; ++i) {
        Detection d;
        d.x = 1700.0f;   // 500 px from the crosshair
        d.y = 400.0f;
        d.width = 60.0f;
        d.height = 180.0f;
        d.score = 0.9f;
        tracker.update(&d, 1, i * 16 * kMs, nullptr);
    }
    CHECK(controller.step(100 * kMs, tracker, profile, PlayerInput()).action == AimAction::kNone);
    CHECK(!controller.isTouching());
}

TEST(aim_reaches_further_while_scoped) {
    AimSettings settings = baseSettings();
    settings.fovRadiusPx = 150.0f;
    CameraMotion motion;
    AimController controller(settings, &motion);
    controller.setCrosshair(1200.0f, 540.0f);
    Tracker tracker;
    const ModelProfile profile = ModelProfile::defaultsFor(1);
    for (int i = 0; i < 6; ++i) {
        Detection d;
        d.x = 1400.0f;   // aim point ~260 px from the crosshair: past the 150 px hipfire reach...
        d.y = 400.0f;
        d.width = 60.0f;
        d.height = 180.0f;
        d.score = 0.9f;
        tracker.update(&d, 1, i * 16 * kMs, nullptr);
    }
    CHECK(controller.step(100 * kMs, tracker, profile, PlayerInput()).action == AimAction::kNone);
    CHECK(!controller.isTouching());
    // ...but inside the doubled scoped reach, so scoping in picks the same target up.
    motion.setScoped(true);
    CHECK(controller.step(120 * kMs, tracker, profile, PlayerInput()).action != AimAction::kNone);
    CHECK(controller.isTouching());
    // Scoping back out drops it again: the reach is the hipfire one once more. The step after
    // the release only lifts the finger; the one after that finds nothing in reach.
    motion.setScoped(false);
    controller.release();
    CHECK(controller.step(140 * kMs, tracker, profile, PlayerInput()).action == AimAction::kTouchUp);
    CHECK(!controller.isTouching());
    CHECK(controller.step(160 * kMs, tracker, profile, PlayerInput()).action == AimAction::kNone);
    CHECK(!controller.isTouching());
}

TEST(aim_keeps_its_target_when_a_rival_is_only_slightly_closer) {
    CameraMotion motion;
    AimController controller(baseSettings(), &motion);
    controller.setCrosshair(1200.0f, 540.0f);
    Tracker tracker;
    const ModelProfile profile = ModelProfile::defaultsFor(1);
    auto feed = [&](int64_t t, float leftX, float rightX) {
        Detection d[2];
        d[0].x = leftX; d[0].y = 400; d[0].width = 60; d[0].height = 180; d[0].score = 0.9f;
        d[1].x = rightX; d[1].y = 400; d[1].width = 60; d[1].height = 180; d[1].score = 0.9f;
        tracker.update(d, 2, t, nullptr);
    };
    for (int i = 0; i < 6; ++i) {
        feed(i * 16 * kMs, 1230.0f, 1380.0f);   // the left one is nearer (centre 30 px right of the crosshair)
    }
    controller.step(100 * kMs, tracker, profile, PlayerInput());
    const int firstTarget = controller.lockedTrackId();
    CHECK(firstTarget >= 0);
    // The other enemy now stands only slightly closer; the lock must stay for a long while.
    for (int i = 6; i < 40; ++i) {
        feed(i * 16 * kMs, 1235.0f, 1225.0f);
        controller.step((101 + i * 8) * kMs, tracker, profile, PlayerInput());
    }
    CHECK(controller.lockedTrackId() == firstTarget);
}

TEST(a_controller_without_delay_compensation_circles_the_target) {
    // Negative control. The same simulated game, steered by the obvious approach: take the newest
    // measured error and move a fraction of the way each step, ignoring that earlier moves have not
    // shown up on screen yet. It must overshoot and ring, which shows the tests above are sharp
    // enough to notice that failure mode. The game takes 80 ms; the real controller assumes 50.
    SimulatedGame::Truth truth{1.5f, 0.08f};
    AimSettings settings = baseSettings();
    settings.strength = 1.0f;
    SimulatedGame::Belief believesMovesLandAtOnce{1.5f, 0.0f, false};
    SimulatedGame naive(truth, settings, stationary(300.0f, 0.0f), 1, believesMovesLandAtOnce);
    const Outcome ringing = measure(naive, 4.0f, 300.0f);

    SimulatedGame::Belief compensates{1.5f, 0.05f, false};
    SimulatedGame compensated(truth, baseSettings(), stationary(300.0f, 0.0f), 1, compensates);
    const Outcome good = measure(compensated, 4.0f, 300.0f);

    CHECK(good.finalRms < 6.0f);
    CHECK(good.maxOvershoot < 0.25f * ringing.maxOvershoot);
    CHECK(ringing.zeroCrossings >= good.zeroCrossings + 4);
    // The stability factor eventually calms even the naive loop, but it takes far longer to settle.
    CHECK(ringing.settleSeconds < 0.0f || ringing.settleSeconds > 2.0f * good.settleSeconds);
}

TEST(aim_settles_whatever_the_real_camera_gain_is) {
    // The controller starts out believing the scene slides 1.5 px per finger px. Real games differ
    // by a factor of ten either way. It measures the camera's answer from its own first moves, so
    // none of these may swing, and none may take long.
    const float truths[] = {0.4f, 0.6f, 1.5f, 2.5f, 4.0f, 6.0f, 8.0f, 12.0f};
    for (const float truth : truths) {
        SimulatedGame game({truth, 0.05f}, baseSettings(), stationary(280.0f, 120.0f));
        const Outcome result = measure(game, 4.0f, 280.0f);
        CHECK(result.settleSeconds >= 0.0f);
        CHECK(result.settleSeconds < 2.0f);
        CHECK(result.finalRms < 6.0f);
        CHECK(result.maxOvershoot < 0.5f * 280.0f);
        CHECK(result.zeroCrossings <= 3);
        CHECK_NEAR(game.camera().response().gainX, truth, 0.12 * truth + 0.05);
    }
}

TEST(aim_settles_whatever_the_real_delay_is) {
    const float delays[] = {0.015f, 0.03f, 0.08f, 0.11f, 0.15f};
    for (const float delay : delays) {
        SimulatedGame game({4.0f, delay}, baseSettings(), stationary(-260.0f, 90.0f));
        const Outcome result = measure(game, 4.0f, -260.0f);
        CHECK(result.finalRms < 6.0f);
        CHECK(result.zeroCrossings <= 3);
        CHECK(result.maxOvershoot < 40.0f);
    }
}

TEST(aim_follows_a_moving_target_whatever_the_camera_gain_is) {
    const float truths[] = {0.6f, 4.0f, 8.0f};
    for (const float truth : truths) {
        SimulatedGame game({truth, 0.05f}, baseSettings(), strafingPath(0.5f, 140.0f));
        CHECK(rmsError(game, 6.0f, 2.0f) < 40.0);
    }
}

TEST(aim_makes_only_a_small_first_move_while_the_camera_is_unknown) {
    // Nothing has been measured, so the first move may not be one a wrong guess could turn into a
    // swing: the finger travels little while its effect is still unseen.
    CameraMotion motion;
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, true);
    AimController controller(baseSettings(), &motion);
    controller.setCrosshair(1200.0f, 540.0f);
    Tracker tracker;
    tracker.setEgoMotion(&motion);
    const ModelProfile profile = ModelProfile::defaultsFor(1);
    for (int i = 0; i < 6; ++i) {
        Detection d;
        d.x = 1600.0f;   // 400 px to the right of the crosshair
        d.y = 400.0f;
        d.width = 60.0f;
        d.height = 180.0f;
        d.score = 0.9f;
        tracker.update(&d, 1, (1000 + i * 16) * kMs, nullptr);
    }
    float fingerX = 0.0f;
    float travelled = 0.0f;
    for (int i = 0; i < 12; ++i) {
        const AimOutput out = controller.step((1100 + i * 8) * kMs, tracker, profile, PlayerInput());
        if (out.action == AimAction::kTouchDown) {
            fingerX = out.x;
        } else if (out.action == AimAction::kTouchMove) {
            travelled += std::fabs(out.x - fingerX);
            fingerX = out.x;
        }
    }
    CHECK(travelled > 5.0f);     // it does start moving
    CHECK(travelled < 30.0f);    // but only a little, while nothing has shown its effect
}

TEST(the_stability_factor_calms_a_loop_that_swings) {
    // The camera is measured as 1.5 and is really 4: a loop that trusted that would swing. With
    // learning off nothing corrects the figure, so the only protection is the stability factor,
    // which must take the strength down once the aim has crossed the target a few times.
    SimulatedGame::Truth truth{4.0f, 0.05f};
    SimulatedGame::Belief manual{1.5f, 0.05f, false};
    SimulatedGame game(truth, baseSettings(), stationary(280.0f, 120.0f), 1, manual);
    float lowestStability = 1.0f;
    double lateSquares = 0.0;
    int lateSamples = 0;
    float peak = 0.0f;
    game.run(6.0f, [&](float t, float ex, float ey) {
        lowestStability = std::min(lowestStability, game.controller().stability());
        peak = std::max(peak, std::hypot(ex, ey));
        if (t > 5.0f) {
            lateSquares += static_cast<double>(ex) * ex + static_cast<double>(ey) * ey;
            ++lateSamples;
        }
    });
    CHECK(lowestStability < 0.9f);   // it noticed the swinging
    CHECK(peak < 600.0f);            // and the aim was never flung far from the target
    CHECK(std::sqrt(lateSquares / lateSamples) < 12.0);   // it is calm by the end
}

TEST(aim_puts_the_finger_down_again_when_the_game_ignores_it) {
    // The game takes no notice of the first touch (it began while the screen was turning, say).
    // Moving that finger for ever would do nothing; the controller sees the scene is not sliding,
    // lifts it, and the second touch is answered. The target is then reached.
    SimulatedGame::Truth truth;
    truth.gain = 3.0f;
    truth.ignoredTouches = 1;
    AimSettings settings = baseSettings();
    settings.anchorRadiusPx = 900.0f;   // far enough that reaching the edge does not lift the finger first
    SimulatedGame game(truth, settings, stationary(260.0f, 80.0f));
    const Outcome result = measure(game, 8.0f, 260.0f);
    CHECK(result.settleSeconds >= 0.0f);
    CHECK(result.settleSeconds < 5.0f);
    CHECK(result.finalRms < 8.0f);
    CHECK(game.controller().telemetry().deadFingers >= 1);
}

TEST(aim_does_not_lift_a_finger_the_game_answers) {
    // A working finger is never mistaken for a dead one, however slowly it moves.
    SimulatedGame::Truth truth;
    truth.gain = 0.6f;
    SimulatedGame game(truth, baseSettings(), stationary(220.0f, 0.0f));
    const Outcome result = measure(game, 6.0f, 220.0f);
    CHECK(result.settleSeconds >= 0.0f);
    CHECK(game.controller().telemetry().deadFingers == 0);
}

TEST(aim_waits_longer_each_time_the_game_keeps_ignoring_the_finger) {
    // A game that never answers (the touch area is not where it looks around) is not poked every
    // moment: each failed touch is followed by a longer wait.
    SimulatedGame::Truth truth;
    truth.gain = 3.0f;
    truth.ignoredTouches = 1000;
    AimSettings settings = baseSettings();
    settings.anchorRadiusPx = 900.0f;
    SimulatedGame game(truth, settings, stationary(260.0f, 80.0f));
    game.run(20.0f, [](float, float, float) {});
    const int lifts = game.controller().telemetry().deadFingers;
    CHECK(lifts >= 5);
    CHECK(lifts <= 7);   // with a wait that did not grow it would be one every 2 s: about 10
}

TEST(aim_does_not_touch_again_and_again_when_an_ignored_finger_keeps_reaching_the_edge) {
    // The same game that never answers, with a small touch area: the finger reaches its edge in a
    // moment, is lifted to be put down at the anchor, and every new touch used to start the wait for
    // an answer over, so it was never judged dead and was put down hundreds of times.
    SimulatedGame::Truth truth;
    truth.gain = 3.0f;
    truth.ignoredTouches = 100000;
    AimSettings settings = baseSettings();
    settings.anchorRadiusPx = 60.0f;
    SimulatedGame::Belief trusted{3.0f, 0.05f, false};   // figures set by hand are trusted, so the finger moves freely
    SimulatedGame game(truth, settings, stationary(260.0f, 80.0f), 1, trusted);
    int touchesInFirstHalf = -1;
    game.run(20.0f, [&](float seconds, float, float) {
        if (seconds >= 10.0f && touchesInFirstHalf < 0) {
            touchesInFirstHalf = game.touchCount();
        }
    });
    const int touchesInSecondHalf = game.touchCount() - touchesInFirstHalf;
    CHECK(game.controller().telemetry().deadFingers >= 3);
    CHECK(touchesInSecondHalf * 3 <= touchesInFirstHalf * 2);   // the waits grow, so the touches thin out
}

TEST(aim_starts_over_without_a_wait_when_it_is_released) {
    // After a few ignored fingers the wait before the next touch is seconds long. Switching the assist off
    // and on again, or the screen turning, is a new start, and a new start does not wait for what a game
    // did before it.
    SimulatedGame::Truth truth;
    truth.gain = 3.0f;
    truth.ignoredTouches = 100000;
    AimSettings settings = baseSettings();
    settings.anchorRadiusPx = 900.0f;
    SimulatedGame game(truth, settings, stationary(260.0f, 80.0f));
    float fourthLiftAtS = -1.0f;
    float releasedAtS = -1.0f;
    int touchesAtRelease = 0;
    int touchesSoonAfter = -1;
    game.run(12.0f, [&](float seconds, float, float) {
        if (fourthLiftAtS < 0.0f && game.controller().telemetry().deadFingers == 4) {
            fourthLiftAtS = seconds;   // the wait that follows is two seconds
        }
        if (fourthLiftAtS >= 0.0f && releasedAtS < 0.0f && seconds >= fourthLiftAtS + 0.3f) {
            releasedAtS = seconds;
            touchesAtRelease = game.touchCount();
            game.controller().release();
        }
        if (releasedAtS >= 0.0f && touchesSoonAfter < 0 && seconds >= releasedAtS + 0.2f) {
            touchesSoonAfter = game.touchCount();
        }
    });
    CHECK(fourthLiftAtS >= 0.0f);
    CHECK(touchesSoonAfter > touchesAtRelease);
}

TEST(aim_hands_off_lifts_the_finger_once_it_is_on_a_still_target) {
    AimSettings handsOff = baseSettings();
    handsOff.afterLanding = AfterLanding::kHandsOff;
    SimulatedGame lifting({1.5f, 0.05f}, handsOff, stationary(300.0f, -150.0f));
    const Outcome result = measure(lifting, 3.0f, 300.0f);
    CHECK(result.settleSeconds >= 0.0f);
    CHECK(result.settleSeconds < 1.0f);
    CHECK(result.finalRms < 8.0f);               // the one correction landed on it
    CHECK(!lifting.controller().isTouching());   // and the finger is up for good

    // The default stays with the target: its finger is still down.
    SimulatedGame staying({1.5f, 0.05f}, baseSettings(), stationary(300.0f, -150.0f));
    measure(staying, 3.0f, 300.0f);
    CHECK(staying.controller().isTouching());
}

TEST(aim_hands_off_does_not_follow_a_target_that_moves_on) {
    // The target swings 140 px either way, 0.5 times a second. Following it keeps the crosshair within
    // 40 px of it (a test above); with hands off the crosshair stays where the one correction left it, and
    // the target swings round it by about 140 px over the square root of two.
    AimSettings handsOff = baseSettings();
    handsOff.afterLanding = AfterLanding::kHandsOff;
    SimulatedGame lifting({1.5f, 0.05f}, handsOff, strafingPath(0.5f, 140.0f));
    CHECK(rmsError(lifting, 5.0f, 1.5f) > 80.0);
}

TEST(aim_hands_off_lets_go_soon_after_reaching_a_strafing_target) {
    // Round a target that moves the dead zone shrinks to a couple of pixels, so waiting for the crosshair to stay
    // inside it kept the finger on a strafing target for 3.5 s, following it as if hands off were not set. Within a
    // head's size of the aim point it lets go after 1.2 s.
    AimSettings handsOff = baseSettings();
    handsOff.afterLanding = AfterLanding::kHandsOff;
    SimulatedGame game({1.5f, 0.05f}, handsOff, strafingPath(0.5f, 140.0f));
    float liftedAt = -1.0f;
    bool touched = false;
    game.run(5.0f, [&](float t, float, float) {
        const bool touching = game.controller().isTouching();
        touched = touched || touching;
        if (touched && !touching && liftedAt < 0.0f) {
            liftedAt = t;
        }
    });
    CHECK(liftedAt > 0.0f);
    CHECK(liftedAt < 1.5f);
}

TEST(aim_does_not_give_up_on_a_still_target_while_the_camera_stands_still) {
    // The game takes no notice of the assist's finger, so the camera stands still and the frames' slides are only
    // measurement noise. Added up over a detector running 60 times a second, that noise passed for the camera
    // sweeping past a box that never moved, and the real target was given up on as the player's own weapon.
    SimulatedGame::Truth truth;
    truth.ignoredTouches = 100000;
    truth.detectionPeriodMs = 16;
    truth.measureNoisePx = 1.5f;
    SimulatedGame game(truth, baseSettings(), stationary(260.0f, 80.0f));
    game.run(20.0f, [](float, float, float) {});
    CHECK(game.controller().telemetry().giveUps == 0);
}

TEST(aim_hands_off_corrects_again_for_a_target_the_lock_comes_back_to) {
    // Hands off: the assist lands on A and lifts its finger. The crosshair moves near B, the lock goes to B, and before
    // the crosshair is on B it moves back near A, out of A's dead zone. A gets a new correction: the finger goes down.
    AimSettings settings = baseSettings();
    settings.zone = AimZone::kCenter;
    settings.afterLanding = AfterLanding::kHandsOff;
    settings.setSwitching(Switching::kQuick);
    CameraMotion motion;
    AimController controller(settings, &motion);
    Tracker tracker;
    const ModelProfile profile = ModelProfile::defaultsFor(1);
    const float aX = 1300.0f;
    const float bX = 1000.0f;
    const auto feed = [&](int64_t atMs) {
        Detection d[2];
        d[0].x = aX - 30.0f; d[0].y = 450; d[0].width = 60; d[0].height = 180; d[0].score = 0.9f;
        d[1].x = bX - 30.0f; d[1].y = 450; d[1].width = 60; d[1].height = 180; d[1].score = 0.9f;
        tracker.update(d, 2, atMs * kMs, nullptr);
    };
    const auto runUntil = [&](int64_t fromMs, int64_t toMs, float crosshairX) {
        controller.setCrosshair(crosshairX, 540.0f);
        for (int64_t atMs = fromMs; atMs < toMs; atMs += 8) {
            if (atMs % 16 == 0) {
                feed(atMs);
            }
            controller.step(atMs * kMs, tracker, profile, PlayerInput());
        }
    };
    runUntil(0, 800, aX);   // on A: it lands and the finger lifts
    const int idA = controller.lockedTrackId();
    CHECK(idA >= 0);
    CHECK(!controller.isTouching());
    runUntil(800, 1200, bX + 60.0f);   // near B: the lock moves to B
    CHECK(controller.lockedTrackId() != idA);
    bool correctedA = false;
    controller.setCrosshair(aX - 80.0f, 540.0f);
    for (int64_t atMs = 1200; atMs < 1800; atMs += 8) {
        if (atMs % 16 == 0) {
            feed(atMs);
        }
        controller.step(atMs * kMs, tracker, profile, PlayerInput());
        correctedA = correctedA || (controller.lockedTrackId() == idA && controller.isTouching());
    }
    CHECK(correctedA);
}

TEST(aim_hands_off_makes_a_new_correction_when_the_target_has_been_let_go_of) {
    // The assist lands on a target. The player then turns the camera 700 px away, past the reach of the assist,
    // so that the lock is let go of, and 665 px back, to within 35 px of the same target. It is a new
    // meeting with it: the finger goes down again and lands on it once more.
    SimulatedGame::Truth truth;
    truth.playerTurn = [](float seconds, float* speedX, float* speedY) {
        *speedX = 0.0f;
        *speedY = 0.0f;
        if (seconds >= 2.5f && seconds < 2.85f) {
            *speedX = 2000.0f;
        } else if (seconds >= 3.2f && seconds < 3.55f) {
            *speedX = -1900.0f;
        }
    };
    AimSettings handsOff = baseSettings();
    handsOff.afterLanding = AfterLanding::kHandsOff;
    SimulatedGame game(truth, handsOff, stationary(300.0f, 0.0f));
    float errorBeforeTheTurn = 1e9f;
    int touchesBeforeTheTurn = 0;
    float errorAtTheEnd = 1e9f;
    game.run(6.0f, [&](float seconds, float errorX, float errorY) {
        if (seconds >= 2.4f && seconds < 2.401f) {
            errorBeforeTheTurn = std::hypot(errorX, errorY);
            touchesBeforeTheTurn = game.touchCount();
        }
        if (seconds >= 5.9f && seconds < 5.901f) {
            errorAtTheEnd = std::hypot(errorX, errorY);
        }
    });
    CHECK(errorBeforeTheTurn < 8.0f);
    CHECK(game.touchCount() > touchesBeforeTheTurn);   // a finger went down again for the second correction
    CHECK(errorAtTheEnd < 8.0f);
    CHECK(!game.controller().isTouching());
}

TEST(aim_does_not_run_away_when_a_saved_camera_figure_is_far_wrong) {
    // An earlier run left the belief that the scene slides 0.9 px per finger pixel, with high
    // confidence; this game really slides it 6 px. The figures are only trusted as a guess, so the
    // first moves are small, the camera is measured, and the target is never lost on the way.
    SimulatedGame::Truth truth;
    truth.gain = 6.0f;
    truth.delayS = 0.1f;
    SimulatedGame game(truth, baseSettings(), stationary(100.0f, -60.0f));
    game.camera().seed({0.9f, 0.9f, 0.05f, false}, 0.9f);
    const Outcome result = measure(game, 5.0f, 100.0f);
    CHECK(result.peakError < 220.0f);      // never past the field of view, where the assist would let go
    CHECK(result.settleSeconds >= 0.0f);
    CHECK(result.settleSeconds < 3.5f);
    CHECK(result.finalRms < 8.0f);
}

TEST(aim_does_not_run_away_when_the_camera_cannot_be_watched_and_its_gain_is_wrong) {
    // The odometry reads nothing (a bare sky, a scene too busy to read), so the controller can only
    // go by what the detector shows and by a belief of 1.5 px of slide per finger pixel. The game
    // really slides the scene 6 px, or 12. The assist then moves with less authority: the target
    // stays within reach and is settled on (6), or at least never lost (12).
    for (const float gain : {6.0f, 12.0f}) {
        SimulatedGame::Truth truth;
        truth.gain = gain;
        truth.delayS = 0.1f;
        truth.measureCamera = false;
        SimulatedGame game(truth, baseSettings(), stationary(260.0f, 80.0f));
        const Outcome result = measure(game, 8.0f, 260.0f);
        CHECK(result.peakError < 300.0f);
        if (gain < 8.0f) {
            CHECK(result.settleSeconds >= 0.0f);
            CHECK(result.settleSeconds < 6.0f);
        }
        CHECK(result.finalRms < 120.0f);
    }
}

namespace {

/// A confirmed target sitting exactly on the crosshair, with the trigger switched on. The aim
/// finger never needs to move, so what the steps give back is only the trigger's doing. The
/// crosshair is on the head point (the default aim zone), well inside the fire zone — not on
/// the body's middle line, where the filtered box centre jitters a fraction of a pixel and the
/// zone test would flicker.
struct TriggerRig {
    explicit TriggerRig(int mode = 0, float holdMs = 50.0f) {
        settings = baseSettings();
        settings.zone = AimZone::kHead;
        settings.triggerEnabled = true;
        settings.triggerMode = mode;
        settings.triggerHoldMs = holdMs;
        settings.fireX = 2000.0f;
        settings.fireY = 900.0f;
        motion.setPrior({1.5f, 1.5f, 0.05f, false}, false);
        controller = std::make_unique<AimController>(settings, &motion);
        controller->setCrosshair(1200.0f, 468.0f);   // the head point of the box below: top 450 + 0.10 * 180
        for (int i = 0; i < 6; ++i) {
            Detection d;
            d.x = 1170.0f;
            d.y = 450.0f;   // box (1170, 450) to (1230, 630); head point (1200, 468) on the crosshair
            d.width = 60.0f;
            d.height = 180.0f;
            d.score = 0.9f;
            tracker.update(&d, 1, i * 16 * kMs, nullptr);
        }
    }

    /// Steps at 8 ms from `fromMs` and counts the fire actions. The target is fed again every
    /// other step, as a detector running at 60 Hz would, so the track stays alive for the run.
    struct Count {
        int downs = 0;
        int ups = 0;
        int64_t firstDownMs = -1;
        int64_t lastDownMs = -1;
        int64_t firstUpMs = -1;
    };
    Count step(int fromMs, int steps, const PlayerInput& player = PlayerInput(), bool feedTarget = true) {
        Count count;
        for (int i = 0; i < steps; ++i) {
            const int64_t atMs = fromMs + i * 8;
            if (feedTarget && i % 2 == 0) {
                Detection d;
                d.x = 1170.0f;
                d.y = 450.0f;
                d.width = 60.0f;
                d.height = 180.0f;
                d.score = 0.9f;
                tracker.update(&d, 1, atMs * kMs, nullptr);
            }
            const AimOutput out = controller->step(atMs * kMs, tracker, profile, player);
            if (out.trigger == TriggerAction::kFireDown) {
                ++count.downs;
                if (count.firstDownMs < 0) {
                    count.firstDownMs = atMs;
                    firstDownX = out.fireX;
                    firstDownY = out.fireY;
                }
                count.lastDownMs = atMs;
            }
            if (out.trigger == TriggerAction::kFireUp) {
                ++count.ups;
                if (count.firstUpMs < 0) {
                    count.firstUpMs = atMs;
                }
            }
        }
        return count;
    }

    AimSettings settings;
    CameraMotion motion;
    std::unique_ptr<AimController> controller;
    Tracker tracker;
    ModelProfile profile = ModelProfile::defaultsFor(1);
    float firstDownX = 0.0f;
    float firstDownY = 0.0f;
};

}  // namespace

TEST(manual_swipe_lifts_both_fingers_and_requires_a_fresh_lock) {
    TriggerRig rig;
    rig.controller->setCrosshair(1188.0f, 468.0f);  // in the fire zone, outside the dead zone
    CHECK(rig.step(100, 26).downs == 1);
    CHECK(rig.controller->isTouching());

    // Landscape POCO X7 Pro. A joystick drag and a resting thumb must leave the assist alone.
    touch::PlayerFingers fingers;
    LookWatch look;
    touch::PlayerFingers::Finger contacts[] = {{1, 400.0f, 850.0f}, {2, 2000.0f, 660.0f}};
    const auto steering = [&](int64_t ms) {
        fingers.update(ms * kMs, contacts, 2, 2712.0f);
        return look.update(ms * kMs, fingers.activity(), ms * kMs, 1900.0f, 2712.0f, 1220.0f);
    };
    CHECK(steering(284) == 0.0f);
    contacts[0].x += 12.0f;
    CHECK(steering(292) == 0.0f);
    contacts[1].x += 3.0f;
    PlayerInput manual;
    manual.steering = steering(300);
    CHECK(manual.steering > 0.25f);
    const AimOutput lift = rig.controller->step(308 * kMs, rig.tracker, rig.profile, manual);
    CHECK(lift.action == AimAction::kTouchUp);
    CHECK(lift.trigger == TriggerAction::kFireUp);
    CHECK(!rig.controller->telemetry().touching);
    CHECK(rig.controller->lockedTrackId() == -1);
    CHECK(rig.step(316, 30, manual).downs == 0);
    CHECK(!rig.controller->isTouching());
    CHECK(rig.step(556, 4).downs == 0);
    CHECK(rig.controller->isTouching());
    CHECK(rig.step(588, 8).downs == 1);
}

TEST(trigger_fires_after_the_hold_time_on_a_locked_target) {
    TriggerRig rig;
    const TriggerRig::Count count = rig.step(100, 26);   // 100 to 300 ms
    CHECK(count.downs == 1);
    CHECK(count.ups == 0);
    CHECK(count.firstDownMs >= 148 && count.firstDownMs <= 164);   // the 50 ms hold, on the 8 ms grid
    CHECK_NEAR(rig.firstDownX, 2000.0, 0.001);   // the fire finger goes to the fire button
    CHECK_NEAR(rig.firstDownY, 900.0, 0.001);
    CHECK(rig.controller->isTriggerFiring());
    // The fire only starts while the aim is on the target.
    CHECK(std::hypot(rig.controller->telemetry().errorX, rig.controller->telemetry().errorY) <=
          rig.controller->telemetry().deadzone);
}

TEST(trigger_does_not_fire_before_the_hold_time) {
    TriggerRig rig;
    const TriggerRig::Count count = rig.step(100, 6);   // 100 to 140 ms: the 50 ms hold is not met
    CHECK(count.downs == 0);
    CHECK(count.ups == 0);
    CHECK(!rig.controller->isTriggerFiring());
}

TEST(trigger_never_fires_when_off) {
    TriggerRig rig;
    rig.controller->setSettings([&] {
        AimSettings settings = rig.settings;
        settings.triggerEnabled = false;
        return settings;
    }());
    const TriggerRig::Count count = rig.step(100, 26);
    CHECK(count.downs == 0);
    CHECK(count.ups == 0);
    CHECK(!rig.controller->isTriggerFiring());
}

TEST(trigger_never_fires_at_a_target_that_is_not_yet_confirmed) {
    AimSettings settings = baseSettings();
    settings.zone = AimZone::kCenter;
    settings.triggerEnabled = true;
    settings.triggerHoldMs = 50.0f;
    CameraMotion motion;
    AimController controller(settings, &motion);
    controller.setCrosshair(1200.0f, 540.0f);
    Tracker tracker;
    const ModelProfile profile = ModelProfile::defaultsFor(1);
    for (int i = 0; i < 2; ++i) {   // two sightings: still tentative, not a target to fire at
        Detection d;
        d.x = 1170.0f;
        d.y = 450.0f;
        d.width = 60.0f;
        d.height = 180.0f;
        d.score = 0.9f;
        tracker.update(&d, 1, i * 16 * kMs, nullptr);
    }
    int downs = 0;
    for (int i = 0; i < 26; ++i) {
        if (controller.step((100 + i * 8) * kMs, tracker, profile, PlayerInput()).trigger == TriggerAction::kFireDown) {
            ++downs;
        }
    }
    CHECK(downs == 0);
    CHECK(controller.lockedTrackId() == -1);
}

TEST(trigger_never_fires_while_the_player_steers_hard) {
    TriggerRig rig;
    PlayerInput player;
    player.steering = 1.0f;
    const TriggerRig::Count count = rig.step(100, 26, player);
    CHECK(count.downs == 0);
    CHECK(count.ups == 0);
    CHECK(!rig.controller->isTriggerFiring());
}

TEST(trigger_fires_when_the_crosshair_is_on_the_chest_not_the_head) {
    TriggerRig rig;
    // The chest, 31 px below the head aim point: far outside the dead zone (7.2 px), so the old
    // point test would never fire here — but inside the body's upper half.
    rig.controller->setCrosshair(1200.0f, 499.0f);
    const TriggerRig::Count count = rig.step(100, 26);
    CHECK(count.downs == 1);
    CHECK(count.ups == 0);
    CHECK(count.firstDownMs >= 148 && count.firstDownMs <= 164);   // the 50 ms hold, on the 8 ms grid
    CHECK(rig.controller->isTriggerFiring());
    // The fire is on the chest, not on the aim point: the error is well outside the dead zone.
    CHECK(std::hypot(rig.controller->telemetry().errorX, rig.controller->telemetry().errorY) >
          rig.controller->telemetry().deadzone);
}

TEST(trigger_does_not_fire_when_the_crosshair_is_on_the_legs) {
    TriggerRig rig;
    rig.controller->setCrosshair(1200.0f, 580.0f);   // below the middle of the box: the legs
    const TriggerRig::Count count = rig.step(100, 26);
    CHECK(count.downs == 0);
    CHECK(count.ups == 0);
    CHECK(!rig.controller->isTriggerFiring());
}

TEST(trigger_does_not_fire_when_the_crosshair_is_beside_the_body) {
    TriggerRig rig;
    rig.controller->setCrosshair(1260.0f, 499.0f);   // chest height, but 30 px past the box edge
    const TriggerRig::Count count = rig.step(100, 26);
    CHECK(count.downs == 0);
    CHECK(count.ups == 0);
    CHECK(!rig.controller->isTriggerFiring());
}

TEST(trigger_hold_restarts_when_the_crosshair_leaves_the_fire_zone) {
    TriggerRig rig;
    rig.controller->setCrosshair(1200.0f, 499.0f);   // on the chest, inside the fire zone
    int downs = 0;
    int64_t firstDownMs = -1;
    for (int i = 0; i < 40; ++i) {
        const int64_t atMs = 100 + i * 8;
        if (i == 4) {
            rig.controller->setCrosshair(1200.0f, 580.0f);   // off the zone, onto the legs
        }
        if (i == 8) {
            rig.controller->setCrosshair(1200.0f, 499.0f);   // back on the chest
        }
        if (i % 2 == 0) {   // the target is fed again every other step, as a detector at 60 Hz would
            Detection d;
            d.x = 1170.0f;
            d.y = 450.0f;
            d.width = 60.0f;
            d.height = 180.0f;
            d.score = 0.9f;
            rig.tracker.update(&d, 1, atMs * kMs, nullptr);
        }
        const AimOutput out = rig.controller->step(atMs * kMs, rig.tracker, rig.profile, PlayerInput());
        if (out.trigger == TriggerAction::kFireDown) {
            ++downs;
            if (firstDownMs < 0) {
                firstDownMs = atMs;
            }
        }
    }
    CHECK(downs == 1);
    // The stay before the excursion lasted 32 ms, short of the 50 ms hold, so the hold restarts
    // at the re-entry (164 ms) and the fire is due at about 220 ms, not 150 ms.
    CHECK(firstDownMs >= 212 && firstDownMs <= 228);
    CHECK(rig.controller->isTriggerFiring());
}

TEST(trigger_lifts_the_fire_finger_when_the_target_is_lost) {
    TriggerRig rig;
    const TriggerRig::Count fired = rig.step(100, 26, PlayerInput(), /*feedTarget=*/false);
    CHECK(fired.downs == 1);
    CHECK(rig.controller->isTriggerFiring());

    // The target disappears for good: the fire holds through the release grace, then lifts.
    TriggerRig::Count lost;
    for (int i = 0; i < 200; ++i) {
        rig.tracker.update(nullptr, 0, (7 + i) * 16 * kMs, nullptr);
        const AimOutput out = rig.controller->step((101 + i * 8) * kMs, rig.tracker, rig.profile, PlayerInput());
        if (out.trigger == TriggerAction::kFireUp) {
            ++lost.ups;
            if (lost.firstUpMs < 0) {
                lost.firstUpMs = 101 + i * 8;
            }
        }
        if (out.trigger == TriggerAction::kFireDown) {
            ++lost.downs;
        }
    }
    CHECK(lost.downs == 0);   // no second fire at a target that is gone
    CHECK(lost.ups == 1);
    // The track leaves the snapshots about 110 ms after its last sighting, and the fire then
    // holds for the 100 ms release grace before lifting.
    CHECK(lost.firstUpMs >= 285 && lost.firstUpMs <= 301);
    CHECK(!rig.controller->isTriggerFiring());
    CHECK(rig.controller->lockedTrackId() == -1);
}

TEST(trigger_release_lifts_the_fire_finger_at_once) {
    TriggerRig rig;
    const TriggerRig::Count fired = rig.step(100, 26);
    CHECK(fired.downs == 1);
    rig.controller->release();
    const AimOutput out = rig.controller->step(308 * kMs, rig.tracker, rig.profile, PlayerInput());
    CHECK(out.trigger == TriggerAction::kFireUp);
    CHECK(!rig.controller->isTriggerFiring());
}

TEST(trigger_hold_mode_lifts_after_the_longest_hold_and_rests) {
    TriggerRig rig;
    rig.controller->setSettings([&] {
        AimSettings settings = rig.settings;
        settings.triggerMaxHoldMs = 200.0f;
        settings.triggerCooldownMs = 500.0f;
        return settings;
    }());
    const TriggerRig::Count count = rig.step(100, 100);   // 100 to 900 ms
    CHECK(count.downs == 2);   // the hold, then a second one after the cooldown
    CHECK(count.ups == 1);
    CHECK(count.firstUpMs >= 348 && count.firstUpMs <= 364);   // 200 ms after the first down
    CHECK(count.lastDownMs >= 848);   // not before the 500 ms cooldown is over
    CHECK(rig.controller->isTriggerFiring());
}

TEST(trigger_burst_mode_fires_a_fixed_number_of_taps) {
    TriggerRig rig(1);   // burst mode
    rig.controller->setSettings([&] {
        AimSettings settings = rig.settings;
        settings.triggerBurstRounds = 3;
        settings.triggerTapMs = 80.0f;
        settings.triggerTapIntervalMs = 300.0f;
        settings.triggerCooldownMs = 500.0f;
        return settings;
    }());
    const TriggerRig::Count count = rig.step(100, 251);   // 100 to 2100 ms: two bursts
    CHECK(count.downs == 6);
    CHECK(count.ups == 6);
    CHECK(rig.controller->isTriggerFiring() == false);   // the second burst has finished too
}

TEST(trigger_tap_mode_taps_repeatedly_while_on_target) {
    TriggerRig rig(2);   // tap mode
    rig.controller->setSettings([&] {
        AimSettings settings = rig.settings;
        settings.triggerTapMs = 80.0f;
        settings.triggerTapIntervalMs = 300.0f;
        return settings;
    }());
    const TriggerRig::Count count = rig.step(100, 176);   // 100 to 1500 ms: five taps
    CHECK(count.downs == 5);
    CHECK(count.ups == 5);
}

namespace {

/// Sprays at a standing target, 1.5 s of fire then 0.5 s of rest, while the view climbs at `climbPxS` (screen
/// px/s) during each spray. Returns how far below the crosshair the target sat, on average, in the second half
/// of the last three sprays; `learnedOut` gets the hipfire recoil rate in use at the end.
float sprayAtClimbingView(bool learn, float climbPxS, int sprays, float* learnedOut) {
    AimSettings settings = baseSettings();
    settings.anchorRadiusPx = 100000.0f;
    settings.recoilAutoLearn = learn;
    SimulatedGame::Truth truth;
    const auto firing = [](float t) { return std::fmod(t, 2.0f) >= 0.2f && std::fmod(t, 2.0f) < 1.7f; };
    truth.firingAt = firing;
    truth.playerTurn = [climbPxS, firing](float t, float* x, float* y) {
        *x = 0.0f;
        *y = firing(t) ? climbPxS : 0.0f;   // the view climbs: the scene slides down the screen
    };
    SimulatedGame::Belief belief;
    belief.learn = false;
    SimulatedGame game(truth, settings, [](float, float* x, float* y) { *x = 1200.0f; *y = 540.0f; }, 7, belief);
    const float seconds = 2.0f * static_cast<float>(sprays);
    float errorSum = 0.0f;
    int errorCount = 0;
    game.run(seconds, [&](float t, float, float errorY) {
        const float inSpray = std::fmod(t, 2.0f);
        if (t >= seconds - 6.0f && inSpray >= 0.95f && inSpray < 1.7f) {
            errorSum += errorY;
            ++errorCount;
        }
    });
    float hipfire = settings.recoilControlPxS;
    float scoped = 0.0f;
    game.controller().takeLearnedRecoil(&hipfire, &scoped);
    *learnedOut = hipfire;
    return errorSum / static_cast<float>(std::max(errorCount, 1));
}

}  // namespace

TEST(recoil_learning_takes_out_the_error_a_steady_climb_leaves) {
    float learned = 0.0f;
    const float fixedError = sprayAtClimbingView(false, 90.0f, 15, &learned);
    const float learnedError = sprayAtClimbingView(true, 90.0f, 15, &learned);
    // The feedback alone leaves the target sitting below the crosshair while spraying.
    CHECK(fixedError > 2.0f);
    // Learning finds a pull near the climb (90 px/s on screen = 60 finger px/s at gain 1.5)...
    CHECK(learned > 40.0f && learned < 90.0f);
    // ...and the leftover shrinks.
    CHECK(std::fabs(learnedError) < 0.6f * fixedError);
}

TEST(trigger_lifts_its_finger_and_stays_off_while_the_player_fires) {
    TriggerRig rig;
    CHECK(rig.step(100, 26).downs == 1);   // the bot is firing
    PlayerInput player;
    player.firing = true;                  // the player's own thumb lands on the fire button
    const TriggerRig::Count whilePlayerFires = rig.step(308, 26, player);
    CHECK(whilePlayerFires.ups == 1);      // the bot's finger lifts at once...
    CHECK(whilePlayerFires.downs == 0);    // ...and does not press again while the player fires
    CHECK(!rig.controller->isTriggerFiring());
    // The player lets go: the bot may fire again after its hold time.
    CHECK(rig.step(516, 26).downs == 1);
}

TEST(a_scoped_finger_may_take_bigger_vertical_steps_than_a_hipfire_one) {
    // The same enormous vertical error, once hipfire and once scoped: scoping in lifts the
    // per-step Y cap from 6 px to 12 px, so the first vertical move is bigger, and still
    // bounded by the doubled cap.
    auto firstVerticalMove = [](bool scoped) {
        AimSettings settings = baseSettings();
        settings.fovRadiusPx = 20000.0f;    // let the fixture acquire its deliberately enormous target
        settings.anchorRadiusPx = 100000.0f;  // isolate delta limiting from the normal touch-area re-centre
        CameraMotion motion;
        motion.setPrior({1.5f, 1.5f, 0.05f, false}, false);
        motion.setScoped(scoped);
        AimController controller(settings, &motion);
        controller.setCrosshair(1200.0f, 540.0f);
        Tracker tracker;
        const ModelProfile profile = ModelProfile::defaultsFor(1);
        controller.setCrosshair(1200.0f, -200000.0f);
        prepareLargeTarget(&controller, &tracker, profile);
        controller.setCrosshair(1200.0f, 540.0f);
        const float fingerY = settings.anchorY;
        for (int i = 0; i < 50; ++i) {
            const AimOutput out = controller.step((108 + i * 8) * kMs, tracker, profile, PlayerInput());
            if (out.action == AimAction::kTouchMove) {
                return std::fabs(out.y - fingerY);
            }
        }
        return -1.0f;
    };
    const float hipfire = firstVerticalMove(false);
    const float scoped = firstVerticalMove(true);
    std::printf("    first vertical move: hipfire %.1f px, scoped %.1f px\n", hipfire, scoped);
    CHECK(hipfire > 0.0f);
    CHECK(scoped > 0.0f);
    CHECK(hipfire <= 6.0f);    // the hipfire Y cap
    CHECK(scoped > hipfire);   // scoping in lifts the cap
    CHECK(scoped <= 12.0f);    // ...to twice the hipfire cap
}
