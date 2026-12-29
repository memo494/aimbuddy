#include <vector>

#include "core/player_fingers.h"
#include "test_harness.h"

using aimbuddy::touch::PlayerFingers;

namespace {

constexpr float kDisplayWidth = 2400.0f;
constexpr int64_t kMs = 1'000'000;

/// A finger that starts at (x, y) and moves by (vx, vy) pixels a second.
struct Mover {
    int32_t id;
    float x;
    float y;
    float vx;
    float vy;
};

/// Feeds the fingers to a tracker every `periodMs` for `milliseconds`, starting at `startMs`; returns the time reached.
int64_t drive(PlayerFingers* fingers, const std::vector<Mover>& movers, int64_t startMs, int milliseconds, int periodMs) {
    int64_t atMs = startMs;
    for (int elapsed = 0; elapsed <= milliseconds; elapsed += periodMs) {
        atMs = startMs + elapsed;
        const float seconds = static_cast<float>(elapsed) * 0.001f;
        std::vector<PlayerFingers::Finger> now;
        for (const Mover& mover : movers) {
            now.push_back({mover.id, mover.x + mover.vx * seconds, mover.y + mover.vy * seconds});
        }
        fingers->update(atMs * kMs, now.data(), static_cast<int>(now.size()), kDisplayWidth);
    }
    return atMs;
}

}  // namespace

TEST(a_finger_moving_steadily_is_measured_at_its_speed) {
    PlayerFingers fingers;
    drive(&fingers, {{1, 1500.0f, 600.0f, 600.0f, 0.0f}}, 1000, 400, 20);
    CHECK(fingers.activity().fingersDown == 1);
    CHECK_NEAR(fingers.activity().rightPxS, 600.0, 30.0);
    CHECK_NEAR(fingers.activity().leftPxS, 0.0, 1e-6);
}

TEST(a_finger_that_stays_still_has_no_speed) {
    PlayerFingers fingers;
    drive(&fingers, {{1, 1900.0f, 500.0f, 0.0f, 0.0f}}, 1000, 1000, 20);
    CHECK(fingers.activity().fingersDown == 1);
    CHECK_NEAR(fingers.activity().rightPxS, 0.0, 1e-6);
}

TEST(a_finger_that_stops_slows_down_within_a_moment) {
    PlayerFingers fingers;
    const int64_t movedUntilMs = drive(&fingers, {{1, 1500.0f, 600.0f, 800.0f, 0.0f}}, 1000, 500, 20);
    CHECK_NEAR(fingers.activity().rightPxS, 800.0, 40.0);
    // It stops where it got to, and the tracker is only told where it is.
    drive(&fingers, {{1, 1500.0f + 800.0f * 0.5f, 600.0f, 0.0f, 0.0f}}, movedUntilMs + 20, 200, 20);
    CHECK(fingers.activity().rightPxS < 40.0f);
}

TEST(the_two_halves_of_the_display_are_told_apart) {
    PlayerFingers fingers;
    // A thumb on the joystick on the left moves fast; the one on the right moves slowly.
    drive(&fingers, {{1, 300.0f, 700.0f, 0.0f, 600.0f}, {2, 1800.0f, 500.0f, 100.0f, 0.0f}}, 1000, 400, 20);
    CHECK(fingers.activity().fingersDown == 2);
    CHECK_NEAR(fingers.activity().leftPxS, 600.0, 30.0);
    CHECK_NEAR(fingers.activity().rightPxS, 100.0, 10.0);
}

TEST(a_lifted_finger_is_forgotten_and_a_new_one_starts_from_rest) {
    PlayerFingers fingers;
    const int64_t atMs = drive(&fingers, {{1, 1500.0f, 600.0f, 900.0f, 0.0f}}, 1000, 300, 20);
    CHECK(fingers.activity().rightPxS > 500.0f);

    fingers.update((atMs + 20) * kMs, nullptr, 0, kDisplayWidth);
    CHECK(fingers.activity().fingersDown == 0);
    CHECK_NEAR(fingers.activity().rightPxS, 0.0, 1e-6);

    // A new finger far away from where the old one was is not mistaken for the old one moving there.
    const PlayerFingers::Finger fresh{2, 300.0f, 200.0f};
    fingers.update((atMs + 40) * kMs, &fresh, 1, kDisplayWidth);
    CHECK(fingers.activity().fingersDown == 1);
    CHECK_NEAR(fingers.activity().leftPxS, 0.0, 1e-6);
    CHECK_NEAR(fingers.activity().rightPxS, 0.0, 1e-6);
}

TEST(the_same_instant_told_twice_changes_nothing) {
    PlayerFingers fingers;
    const int64_t atMs = drive(&fingers, {{1, 1500.0f, 600.0f, 600.0f, 0.0f}}, 1000, 300, 20);
    const float before = fingers.activity().rightPxS;
    const PlayerFingers::Finger moved{1, 1500.0f + 600.0f * 0.3f + 40.0f, 600.0f};
    fingers.update(atMs * kMs, &moved, 1, kDisplayWidth);   // the time of the last update, with the finger somewhere else
    CHECK_NEAR(fingers.activity().rightPxS, before, 1e-3);
}

TEST(a_finger_reported_every_millisecond_is_measured_at_its_speed_too) {
    PlayerFingers fingers;
    drive(&fingers, {{1, 1500.0f, 600.0f, 600.0f, 0.0f}}, 1000, 400, 1);
    CHECK_NEAR(fingers.activity().rightPxS, 600.0, 30.0);
}

TEST(resetting_forgets_every_finger) {
    PlayerFingers fingers;
    drive(&fingers, {{1, 1500.0f, 600.0f, 600.0f, 0.0f}}, 1000, 300, 20);
    fingers.reset();
    CHECK(fingers.activity().fingersDown == 0);
    CHECK_NEAR(fingers.activity().rightPxS, 0.0, 1e-6);
}

TEST(a_finger_that_lands_on_the_fire_button_counts_as_firing_until_it_lifts) {
    PlayerFingers fingers;
    fingers.setFireZone(2100.0f, 800.0f, 90.0f);
    // A look thumb elsewhere on the right half: not firing.
    drive(&fingers, {{1, 1700.0f, 400.0f, 300.0f, 0.0f}}, 0, 100, 10);
    CHECK(!fingers.activity().fireHeld);
    // A thumb landing near the fire button: firing, even when it then drags off it (PUBG lets the
    // fire button turn the camera), and its drag still counts as steering speed.
    drive(&fingers, {{2, 2130.0f, 820.0f, -600.0f, 0.0f}}, 110, 300, 10);
    CHECK(fingers.activity().fireHeld);
    CHECK(fingers.activity().rightPxS > 300.0f);
    // Lifted: not firing any more.
    fingers.update(500 * kMs, nullptr, 0, kDisplayWidth);
    CHECK(!fingers.activity().fireHeld);
}

TEST(without_a_fire_button_place_nothing_counts_as_firing) {
    PlayerFingers fingers;
    drive(&fingers, {{1, 2100.0f, 800.0f, 0.0f, 0.0f}}, 0, 100, 10);
    CHECK(!fingers.activity().fireHeld);
    fingers.setFireZone(2100.0f, 800.0f, 90.0f);
    fingers.setFireZone(2100.0f, 800.0f, 0.0f);   // forgotten again
    drive(&fingers, {{2, 2100.0f, 800.0f, 0.0f, 0.0f}}, 200, 100, 10);
    CHECK(!fingers.activity().fireHeld);
}

TEST(presses_on_the_scope_button_are_counted_and_held_is_reported) {
    PlayerFingers fingers;
    fingers.setFireZone(2100.0f, 800.0f, 90.0f);
    fingers.setScopeZone(2000.0f, 550.0f, 70.0f);
    CHECK(fingers.activity().scopePresses == 0);
    // A quick tap on the scope button, shorter than a report.
    drive(&fingers, {{1, 2005.0f, 545.0f, 0.0f, 0.0f}}, 0, 20, 10);
    CHECK(fingers.activity().scopeHeld);
    CHECK(!fingers.activity().fireHeld);
    fingers.update(30 * kMs, nullptr, 0, kDisplayWidth);
    CHECK(!fingers.activity().scopeHeld);
    CHECK(fingers.activity().scopePresses == 1);
    // A finger on the fire button is not a scope press.
    drive(&fingers, {{2, 2100.0f, 800.0f, 0.0f, 0.0f}}, 100, 50, 10);
    CHECK(fingers.activity().fireHeld);
    CHECK(fingers.activity().scopePresses == 1);
    fingers.update(200 * kMs, nullptr, 0, kDisplayWidth);
    // A second press is counted once, however long it stays down.
    drive(&fingers, {{3, 1995.0f, 555.0f, 0.0f, 0.0f}}, 300, 300, 10);
    CHECK(fingers.activity().scopePresses == 2);
}

TEST(where_the_two_buttons_overlap_the_nearer_one_takes_the_finger) {
    PlayerFingers fingers;
    fingers.setFireZone(2100.0f, 800.0f, 120.0f);
    fingers.setScopeZone(2100.0f, 650.0f, 120.0f);
    drive(&fingers, {{1, 2100.0f, 700.0f, 0.0f, 0.0f}}, 0, 50, 10);   // nearer the scope button
    CHECK(fingers.activity().scopeHeld);
    CHECK(!fingers.activity().fireHeld);
    fingers.update(100 * kMs, nullptr, 0, kDisplayWidth);
    drive(&fingers, {{2, 2100.0f, 760.0f, 0.0f, 0.0f}}, 200, 50, 10);   // nearer the fire button
    CHECK(fingers.activity().fireHeld);
    CHECK(!fingers.activity().scopeHeld);
}

TEST(motion_reports_follow_a_120_hz_display_and_contact_changes_do_not_wait) {
    PlayerFingers fingers;
    PlayerFingers::Finger finger{1, 1770.0f, 400.0f};
    CHECK(fingers.reportDue(999 * kMs, 0));
    fingers.update(999 * kMs, nullptr, 0, 2712.0f);
    CHECK(!fingers.reportDue(1000 * kMs, 0));
    CHECK(fingers.reportDue(1000 * kMs, 1));
    fingers.update(1000 * kMs, &finger, 1, 2712.0f);
    CHECK(!fingers.reportDue(1002 * kMs, 1));  // 480 Hz touch samples
    CHECK(fingers.reportDue(1002 * kMs, 2));
    CHECK(fingers.reportDue(1002 * kMs, 0));
    CHECK(fingers.reportDue(1008 * kMs, 1));
    fingers.update(1008 * kMs, &finger, 1, 2712.0f);
    CHECK(!fingers.reportDue(1009 * kMs, 1));
    fingers.reset();
    CHECK(fingers.reportDue(1010 * kMs, 1));
}

TEST(a_swipe_that_crosses_the_middle_keeps_its_original_side) {
    PlayerFingers fingers;
    PlayerFingers::Finger finger{1, 1400.0f, 500.0f};
    fingers.update(1000 * kMs, &finger, 1, 2712.0f);
    finger.x = 1300.0f;
    fingers.update(1010 * kMs, &finger, 1, 2712.0f);
    CHECK(fingers.activity().rightPxS > 0.0f);
    CHECK(fingers.activity().leftPxS == 0.0f);
    fingers.update(1020 * kMs, nullptr, 0, 2712.0f);
    fingers.update(1030 * kMs, &finger, 1, 2712.0f);
    finger.x = 1400.0f;
    fingers.update(1040 * kMs, &finger, 1, 2712.0f);
    CHECK(fingers.activity().leftPxS > 0.0f);
    CHECK(fingers.activity().rightPxS == 0.0f);
}
