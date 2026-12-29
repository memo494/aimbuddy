#include <cstring>
#include <string>

#include "core/aim_decision_log.h"
#include "test_harness.h"

using namespace aimbuddy;

namespace {

/// A decision on target 3, closing in, finger sliding: the common shape of a step mid-lock.
AimDecision baseDecision() {
    AimDecision decision;
    decision.targetId = 3;
    decision.errorX = 24.0f;
    decision.errorY = -6.0f;
    decision.action = AimAction::kTouchMove;
    decision.fingerX = 812.0f;
    decision.fingerY = 340.0f;
    return decision;
}

bool contains(const char* line, const char* part) {
    return std::strstr(line, part) != nullptr;
}

}  // namespace

TEST(first_decision_always_produces_a_line) {
    AimDecisionLogger logger;
    char line[192];
    CHECK(logger.record(baseDecision(), line, sizeof(line)));
    CHECK(logger.count() == 1);
    CHECK(logger.notedCount() == 1);
}

TEST(line_says_target_error_scope_and_action) {
    AimDecisionLogger logger;
    char line[192];
    AimDecision decision = baseDecision();
    decision.scoped = true;
    CHECK(logger.record(decision, line, sizeof(line)));
    CHECK(contains(line, "Decision:"));
    CHECK(contains(line, "target 3"));
    CHECK(contains(line, "error +24/-6 px"));
    CHECK(contains(line, "scoped"));
    CHECK(contains(line, "finger moved to (812, 340)"));
}

TEST(line_says_no_target_and_finger_down) {
    AimDecisionLogger logger;
    char line[192];
    AimDecision decision = baseDecision();
    decision.targetId = -1;
    decision.action = AimAction::kTouchDown;
    CHECK(logger.record(decision, line, sizeof(line)));
    CHECK(contains(line, "no target"));
    CHECK(contains(line, "finger down at (812, 340)"));
    CHECK(contains(line, "hip"));
}

TEST(repeat_of_the_same_decision_produces_no_line_but_still_counts) {
    AimDecisionLogger logger;
    char line[192];
    const AimDecision decision = baseDecision();
    CHECK(logger.record(decision, line, sizeof(line)));
    // The error shrinking as the aim closes is not a new decision: no line, but it is counted
    // and kept as the latest.
    AimDecision closing = decision;
    closing.errorX = 3.0f;
    closing.fingerX = 820.0f;
    CHECK(!logger.record(closing, line, sizeof(line)));
    CHECK(logger.count() == 2);
    CHECK(logger.notedCount() == 1);
    CHECK_NEAR(logger.latest().errorX, 3.0, 0.001);
}

TEST(target_change_produces_a_line) {
    AimDecisionLogger logger;
    char line[192];
    CHECK(logger.record(baseDecision(), line, sizeof(line)));
    AimDecision other = baseDecision();
    other.targetId = 5;
    CHECK(logger.record(other, line, sizeof(line)));
    CHECK(contains(line, "target 5"));
    CHECK(logger.notedCount() == 2);
}

TEST(losing_the_target_produces_a_line) {
    AimDecisionLogger logger;
    char line[192];
    CHECK(logger.record(baseDecision(), line, sizeof(line)));
    AimDecision lost = baseDecision();
    lost.targetId = -1;
    lost.action = AimAction::kTouchUp;
    CHECK(logger.record(lost, line, sizeof(line)));
    CHECK(contains(line, "no target"));
    CHECK(contains(line, "finger up"));
}

TEST(scope_change_produces_a_line) {
    AimDecisionLogger logger;
    char line[192];
    CHECK(logger.record(baseDecision(), line, sizeof(line)));
    AimDecision scoped = baseDecision();
    scoped.scoped = true;
    CHECK(logger.record(scoped, line, sizeof(line)));
    CHECK(contains(line, "scoped"));
}

TEST(fire_finger_change_produces_a_line_and_is_named) {
    AimDecisionLogger logger;
    char line[192];
    CHECK(logger.record(baseDecision(), line, sizeof(line)));
    AimDecision firing = baseDecision();
    firing.trigger = TriggerAction::kFireDown;
    CHECK(logger.record(firing, line, sizeof(line)));
    CHECK(contains(line, "fire finger down"));
    AimDecision released = baseDecision();
    released.trigger = TriggerAction::kFireUp;
    CHECK(logger.record(released, line, sizeof(line)));
    CHECK(contains(line, "fire finger up"));
}

TEST(line_mentions_the_player_steering_and_firing) {
    AimDecisionLogger logger;
    char line[192];
    AimDecision decision = baseDecision();
    decision.steering = 0.4f;
    decision.playerFiring = true;
    CHECK(logger.record(decision, line, sizeof(line)));
    CHECK(contains(line, "player steering 40%"));
    CHECK(contains(line, "player firing"));
}

TEST(reset_makes_the_next_decision_produce_a_line_again) {
    AimDecisionLogger logger;
    char line[192];
    const AimDecision decision = baseDecision();
    CHECK(logger.record(decision, line, sizeof(line)));
    CHECK(!logger.record(decision, line, sizeof(line)));
    logger.reset();
    CHECK(logger.count() == 0);
    CHECK(logger.notedCount() == 0);
    CHECK(logger.record(decision, line, sizeof(line)));
}

TEST(line_fits_the_session_logs_line_size) {
    AimDecisionLogger logger;
    char line[192];
    AimDecision decision = baseDecision();
    decision.scoped = true;
    decision.steering = 1.0f;
    decision.playerFiring = true;
    decision.trigger = TriggerAction::kFireDown;
    decision.errorX = -1234.0f;
    decision.errorY = 987.0f;
    CHECK(logger.record(decision, line, sizeof(line)));
    CHECK(std::strlen(line) < sizeof(line));
}
