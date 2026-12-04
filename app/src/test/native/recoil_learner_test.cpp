#include "core/recoil_learner.h"

#include "test_harness.h"

using aimbuddy::RecoilLearner;

namespace {

constexpr int64_t kMs = 1'000'000;

/// A spray of `lengthMs` at 60 steps a second with the target `errorY` finger px below the aim point.
void spray(RecoilLearner* learner, int64_t* nowMs, int state, int lengthMs, float errorY, float maxPxS = 300.0f) {
    for (int t = 0; t < lengthMs; t += 16) {
        learner->observe(*nowMs * kMs, true, state, true, errorY, maxPxS);
        *nowMs += 16;
    }
    learner->observe(*nowMs * kMs, false, state, false, 0.0f, maxPxS);
    *nowMs += 500;
}

}  // namespace

TEST(recoil_learning_pulls_more_while_the_target_sits_below_the_aim) {
    RecoilLearner learner;
    CHECK(learner.rate(RecoilLearner::kScoped, 40.0f) == 40.0f);
    int64_t now = 1000;
    spray(&learner, &now, RecoilLearner::kScoped, 800, 4.0f);   // 4 finger px below: pull more
    CHECK(learner.learned(RecoilLearner::kScoped) > 40.0f);
    CHECK(learner.learned(RecoilLearner::kScoped) <= 40.0f + RecoilLearner::kMaxStepPxS);
    float hip = 0.0f;
    float scoped = 0.0f;
    CHECK(learner.takeChange(&hip, &scoped));
    CHECK(scoped == learner.learned(RecoilLearner::kScoped));
    CHECK(!learner.takeChange(&hip, &scoped));
    // Hipfire was not touched.
    CHECK(learner.rate(RecoilLearner::kHipfire, 10.0f) == 10.0f);
}

TEST(recoil_learning_pulls_less_when_the_aim_ends_below_and_stays_in_bounds) {
    RecoilLearner learner;
    learner.rate(RecoilLearner::kHipfire, 5.0f);
    int64_t now = 1000;
    for (int i = 0; i < 10; ++i) {
        spray(&learner, &now, RecoilLearner::kHipfire, 800, -10.0f, 100.0f);
    }
    CHECK(learner.learned(RecoilLearner::kHipfire) == 0.0f);
    for (int i = 0; i < 20; ++i) {
        spray(&learner, &now, RecoilLearner::kHipfire, 800, 50.0f, 100.0f);
    }
    CHECK(learner.learned(RecoilLearner::kHipfire) == 100.0f);
}

TEST(recoil_learning_ignores_short_taps_and_unfit_samples) {
    RecoilLearner learner;
    learner.rate(RecoilLearner::kScoped, 30.0f);
    int64_t now = 1000;
    spray(&learner, &now, RecoilLearner::kScoped, 200, 10.0f);   // a tap: too short
    CHECK(learner.learned(RecoilLearner::kScoped) == 30.0f);
    for (int t = 0; t < 900; t += 16) {   // a long spray with no sample fit to read
        learner.observe(now * kMs, true, RecoilLearner::kScoped, false, 10.0f, 300.0f);
        now += 16;
    }
    learner.observe(now * kMs, false, RecoilLearner::kScoped, false, 0.0f, 300.0f);
    CHECK(learner.learned(RecoilLearner::kScoped) == 30.0f);
}

TEST(recoil_learning_keeps_its_own_written_back_values_but_takes_the_players) {
    RecoilLearner learner;
    learner.rate(RecoilLearner::kScoped, 30.0f);
    int64_t now = 1000;
    spray(&learner, &now, RecoilLearner::kScoped, 800, 3.0f);
    const float first = learner.learned(RecoilLearner::kScoped);
    spray(&learner, &now, RecoilLearner::kScoped, 800, 3.0f);
    const float second = learner.learned(RecoilLearner::kScoped);
    CHECK(second > first);
    // The settings still say 30, then catch up a step behind: learning is not thrown back.
    CHECK(learner.rate(RecoilLearner::kScoped, 30.0f) == second);
    CHECK(learner.rate(RecoilLearner::kScoped, first) == second);
    // The player moves the slider: their value wins.
    CHECK(learner.rate(RecoilLearner::kScoped, 120.0f) == 120.0f);
}

TEST(recoil_learning_drops_a_spray_that_changed_scope_state) {
    RecoilLearner learner;
    learner.rate(RecoilLearner::kHipfire, 10.0f);
    learner.rate(RecoilLearner::kScoped, 50.0f);
    int64_t now = 1000;
    for (int t = 0; t < 600; t += 16) {
        learner.observe(now * kMs, true, RecoilLearner::kHipfire, true, 8.0f, 100.0f);
        now += 16;
    }
    for (int t = 0; t < 200; t += 16) {
        learner.observe(now * kMs, true, RecoilLearner::kScoped, true, 8.0f, 300.0f);
        now += 16;
    }
    learner.observe(now * kMs, false, RecoilLearner::kScoped, false, 0.0f, 300.0f);
    CHECK(learner.learned(RecoilLearner::kHipfire) == 10.0f);   // the hipfire part was dropped
    CHECK(learner.learned(RecoilLearner::kScoped) == 50.0f);    // and the scoped part was too short
}
