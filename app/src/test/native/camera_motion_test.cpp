#include <cmath>

#include "core/camera_motion.h"
#include "core/finger_log.h"
#include "core/measured_motion.h"
#include "core/response_estimator.h"
#include "test_harness.h"

using namespace aimbuddy;

namespace {

constexpr int64_t kMs = 1'000'000;

/**
 * Feeds the estimator a scene that slides `gain` times the finger's move, `delayS` after it, as seen
 * by 60 Hz frames. The finger sweeps back and forth, like a controller closing on a target.
 */
void feedEstimator(ResponseEstimator& estimator, FingerLog& log, float gain, float delayS, bool invertY, int seconds,
                   testing::Random& random, float noisePx) {
    const int64_t frameNs = 16 * kMs;
    for (int frame = 1; frame <= seconds * 60; ++frame) {
        const int64_t toNs = frame * frameNs;
        for (int move = 0; move < 2; ++move) {
            const float finger = 12.0f * std::sin(0.078f * static_cast<float>(frame) + static_cast<float>(move));
            log.record(toNs - frameNs + move * 8 * kMs, 8 * kMs, finger, 0.6f * finger);
        }
        float fingerX, fingerY;
        log.landedBetween(delayS, toNs - frameNs, toNs, &fingerX, &fingerY);
        SceneShift shift;
        shift.fromNs = toNs - frameNs;
        shift.toNs = toNs;
        shift.dx = -gain * fingerX + static_cast<float>(random.gaussian(noisePx));
        shift.dy = (invertY ? gain : -gain) * fingerY + static_cast<float>(random.gaussian(noisePx));
        estimator.addSample(log, shift);
    }
}

}  // namespace

/// Feeds the motion a scene that slides `gain` times the finger's move, `delayS` after it, for
/// `frames` frames of 16 ms, continuing the clock from `nowNs` and the finger's sweep from
/// `frame`. The finger sweeps back and forth, like a controller closing on a target.
void feedGain(CameraMotion& motion, float gain, float delayS, int frames, int64_t& nowNs, int& frame,
              testing::Random& random) {
    FingerLog truth;   // what really lands, for the true delay
    for (int i = 0; i < frames; ++i, ++frame) {
        const int64_t toNs = nowNs + 16 * kMs;
        const float finger = 10.0f * std::sin(0.1f * static_cast<float>(frame));
        motion.recordFinger(toNs - 16 * kMs, 8 * kMs, finger, finger * 0.5f);
        truth.record(toNs - 16 * kMs, 8 * kMs, finger, finger * 0.5f);
        float fingerX, fingerY;
        truth.landedBetween(delayS, toNs - 16 * kMs, toNs, &fingerX, &fingerY);
        motion.addMeasurement(toNs - 16 * kMs, toNs, -gain * fingerX + static_cast<float>(random.gaussian(0.5)),
                              -gain * fingerY + static_cast<float>(random.gaussian(0.5)), 1.0f);
        nowNs = toNs;
    }
}

TEST(camera_motion_keeps_a_scoped_gain_apart_from_the_hipfire_one) {
    CameraMotion motion;
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, true);
    testing::Random random(21);
    int64_t nowNs = 0;
    int frame = 0;

    // Hipfire first: the camera answers with a gain of 2.0.
    feedGain(motion, 2.0f, 0.05f, 180, nowNs, frame, random);
    CHECK(motion.hasLearned());
    CHECK(!motion.isScoped());
    CHECK_NEAR(motion.response().gainX, 2.0, 0.3);
    CHECK_NEAR(motion.response().gainY, 2.0, 0.3);
    CHECK(motion.confidence() > 0.5f);

    // Scoping in: the scoped state starts from the prior, not from the hipfire gain.
    motion.setScoped(true);
    CHECK(motion.isScoped());
    CHECK_NEAR(motion.response().gainX, 1.5, 1e-6);
    CHECK_NEAR(motion.response().gainY, 1.5, 1e-6);

    // While scoped the camera answers with a gain of 0.75: that is learned apart.
    feedGain(motion, 0.75f, 0.05f, 180, nowNs, frame, random);
    CHECK_NEAR(motion.response().gainX, 0.75, 0.2);
    CHECK_NEAR(motion.response().gainY, 0.75, 0.2);
    CHECK(motion.confidence() > 0.5f);

    // Scoping out: the hipfire gain is still what it was, not corrupted by the scoped samples.
    motion.setScoped(false);
    CHECK(!motion.isScoped());
    CHECK_NEAR(motion.response().gainX, 2.0, 0.3);
    CHECK_NEAR(motion.response().gainY, 2.0, 0.3);

    // Scoping in again: the scoped gain is there at once, with no samples fed since the switch.
    motion.setScoped(true);
    CHECK_NEAR(motion.response().gainX, 0.75, 0.2);
    CHECK_NEAR(motion.response().gainY, 0.75, 0.2);

    const CameraMotion::LearnedResponses learned = motion.learnedResponses();
    CHECK_NEAR(learned.hipfire.gainX, 2.0, 0.3);
    CHECK(learned.hipfireConfidence > 0.5f);
    CHECK_NEAR(learned.scoped.gainX, 0.75, 0.2);
    CHECK(learned.scopedConfidence > 0.5f);
}

TEST(camera_motion_scope_probe_and_button_are_ored) {
    // The phone report: a placed scope button switched the picture probe off entirely, so a
    // player who placed it and never tapped it kept the hipfire gain — and the hipfire recoil
    // rate — through a scope. The button is an override now: either source alone scopes in,
    // and neither one going off clears the other.
    CameraMotion motion;
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, true);
    CHECK(!motion.isScoped());

    // The picture probe alone scopes in; an untapped button must not clear it.
    motion.setScoped(true);
    CHECK(motion.isScoped());
    motion.setScopedByButton(false);
    CHECK(motion.isScoped());
    motion.setScoped(false);
    CHECK(!motion.isScoped());

    // The button alone scopes in — a red dot the picture never recognises — and the probe
    // saying "no ring" must not clear it.
    motion.setScopedByButton(true);
    CHECK(motion.isScoped());
    motion.setScoped(false);
    CHECK(motion.isScoped());
    motion.setScopedByButton(false);
    CHECK(!motion.isScoped());

    // Both on: either one going off leaves it scoped; both off leaves it hipfire.
    motion.setScoped(true);
    motion.setScopedByButton(true);
    CHECK(motion.isScoped());
    motion.setScoped(false);
    CHECK(motion.isScoped());
    motion.setScopedByButton(true);
    CHECK(motion.isScoped());
    motion.setScopedByButton(false);
    motion.setScoped(false);
    CHECK(!motion.isScoped());
}

TEST(camera_motion_seeds_both_states_from_an_earlier_run) {
    CameraMotion motion;
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, true);
    motion.seed({5.0f, 4.0f, 0.07f, false}, 0.8f);
    motion.seedScoped({2.0f, 2.5f, 0.06f, false}, 0.7f);
    CHECK(motion.hasLearned());
    CHECK(!motion.isScoped());
    CHECK_NEAR(motion.response().gainX, 5.0, 1e-6);
    CHECK_NEAR(motion.response().gainY, 4.0, 1e-6);
    CHECK_NEAR(motion.response().delayS, 0.07, 1e-6);
    motion.setScoped(true);
    CHECK_NEAR(motion.response().gainX, 2.0, 1e-6);
    CHECK_NEAR(motion.response().gainY, 2.5, 1e-6);
    CHECK_NEAR(motion.response().delayS, 0.06, 1e-6);
    // Seeded figures are only a starting point in both states: however sure the earlier run
    // was, this one has not seen the camera yet.
    const CameraMotion::LearnedResponses learned = motion.learnedResponses();
    CHECK(learned.hipfireConfidence <= 0.36f && learned.hipfireConfidence > 0.3f);
    CHECK(learned.scopedConfidence <= 0.36f && learned.scopedConfidence > 0.3f);
}

TEST(camera_motion_switching_learning_off_uses_the_prior_for_both_states) {
    CameraMotion motion;
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, true);
    testing::Random random(23);
    int64_t nowNs = 0;
    int frame = 0;
    feedGain(motion, 2.0f, 0.05f, 180, nowNs, frame, random);
    motion.setScoped(true);
    feedGain(motion, 0.75f, 0.05f, 180, nowNs, frame, random);
    CHECK_NEAR(motion.response().gainX, 0.75, 0.2);

    // With learning off the player's own figures are used, in both states.
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, false);
    CHECK_NEAR(motion.response().gainX, 1.5, 1e-6);
    motion.setScoped(false);
    CHECK_NEAR(motion.response().gainX, 1.5, 1e-6);
}

TEST(finger_log_counts_the_share_of_a_move_that_lands_in_the_window) {
    FingerLog log;
    log.record(100 * kMs, 100 * kMs, 10.0f, -20.0f);   // spread over 100 ms, landing 50 ms after it was sent
    log.record(300 * kMs, 0, 5.0f, 5.0f);              // an instant move
    float dx, dy;
    log.landedBetween(0.05f, 0, 1000 * kMs, &dx, &dy);
    CHECK_NEAR(dx, 15.0, 1e-4);
    CHECK_NEAR(dy, -15.0, 1e-4);
    log.landedBetween(0.05f, 200 * kMs, 250 * kMs, &dx, &dy);   // the first move lands from 150 to 250 ms: half is in
    CHECK_NEAR(dx, 5.0, 1e-4);
    CHECK_NEAR(dy, -10.0, 1e-4);
    log.landedBetween(0.0f, 299 * kMs, 300 * kMs, &dx, &dy);    // the instant move is in (from, to]
    CHECK_NEAR(dx, 5.0, 1e-4);
    log.landedBetween(0.0f, 300 * kMs, 400 * kMs, &dx, &dy);
    CHECK_NEAR(dx, 0.0, 1e-4);
    log.landedBetween(0.0f, 500 * kMs, 600 * kMs, &dx, &dy);    // nothing there
    CHECK_NEAR(dx, 0.0, 1e-4);
    log.clear();
    CHECK(log.empty());
}

TEST(finger_log_keeps_only_a_bounded_history) {
    FingerLog log;
    for (int i = 0; i < 1000; ++i) {
        log.record(i * kMs, kMs, 1.0f, 0.0f);
    }
    float dx, dy;
    log.landedBetween(0.0f, 0, 2000 * kMs, &dx, &dy);
    CHECK(dx <= 256.5f && dx >= 255.5f);   // only the newest 256 entries remain
}

TEST(measured_motion_adds_up_the_slides_inside_a_window) {
    MeasuredMotion motion;
    motion.add(0, 100 * kMs, 10.0f, 0.0f);
    motion.add(100 * kMs, 200 * kMs, -4.0f, 8.0f);
    float dx, dy;
    motion.shiftBetween(50 * kMs, 150 * kMs, &dx, &dy);   // half of each
    CHECK_NEAR(dx, 3.0, 1e-4);
    CHECK_NEAR(dy, 4.0, 1e-4);
    motion.shiftBetween(0, 1000 * kMs, &dx, &dy);         // time past the newest entry adds nothing
    CHECK_NEAR(dx, 6.0, 1e-4);
    CHECK(motion.latestNs() == 200 * kMs);
}

TEST(camera_motion_answers_from_measurements_then_from_the_response) {
    CameraMotion motion;
    motion.setPrior({2.0f, 2.0f, 0.05f, false}, false);
    // A move of 10 px sent at 100 ms lands at 150 ms and slides the scene 20 px to the left.
    motion.recordFinger(100 * kMs, 0, 10.0f, 0.0f);
    float dx, dy;
    motion.shiftBetween(0, 400 * kMs, &dx, &dy);
    CHECK_NEAR(dx, -20.0, 1e-3);

    // Frames were captured up to 200 ms and saw a slide of -17 px: that replaces the prediction
    // for the time they cover, and the prediction still answers for time after them.
    motion.addMeasurement(0, 200 * kMs, -17.0f, 0.0f, 1.0f);
    motion.recordFinger(250 * kMs, 0, 5.0f, 0.0f);   // lands at 300 ms, after the newest frame
    motion.shiftBetween(0, 400 * kMs, &dx, &dy);
    CHECK_NEAR(dx, -17.0 - 10.0, 1e-3);
    motion.shiftBetween(0, 200 * kMs, &dx, &dy);
    CHECK_NEAR(dx, -17.0, 1e-3);
}

TEST(camera_motion_counts_a_slide_once_when_a_frame_time_steps_back) {
    // After a stall one frame is stamped with the time it arrived and the next with its own, earlier time, so a slide
    // can start before the one before it ends. Over the time the two share, only the first one counts.
    CameraMotion motion;
    motion.addMeasurement(0, 100 * kMs, 10.0f, 0.0f, 1.0f);
    motion.addMeasurement(60 * kMs, 160 * kMs, 6.0f, 0.0f, 1.0f);
    float dx, dy;
    motion.shiftBetween(60 * kMs, 100 * kMs, &dx, &dy);
    CHECK_NEAR(dx, 4.0, 1e-3);
    motion.shiftBetween(0, 160 * kMs, &dx, &dy);
    CHECK_NEAR(dx, 16.0, 1e-3);
}

TEST(camera_motion_fills_a_poor_measurement_from_the_response) {
    CameraMotion motion;
    motion.setPrior({2.0f, 2.0f, 0.0f, false}, false);
    motion.recordFinger(50 * kMs, 0, 10.0f, 0.0f);
    motion.addMeasurement(0, 100 * kMs, 99.0f, 99.0f, 0.1f);   // too poor to believe
    float dx, dy;
    motion.shiftBetween(0, 100 * kMs, &dx, &dy);
    CHECK_NEAR(dx, -20.0, 1e-3);
    CHECK_NEAR(dy, 0.0, 1e-3);
}

TEST(camera_motion_reports_the_finger_travel_no_frame_shows_yet) {
    CameraMotion motion;
    motion.setPrior({1.0f, 1.0f, 0.05f, false}, false);
    motion.recordFinger(100 * kMs, 0, 6.0f, 8.0f);
    float dx, dy;
    motion.unseenFinger(&dx, &dy);
    CHECK_NEAR(dx, 6.0, 1e-4);
    CHECK_NEAR(dy, 8.0, 1e-4);
    motion.addMeasurement(0, 200 * kMs, 0.0f, 0.0f, 1.0f);   // a frame after the move has landed
    motion.unseenFinger(&dx, &dy);
    CHECK_NEAR(dx, 0.0, 1e-4);
    CHECK_NEAR(dy, 0.0, 1e-4);
}

TEST(response_estimator_finds_the_gain_and_the_delay) {
    const float gains[] = {0.5f, 1.5f, 4.0f, 9.0f};
    const float delays[] = {0.02f, 0.05f, 0.09f};
    for (const float gain : gains) {
        for (const float delay : delays) {
            ResponseEstimator estimator;
            FingerLog log;
            testing::Random random(7);
            feedEstimator(estimator, log, gain, delay, false, 4, random, 0.7f);
            const ResponseEstimator::Estimate estimate = estimator.estimate();
            CHECK(estimate.valid);
            CHECK(estimate.hasGainX && estimate.hasGainY);
            CHECK_NEAR(estimate.gainX, gain, 0.06 * gain + 0.05);
            CHECK_NEAR(estimate.gainY, gain, 0.06 * gain + 0.05);
            CHECK_NEAR(estimate.delayS, delay, 0.012);
            CHECK(estimate.confidence > 0.6f);
        }
    }
}

TEST(response_estimator_reads_a_flipped_vertical_axis) {
    ResponseEstimator estimator;
    estimator.setInvertY(true);
    FingerLog log;
    testing::Random random(3);
    feedEstimator(estimator, log, 3.0f, 0.05f, true, 3, random, 0.5f);
    const ResponseEstimator::Estimate estimate = estimator.estimate();
    CHECK(estimate.valid);
    CHECK_NEAR(estimate.gainY, 3.0, 0.3);
}

TEST(response_estimator_learns_nothing_from_a_quiet_finger) {
    ResponseEstimator estimator;
    FingerLog log;   // the finger never moved
    for (int frame = 1; frame <= 200; ++frame) {
        SceneShift shift;
        shift.fromNs = (frame - 1) * 16 * kMs;
        shift.toNs = frame * 16 * kMs;
        shift.dx = 30.0f;   // the player is looking around by themselves
        estimator.addSample(log, shift);
    }
    CHECK(!estimator.estimate().valid);
    CHECK(estimator.sampleCount() == 0);
}

TEST(response_estimator_is_not_fooled_by_slides_the_finger_did_not_cause) {
    // The finger moves as before, but the scene slides by something else entirely.
    ResponseEstimator estimator;
    FingerLog log;
    testing::Random random(5);
    const int64_t frameNs = 16 * kMs;
    for (int frame = 1; frame <= 240; ++frame) {
        const int64_t toNs = frame * frameNs;
        log.record(toNs - frameNs, 8 * kMs, 10.0f * std::sin(0.2f * static_cast<float>(frame)), 0.0f);
        SceneShift shift;
        shift.fromNs = toNs - frameNs;
        shift.toNs = toNs;
        shift.dx = static_cast<float>(random.gaussian(15.0));   // unrelated slides
        estimator.addSample(log, shift);
    }
    const ResponseEstimator::Estimate estimate = estimator.estimate();
    CHECK(!estimate.valid || estimate.confidence < 0.3f);
}

TEST(camera_motion_adopts_the_measured_response_and_keeps_it) {
    CameraMotion motion;
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, true);
    CHECK(!motion.hasLearned());
    CHECK_NEAR(motion.response().gainX, 1.5, 1e-6);

    testing::Random random(11);
    FingerLog truth;   // what really lands, for the true delay
    const int64_t frameNs = 16 * kMs;
    const float trueGain = 6.0f;
    const float trueDelay = 0.06f;
    for (int frame = 1; frame <= 180; ++frame) {
        const int64_t toNs = frame * frameNs;
        const float finger = 10.0f * std::sin(0.1f * static_cast<float>(frame));
        motion.recordFinger(toNs - frameNs, 8 * kMs, finger, finger * 0.5f);
        truth.record(toNs - frameNs, 8 * kMs, finger, finger * 0.5f);
        float fingerX, fingerY;
        truth.landedBetween(trueDelay, toNs - frameNs, toNs, &fingerX, &fingerY);
        motion.addMeasurement(toNs - frameNs, toNs, -trueGain * fingerX + static_cast<float>(random.gaussian(0.5)),
                              -trueGain * fingerY + static_cast<float>(random.gaussian(0.5)), 1.0f);
    }
    CHECK(motion.hasLearned());
    CHECK_NEAR(motion.response().gainX, trueGain, 0.8);
    CHECK_NEAR(motion.response().gainY, trueGain, 0.8);
    CHECK_NEAR(motion.response().delayS, trueDelay, 0.015);
    CHECK(motion.confidence() > 0.6f);

    // The player's own figures no longer override what was measured.
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, true);
    CHECK_NEAR(motion.response().gainX, trueGain, 0.8);
    // Switching the learning off goes back to them.
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, false);
    CHECK_NEAR(motion.response().gainX, 1.5, 1e-6);
}

TEST(camera_motion_starts_from_an_earlier_run_without_trusting_it) {
    CameraMotion motion;
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, true);
    motion.seed({5.0f, 4.0f, 0.07f, false}, 0.8f);
    CHECK(motion.hasLearned());
    CHECK_NEAR(motion.response().gainX, 5.0, 1e-6);
    CHECK_NEAR(motion.response().delayS, 0.07, 1e-6);
    // The figures are only a starting point: however sure the earlier run was, this one has not
    // seen the camera yet, so they are trusted no more than a guess.
    CHECK(motion.confidence() <= 0.36f);
    CHECK(motion.confidence() > 0.3f);
}

TEST(camera_motion_carries_the_players_turn_on_past_the_newest_frame) {
    // The player turns the camera at 600 px/s and every frame sees it: the scene slides left 600 px a
    // second. A box found in a frame is drawn a tenth of a second after it, so the slide between the
    // newest frame and that moment must be answered with the turn carried on, not with nothing.
    CameraMotion motion;
    motion.setPrior({2.0f, 2.0f, 0.05f, false}, false);   // the assist never moves here
    for (int frame = 1; frame <= 30; ++frame) {
        motion.addMeasurement((frame - 1) * 33 * kMs, frame * 33 * kMs, -19.8f, 0.0f, 1.0f);
    }
    const int64_t newestNs = 30 * 33 * kMs;
    float dx, dy;
    motion.shiftBetween(newestNs - 330 * kMs, newestNs, &dx, &dy);   // time that was seen is answered as measured
    CHECK_NEAR(dx, -198.0, 0.5);
    motion.shiftBetween(newestNs, newestNs + 100 * kMs, &dx, &dy);
    CHECK(dx < -30.0f);    // most of the 60 px the turn goes on to cover
    CHECK(dx > -60.0f);    // but not more than it would: the turn is only believed to carry on, fading out
    CHECK_NEAR(dy, 0.0, 1e-4);
    // Further out it adds less and less: a turn does not go on for ever.
    float later;
    motion.shiftBetween(newestNs + 100 * kMs, newestNs + 1000 * kMs, &later, &dy);
    CHECK(later > -0.0f - 100.0f);
    CHECK(later < -10.0f);
}

TEST(camera_motion_does_not_carry_on_a_turn_it_did_not_see) {
    // Frames whose pictures could not be compared give no rate to go by, and a camera that was still stays still.
    CameraMotion blind;
    blind.setPrior({2.0f, 2.0f, 0.05f, false}, false);
    for (int frame = 1; frame <= 30; ++frame) {
        blind.addMeasurement((frame - 1) * 33 * kMs, frame * 33 * kMs, -19.8f, 0.0f, 0.1f);   // too poor to use
    }
    float dx, dy;
    blind.shiftBetween(30 * 33 * kMs, 30 * 33 * kMs + 100 * kMs, &dx, &dy);
    CHECK_NEAR(dx, 0.0, 1e-4);

    CameraMotion still;
    still.setPrior({2.0f, 2.0f, 0.05f, false}, false);
    for (int frame = 1; frame <= 30; ++frame) {
        still.addMeasurement((frame - 1) * 33 * kMs, frame * 33 * kMs, 0.0f, 0.0f, 1.0f);
    }
    still.shiftBetween(30 * 33 * kMs, 30 * 33 * kMs + 100 * kMs, &dx, &dy);
    CHECK_NEAR(dx, 0.0, 1e-4);
    CHECK_NEAR(dy, 0.0, 1e-4);
}

TEST(camera_motion_does_not_count_the_assists_own_slide_as_the_players_turn) {
    // The assist's finger moves 10 px a frame at a gain of 2, so the scene slides 20 px a frame, and
    // the frames see exactly that. The slide is already answered from the finger's moves; reading it
    // as the player's own turn as well would count it twice.
    CameraMotion motion;
    motion.setPrior({2.0f, 2.0f, 0.0f, false}, false);
    for (int frame = 1; frame <= 30; ++frame) {
        const int64_t fromNs = (frame - 1) * 33 * kMs;
        const int64_t toNs = frame * 33 * kMs;
        motion.recordFinger(fromNs, 33 * kMs, 10.0f, 0.0f);   // the finger moved through the whole of this frame
        motion.addMeasurement(fromNs, toNs, -20.0f, 0.0f, 1.0f);
    }
    float dx, dy;
    motion.shiftBetween(30 * 33 * kMs, 30 * 33 * kMs + 100 * kMs, &dx, &dy);
    CHECK_NEAR(dx, 0.0, 0.5);   // nothing more is coming: the finger stopped
}

/// Feeds the motion `samples` samples `periodMs` apart, the scene sliding `gain` times the
/// finger's move, `delayS` after it, continuing the clock from `nowNs`. The finger alternates
/// direction every sample, the way a controller closing on a strafing target does, so the step
/// detector's both-directions rule is exercised. The direction follows the sample's place in
/// time, so it continues across calls, and the size is drawn fresh per sample: a perfectly
/// regular finger at this spacing makes the delay unidentifiable — the travel is an exact scaled
/// copy at every delay, so the fit's delay is a rounding lottery and its gain lands anywhere —
/// while a real finger never moves that regularly, not even in size from one sample to the next.
void feedGainSparse(CameraMotion& motion, float gain, float delayS, int samples, int periodMs, int64_t& nowNs,
                    testing::Random& random) {
    FingerLog truth;   // what really lands, for the true delay
    for (int i = 0; i < samples; ++i) {
        const int64_t toNs = nowNs + periodMs * kMs;
        const int64_t n = toNs / (periodMs * kMs);
        const float size = 6.0f + 8.0f * static_cast<float>(random.uniform());
        const float finger = (n % 2 == 0 ? size : -size);
        motion.recordFinger(toNs - periodMs * kMs, (periodMs / 2) * kMs, finger, finger * 0.5f);
        truth.record(toNs - periodMs * kMs, (periodMs / 2) * kMs, finger, finger * 0.5f);
        float fingerX, fingerY;
        truth.landedBetween(delayS, toNs - periodMs * kMs, toNs, &fingerX, &fingerY);
        motion.addMeasurement(toNs - periodMs * kMs, toNs, -gain * fingerX + static_cast<float>(random.gaussian(0.5)),
                              -gain * fingerY + static_cast<float>(random.gaussian(0.5)), 1.0f);
        nowNs = toNs;
    }
}

/// Feeds the estimator samples at 16 ms spacing with a finger that moves about `fingerX` pixels
/// per frame, the scene sliding `gain` times the finger's move, `delayS` after it. `alternate`
/// swings the finger back and forth every frame instead of pushing it one way. `truth` is the
/// caller's log of what really landed, kept across calls: a slide is caused by the finger that
/// landed in the window, which is a few frames old, so a fresh log per call would make the slide
/// noise. The size varies a little, the way a real finger does.
void feedEstimatorSteady(ResponseEstimator& estimator, FingerLog& log, FingerLog& truth, float gain, float delayS,
                         float fingerX, int frames, bool alternate, int64_t& nowNs, testing::Random& random) {
    for (int i = 0; i < frames; ++i) {
        const int64_t toNs = nowNs + 16 * kMs;
        const int64_t n = toNs / (16 * kMs);
        const float size = fingerX * (1.0f + 0.4f * std::sin(0.63f * static_cast<float>(n)));
        const float finger = alternate && (n % 2 != 0) ? -size : size;
        log.record(toNs - 16 * kMs, 8 * kMs, finger, finger * 0.5f);
        truth.record(toNs - 16 * kMs, 8 * kMs, finger, finger * 0.5f);
        float fx, fy;
        truth.landedBetween(delayS, toNs - 16 * kMs, toNs, &fx, &fy);
        SceneShift shift;
        shift.fromNs = toNs - 16 * kMs;
        shift.toNs = toNs;
        shift.dx = -gain * fx + static_cast<float>(random.gaussian(0.5));
        shift.dy = -gain * fy + static_cast<float>(random.gaussian(0.5));
        estimator.addSample(log, shift);
        nowNs = toNs;
    }
}

/// Feeds the motion `frames` frames 16 ms apart, the scene sliding `gain` times the finger's
/// move, `delayS` after it, continuing the clock from `nowNs`. The finger alternates direction
/// every frame with a fresh size, so the step detector's both-directions rule is exercised and
/// the delay stays identifiable from few samples. `truth` is the caller's log of what really
/// landed, kept across calls, because a slide is caused by the finger that landed in the
/// window, a few frames old.
void feedGainDense(CameraMotion& motion, FingerLog& truth, float gain, float delayS, int frames, int64_t& nowNs,
                   testing::Random& random) {
    for (int i = 0; i < frames; ++i) {
        const int64_t toNs = nowNs + 16 * kMs;
        const int64_t n = toNs / (16 * kMs);
        const float size = 6.0f + 8.0f * static_cast<float>(random.uniform());
        const float finger = (n % 2 == 0 ? size : -size);
        motion.recordFinger(toNs - 16 * kMs, 8 * kMs, finger, finger * 0.5f);
        truth.record(toNs - 16 * kMs, 8 * kMs, finger, finger * 0.5f);
        float fingerX, fingerY;
        truth.landedBetween(delayS, toNs - 16 * kMs, toNs, &fingerX, &fingerY);
        motion.addMeasurement(toNs - 16 * kMs, toNs, -gain * fingerX + static_cast<float>(random.gaussian(0.5)),
                              -gain * fingerY + static_cast<float>(random.gaussian(0.5)), 1.0f);
        nowNs = toNs;
    }
}

TEST(response_estimator_declares_a_gain_step_after_three_same_direction_misfits) {
    ResponseEstimator estimator;
    FingerLog log;
    FingerLog truth;
    testing::Random random(41);
    int64_t nowNs = 0;
    // Learn a gain of 2.0 with the finger swinging back and forth.
    feedEstimatorSteady(estimator, log, truth, 2.0f, 0.05f, 10.0f, 240, true, nowNs, random);
    CHECK(estimator.estimate().valid);
    CHECK_NEAR(estimator.estimate().gainX, 2.0, 0.15);
    CHECK(!estimator.stepSuspected());

    // The gain steps to 0.75. One misfitting sample is a turn until proven otherwise, and two
    // are not yet a step; the third, misfitting the same way, declares it. The finger having
    // moved both ways is no longer required: the finger only moves both ways across a strafe
    // reversal (~500 ms), so waiting for it delayed detection past the point where the step
    // could be caught at all. The same-direction rule and the changes fit's vetoes are the
    // turn guards now.
    feedEstimatorSteady(estimator, log, truth, 0.75f, 0.05f, 10.0f, 1, true, nowNs, random);
    CHECK(!estimator.stepSuspected());
    feedEstimatorSteady(estimator, log, truth, 0.75f, 0.05f, 10.0f, 1, true, nowNs, random);
    CHECK(!estimator.stepSuspected());
    feedEstimatorSteady(estimator, log, truth, 0.75f, 0.05f, 10.0f, 1, true, nowNs, random);
    CHECK(estimator.stepSuspected());
}

TEST(response_estimator_declares_a_step_when_the_finger_only_moved_one_way) {
    ResponseEstimator estimator;
    FingerLog log;
    FingerLog truth;
    testing::Random random(43);
    int64_t nowNs = 0;
    feedEstimatorSteady(estimator, log, truth, 2.0f, 0.05f, 10.0f, 240, false, nowNs, random);
    CHECK(estimator.estimate().valid);
    // The gain steps to 0.75 with the finger only ever pushing one way. That used to be read
    // as a turn (a turn's error looks exactly like this), so no number of one-way misfits
    // declared a step — but a real step with a one-way finger was then missed entirely, and
    // the finger only moves both ways across a reversal. The turn guard is the changes fit's
    // vetoes now, not the finger's direction, so three same-direction misfits declare the
    // step even one-way. The turn-heavy follow bench is the control that the vetoes hold.
    feedEstimatorSteady(estimator, log, truth, 0.75f, 0.05f, 10.0f, 40, false, nowNs, random);
    CHECK(estimator.stepSuspected());
}

TEST(camera_motion_detects_a_gain_step_and_relearns_it) {
    CameraMotion motion;
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, true);
    testing::Random random(31);
    int64_t nowNs = 0;
    // Five seconds at 8 detections a second, learning a gain of 2.0.
    feedGainSparse(motion, 2.0f, 0.05f, 40, 125, nowNs, random);
    CHECK(motion.hasLearned());
    CHECK_NEAR(motion.response().gainX, 2.0, 0.2);
    CHECK(motion.confidence() > 0.5f);
    CHECK(motion.gainStepResets() == 0);

    // The gain steps down to 0.75 with no scoping and no warning: declared within four
    // samples, and re-learned to within 10% within a dozen more. The gain travels at the
    // stepped adopt rate, so the re-learn takes about two seconds at 8 samples a second.
    feedGainSparse(motion, 0.75f, 0.05f, 4, 125, nowNs, random);
    CHECK(motion.gainStepResets() == 1);
    feedGainSparse(motion, 0.75f, 0.05f, 16, 125, nowNs, random);
    CHECK_NEAR(motion.response().gainX, 0.75, 0.075);
    CHECK_NEAR(motion.response().gainY, 0.75, 0.075);
}

TEST(camera_motion_does_not_declare_a_step_on_a_turn_transient) {
    // The player turns the camera at a steady rate while the assist's finger swings back and
    // forth: the slide the finger did not cause makes the implied gain swing both ways, sample
    // to sample, so no run of same-direction misfits ever builds.
    CameraMotion motion;
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, true);
    testing::Random random(33);
    int64_t nowNs = 0;
    feedGainSparse(motion, 2.0f, 0.05f, 40, 125, nowNs, random);
    CHECK_NEAR(motion.response().gainX, 2.0, 0.2);

    FingerLog truth;
    for (int i = 0; i < 24; ++i) {
        const int64_t toNs = nowNs + 125 * kMs;
        const int64_t n = toNs / (125 * kMs);
        const float size = 6.0f + 8.0f * static_cast<float>(random.uniform());
        const float finger = (n % 2 == 0 ? size : -size);
        motion.recordFinger(toNs - 125 * kMs, 62 * kMs, finger, finger * 0.5f);
        truth.record(toNs - 125 * kMs, 62 * kMs, finger, finger * 0.5f);
        float fingerX, fingerY;
        truth.landedBetween(0.05f, toNs - 125 * kMs, toNs, &fingerX, &fingerY);
        // A steady 15 px turn on top of the camera's answer, the same every sample.
        motion.addMeasurement(toNs - 125 * kMs, toNs, -2.0f * fingerX + 15.0f + static_cast<float>(random.gaussian(0.5)),
                              -2.0f * fingerY + 7.5f + static_cast<float>(random.gaussian(0.5)), 1.0f);
        nowNs = toNs;
    }
    CHECK(motion.gainStepResets() == 0);
    CHECK_NEAR(motion.response().gainX, 2.0, 0.3);
}

TEST(camera_motion_does_not_declare_a_step_on_a_quiet_finger) {
    ResponseEstimator estimator;
    FingerLog log;   // the finger never moves
    for (int frame = 1; frame <= 200; ++frame) {
        SceneShift shift;
        shift.fromNs = (frame - 1) * 16 * kMs;
        shift.toNs = frame * 16 * kMs;
        shift.dx = 30.0f;   // the player is looking around by themselves
        estimator.addSample(log, shift);
    }
    CHECK(estimator.sampleCount() == 0);
    CHECK(!estimator.stepSuspected());
}

TEST(camera_motion_does_not_declare_a_step_on_the_first_scope_in) {
    CameraMotion motion;
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, true);
    testing::Random random(35);
    int64_t nowNs = 0;
    int frame = 0;
    feedGain(motion, 2.0f, 0.05f, 180, nowNs, frame, random);
    CHECK_NEAR(motion.response().gainX, 2.0, 0.3);

    // Scoping in for the first time: the scoped state's estimator starts empty, so there is
    // no old statistic to contradict and nothing to declare — the gain is learned the usual way.
    motion.setScoped(true);
    feedGain(motion, 0.75f, 0.05f, 180, nowNs, frame, random);
    CHECK(motion.gainStepResets() == 0);
    CHECK_NEAR(motion.response().gainX, 0.75, 0.2);
}

TEST(camera_motion_cools_the_step_detector_down_after_a_reset) {
    CameraMotion motion;
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, true);
    testing::Random random(37);
    int64_t nowNs = 0;
    FingerLog truth;
    // Learn a gain of 2.0, then step it to 0.75: the first reset fires within four frames.
    feedGainDense(motion, truth, 2.0f, 0.05f, 180, nowNs, random);
    CHECK_NEAR(motion.response().gainX, 2.0, 0.2);
    feedGainDense(motion, truth, 0.75f, 0.05f, 4, nowNs, random);
    CHECK(motion.gainStepResets() == 1);

    // Twelve frames rebuild the estimate at 0.75, a mature fit again — and a step straight
    // back up to 3.0 is then seen, three misfits with the finger both ways, but only a
    // quarter of a second after the reset, so the cooldown holds it back. It stays held back
    // for the rest of the second, however many misfitting samples arrive: at most one reset
    // per second per state.
    feedGainDense(motion, truth, 0.75f, 0.05f, 12, nowNs, random);
    CHECK(motion.gainStepResets() == 1);
    feedGainDense(motion, truth, 3.0f, 0.05f, 3, nowNs, random);
    CHECK(motion.gainStepResets() == 1);
    feedGainDense(motion, truth, 3.0f, 0.05f, 40, nowNs, random);
    CHECK(motion.gainStepResets() == 1);

    // Past the second the detector is live again, and the gain has in any case re-learned on
    // its own at this rate: the cooldown delays a reset, it never strands the gain.
    feedGainDense(motion, truth, 3.0f, 0.05f, 20, nowNs, random);
    CHECK_NEAR(motion.response().gainX, 3.0, 0.3);
}

TEST(camera_motion_leaves_the_inactive_state_alone_on_a_step_reset) {
    CameraMotion motion;
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, true);
    testing::Random random(39);
    int64_t nowNs = 0;
    int frame = 0;
    feedGain(motion, 2.0f, 0.05f, 180, nowNs, frame, random);
    const CameraMotion::LearnedResponses beforeHipfire = motion.learnedResponses();
    CHECK_NEAR(beforeHipfire.hipfire.gainX, 2.0, 0.3);

    motion.setScoped(true);
    feedGain(motion, 0.75f, 0.05f, 180, nowNs, frame, random);
    CHECK_NEAR(motion.response().gainX, 0.75, 0.2);

    // The scoped gain steps down again, to 0.375: the detector fires in the scoped state. The
    // step is fed at 8 samples a second with the finger swinging back and forth, so the mask
    // fills at once instead of waiting out the slow sweep's half period, during which the fit
    // would drift towards the new gain and the misfit would go marginal.
    feedGainSparse(motion, 0.375f, 0.05f, 30, 125, nowNs, random);
    CHECK(motion.gainStepResets() >= 1);
    CHECK_NEAR(motion.response().gainX, 0.375, 0.1);

    // The hipfire state's figures are exactly what they were, and scoping out finds them.
    const CameraMotion::LearnedResponses after = motion.learnedResponses();
    CHECK_NEAR(after.hipfire.gainX, beforeHipfire.hipfire.gainX, 1e-6);
    CHECK_NEAR(after.hipfireConfidence, beforeHipfire.hipfireConfidence, 1e-6);
    motion.setScoped(false);
    CHECK_NEAR(motion.response().gainX, 2.0, 0.3);
}

TEST(camera_motion_keeps_the_travel_cap_usable_through_a_step_reset) {
    CameraMotion motion;
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, true);
    testing::Random random(45);
    int64_t nowNs = 0;
    feedGainSparse(motion, 2.0f, 0.05f, 40, 125, nowNs, random);
    CHECK(motion.confidence() > 0.5f);
    const float before = motion.confidence();

    // Feed samples one at a time until the reset fires, then feed the rebuild: confidence is
    // held at the value it had before the reset while the estimator rebuilds, so the travel
    // cap — (8 + 300 * confidence^3) at full visibility — stays at its pre-reset size while
    // the gain re-learns, instead of collapsing to ~98 px at the reversal just after the
    // reset. (The reset itself pulls confidence down first, and the hold only engages once
    // the rebuilt estimate is valid again, so the dip is brief; what matters is that the cap
    // is back to its pre-reset size once the rebuild has run.)
    for (int i = 0; i < 6 && motion.gainStepResets() == 0; ++i) {
        feedGainSparse(motion, 0.75f, 0.05f, 1, 125, nowNs, random);
    }
    CHECK(motion.gainStepResets() == 1);
    feedGainSparse(motion, 0.75f, 0.05f, 12, 125, nowNs, random);
    CHECK_NEAR(motion.confidence(), before, 0.1f);
    const float cap = 8.0f + 300.0f * motion.confidence() * motion.confidence() * motion.confidence();
    const float capBefore = 8.0f + 300.0f * before * before * before;
    CHECK(cap >= 0.7f * capBefore);
}

TEST(camera_motion_keeps_the_delay_through_a_gain_step_reset) {
    CameraMotion motion;
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, true);
    testing::Random random(47);
    int64_t nowNs = 0;
    int frame = 0;
    feedGain(motion, 2.0f, 0.05f, 180, nowNs, frame, random);
    CHECK_NEAR(motion.response().delayS, 0.05, 0.012);

    // The gain steps to 0.75 with the delay unchanged: the detector fires, and the re-learned
    // delay comes back to within one delay step (8 ms) of the true one.
    feedGain(motion, 0.75f, 0.05f, 180, nowNs, frame, random);
    CHECK(motion.gainStepResets() >= 1);
    CHECK_NEAR(motion.response().gainX, 0.75, 0.2);
    CHECK_NEAR(motion.response().delayS, 0.05, 0.008);
}

TEST(manual_turns_are_tracked_without_teaching_the_scoped_sensitivity) {
    CameraMotion motion;
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, true);
    motion.setScopedByButton(true);
    int64_t nowNs = 100 * kMs;
    int frame = 0;
    testing::Random random(123);
    for (int i = 0; i < 100; ++i) {
        motion.noteManualTurn(nowNs + 16 * kMs);
        feedGain(motion, 4.0f, 0.0f, 1, nowNs, frame, random);
    }
    CHECK(motion.measuredUntilNs() == nowNs);
    CHECK(!motion.hasLearned());
    CHECK_NEAR(motion.response().gainX, 1.5, 1e-6);
    feedGain(motion, 2.0f, 0.05f, 180, nowNs, frame, random);
    CHECK(motion.hasLearned());
    CHECK_NEAR(motion.response().gainX, 2.0, 0.2);
}

TEST(restart_forgets_both_scope_signals_but_keeps_each_calibration) {
    CameraMotion motion;
    motion.seed({1.5f, 1.5f, 0.05f, false}, 0.8f);
    motion.seedScoped({3.0f, 3.0f, 0.08f, false}, 0.8f);
    motion.setScoped(true);
    motion.setScopedByButton(true);
    motion.clear();
    CHECK(!motion.isScoped());
    motion.setScopedByButton(false);
    CHECK(!motion.isScoped());
    motion.setScoped(false);
    CHECK_NEAR(motion.response().gainX, 1.5, 1e-6);
    motion.setScoped(true);
    CHECK_NEAR(motion.response().gainX, 3.0, 1e-6);
}

TEST(changing_sights_replaces_scoped_history_and_keeps_hipfire) {
    CameraMotion motion;
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, true);
    motion.seed({2.5f, 2.0f, 0.06f, false}, 0.75f);
    motion.setScopedByButton(true);
    int64_t now = 1000 * kMs;
    int frame = 0;
    testing::Random random(123);
    feedGain(motion, 4.0f, 0.05f, 300, now, frame, random);
    const auto first = motion.learnedResponses();
    CHECK(first.scopedConfidence > 0.0f);
    CHECK(first.scoped.gainX > 3.0f);

    // Old frames may arrive late. No observation before the switch can teach the new sight.
    motion.replaceScoped({}, 0.0f, now + 1600 * kMs);
    CHECK(motion.isScoped());
    feedGain(motion, 4.0f, 0.05f, 100, now, frame, random);
    CHECK(motion.learnedResponses().scopedConfidence == 0.0f);
    CHECK_NEAR(motion.response().gainX, 1.5, 1e-6);
    feedGain(motion, 0.8f, 0.05f, 300, now, frame, random);
    CHECK_NEAR(motion.response().gainX, 0.8, 0.12);
    motion.replaceScoped(first.scoped, first.scopedConfidence, now);
    CHECK_NEAR(motion.response().gainX, first.scoped.gainX, 1e-6);
    motion.setScopedByButton(false);
    CHECK_NEAR(motion.response().gainX, 2.5, 1e-6);
}

TEST(sight_selection_respects_manual_camera_calibration) {
    CameraMotion motion;
    motion.setPrior({2.0f, 2.0f, 0.07f, true}, false);
    motion.replaceScoped({1.0f, 1.0f, 0.03f, false}, 0.8f, 1000 * kMs);
    motion.setScoped(true);
    CHECK_NEAR(motion.response().gainX, 2.0, 1e-6);
    CHECK_NEAR(motion.response().delayS, 0.07, 1e-6);
    CHECK(motion.response().invertY);
    CHECK(!motion.hasLearned());
}
