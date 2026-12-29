#include "camera_motion.h"

#include <algorithm>
#include <cmath>

namespace aimbuddy {

namespace {

/// Trust in the player's own figures before the camera has been measured, and when they were set by hand.
constexpr float kPriorConfidence = 0.35f;
constexpr float kManualConfidence = 0.9f;

/// How often the estimate is looked at while measurements arrive.
constexpr int64_t kEstimateEveryNs = 50'000'000;

/// Measurements below this quality are replaced by what the response predicts.
constexpr float kMinMeasurementQuality = 0.35f;

/// A first measurement this sure of itself replaces the prior at once; later ones move it in steps.
constexpr float kJumpConfidence = 0.5f;

/// Largest factor by which one look at the estimate moves a gain, and largest move of the delay.
constexpr float kMaxGainStep = 1.35f;
constexpr float kMaxDelayStepS = 0.012f;

/// The scene has answered the finger when it slid at least this share of the finger's net travel
/// (games slide it by far more than this), judged only once the finger has moved this far and
/// frames covering nearly all of the time could be compared: a stretch in which the picture could
/// not be read (a busy scene, a fast turn) hides slides, and the net slide would then fall short.
constexpr float kAnswerMinShare = 0.15f;
constexpr float kAnswerMinFingerPx = 30.0f;
constexpr float kAnswerMinCoverage = 0.85f;

/// The stretch of time over which it is judged how much of the camera's movement could be watched.
constexpr int64_t kBlindnessWindowNs = 1'000'000'000;
constexpr int64_t kBlindnessMinNs = 300'000'000;

/// A time later than any move can land, for "everything from here on".
constexpr int64_t kForeverNs = INT64_MAX / 4;

/// Limits for the figures in use.
constexpr float kMinGain = 0.15f;
constexpr float kMaxGain = 40.0f;
constexpr float kMaxDelayS = 0.2f;

/// How far a new confidence reading pulls the stored one.
constexpr float kConfidencePull = 0.3f;

/// A declared gain step forgets this share of the active state's estimator statistics: the old
/// sums still count for something, so a false alarm costs a damped estimate rather than an
/// empty one, but little enough that a few new samples outweigh them. Zero forgets everything:
/// the estimate then re-learns from the new samples alone, which is what makes a step settle
/// fast — the faded sums of a soft forget hold the fit back for many samples after the step,
/// and the delay, which a gain step does not change, is re-found from the new samples in a few
/// looks because its contrast is sharp. The confidence floor (see CameraMotion) is what keeps
/// a false alarm cheap, not a damped estimate.
constexpr double kStepForgetFactor = 0.0;

/// At most one step reset per state in this long: after a reset the first rebuilt estimates are
/// noisy, and without a cooldown they could declare another step straight away.
constexpr int64_t kStepCooldownNs = 1'000'000'000;

/// Samples the estimator must rebuild after a step reset before its confidence is trusted
/// again on its own: the same four the estimator needs before an estimate can be fully trusted,
/// plus the looks the aim needs to get through the reversal just after the reset — the
/// confidence hold (see adopt) must last until the gain has settled, not just until the fit
/// has four samples.
constexpr int kStepRebuildSamples = 12;

/// How far confidence is pulled down by a step reset, and the floor it is held at while the
/// estimator rebuilds: the travel cap is (8 + 300 * confidence^3) at full visibility, so 0.55
/// keeps about 58 px of travel in flight through a reset instead of collapsing to 8 px.
constexpr float kStepConfidenceKeep = 0.7f;
constexpr float kStepConfidenceFloor = 0.55f;

/// The player's own turn is carried on past the newest frame at the rate it had over the last stretch
/// of whole frames reaching back this far (but no longer than the second value, when frames are
/// rare), fading with this time constant, and only when frames covering this share of the stretch
/// could be compared. Not all of it is kept, so a turn that stops costs little, and a rate below
/// the dead zone is the response being a little off, not the player turning, so it counts for nothing.
/// While the assist's own finger moves (more than the last value, in pixels, in that stretch) none of
/// it is done: how much of the slide was the assist's depends on a response that may be far off, and
/// reading its mistake as the player's turn would count the assist's slide twice.
constexpr int64_t kMomentumWindowNs = 80'000'000;
constexpr int64_t kMomentumMaxSpanNs = 200'000'000;
constexpr float kMomentumMinCoverage = 0.7f;
constexpr float kMomentumFadeS = 0.20f;
constexpr float kMomentumKept = 0.9f;
constexpr float kMomentumDeadZonePxS = 40.0f;
constexpr float kMaxMomentumPxS = 4000.0f;
constexpr float kMomentumAssistFingerPx = 1.0f;

/// A rate with the dead zone taken off it, keeping its sign.
float beyondDeadZone(float rate) {
    const float size = std::max(0.0f, std::fabs(rate) - kMomentumDeadZonePxS);
    return std::copysign(std::min(size, kMaxMomentumPxS), rate);
}

/// Moves `current` towards `target` along a ratio scale, by at most `maxFactor` at once.
float stepGain(float current, float target, float rate, float maxFactor) {
    const float logCurrent = std::log(std::max(current, kMinGain));
    const float logTarget = std::log(std::clamp(target, kMinGain, kMaxGain));
    const float wanted = std::exp(logCurrent + rate * (logTarget - logCurrent));
    return std::clamp(wanted, current / maxFactor, current * maxFactor);
}

}  // namespace

void CameraMotion::setPrior(const CameraResponse& prior, bool learn) {
    std::lock_guard<std::mutex> lock(mutex_);
    prior_ = prior;
    for (State& state : states_) {
        state.estimator.setInvertY(prior.invertY);
    }
    if (learn != learn_) {
        for (State& state : states_) {
            state.hasLearned = false;
            state.relearningAfterStep = false;
            state.lastStepNs = 0;
        }
        learn_ = learn;
    }
    for (State& state : states_) {
        if (!learn_ || !state.hasLearned) {
            state.current = prior;
            state.confidence = learn_ ? kPriorConfidence : kManualConfidence;
        } else {
            state.current.invertY = prior.invertY;
        }
    }
}

void CameraMotion::seedState(State& state, const CameraResponse& earlier, float confidence, bool invertY) {
    state.current.gainX = std::clamp(earlier.gainX, kMinGain, kMaxGain);
    state.current.gainY = std::clamp(earlier.gainY, kMinGain, kMaxGain);
    state.current.delayS = std::clamp(earlier.delayS, 0.0f, kMaxDelayS);
    state.current.invertY = invertY;
    // However well an earlier run knew the camera, this run has not seen it yet (the game, its
    // sensitivity or the scene may differ), so the figures start out only as trusted as a guess.
    state.confidence = std::clamp(confidence, 0.0f, kPriorConfidence);
    state.hasLearned = true;
    state.relearningAfterStep = false;
    state.lastStepNs = 0;
}

void CameraMotion::seed(const CameraResponse& earlier, float confidence) {
    std::lock_guard<std::mutex> lock(mutex_);
    seedState(states_[0], earlier, confidence, prior_.invertY);
}

void CameraMotion::seedScoped(const CameraResponse& earlier, float confidence) {
    std::lock_guard<std::mutex> lock(mutex_);
    seedState(states_[1], earlier, confidence, prior_.invertY);
}

void CameraMotion::replaceScoped(const CameraResponse& earlier, float confidence, int64_t nowNs) {
    std::lock_guard<std::mutex> lock(mutex_);
    State& scoped = states_[1];
    const auto resets = scoped.stepResets;
    scoped = State{};
    scoped.stepResets = resets;
    scoped.estimator.setInvertY(prior_.invertY);
    scopedSinceNs_ = nowNs;
    if (learn_ && confidence > 0.0f) {
        seedState(scoped, earlier, confidence, prior_.invertY);
    } else {
        scoped.current = prior_;
        scoped.confidence = learn_ ? kPriorConfidence : kManualConfidence;
    }
}

CameraResponse CameraMotion::response() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return states_[active_].current;
}

float CameraMotion::confidence() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return states_[active_].confidence;
}

uint64_t CameraMotion::gainStepResets() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return states_[0].stepResets + states_[1].stepResets;
}

int64_t CameraMotion::lastGainStepNs() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return lastGainStepNs_;
}

bool CameraMotion::hasLearned() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return states_[0].hasLearned || states_[1].hasLearned;
}

void CameraMotion::setScoped(bool scoped) {
    std::lock_guard<std::mutex> lock(mutex_);
    scopedByProbe_ = scoped;
    active_ = (scopedByProbe_ || scopedByButton_) ? 1 : 0;
}

void CameraMotion::setScopedByButton(bool scoped) {
    std::lock_guard<std::mutex> lock(mutex_);
    scopedByButton_ = scoped;
    active_ = (scopedByProbe_ || scopedByButton_) ? 1 : 0;
}

bool CameraMotion::isScoped() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return active_ == 1;
}

CameraMotion::LearnedResponses CameraMotion::learnedResponses() const {
    std::lock_guard<std::mutex> lock(mutex_);
    LearnedResponses out;
    out.hipfire = states_[0].current;
    // A state that was never measured or seeded only holds the prior: its figures are a guess,
    // not something to keep for next time.
    out.hipfireConfidence = states_[0].hasLearned ? states_[0].confidence : 0.0f;
    out.scoped = states_[1].current;
    out.scopedConfidence = states_[1].hasLearned ? states_[1].confidence : 0.0f;
    return out;
}

void CameraMotion::recordFinger(int64_t sentNs, int64_t spreadNs, float dx, float dy) {
    std::lock_guard<std::mutex> lock(mutex_);
    fingers_.record(sentNs, spreadNs, dx, dy);
}

void CameraMotion::modelShift(int64_t fromNs, int64_t toNs, float* dx, float* dy) const {
    float fingerX = 0.0f;
    float fingerY = 0.0f;
    fingers_.landedBetween(states_[active_].current.delayS, fromNs, toNs, &fingerX, &fingerY);
    states_[active_].current.sceneShift(fingerX, fingerY, dx, dy);
}

void CameraMotion::addMeasurement(int64_t fromNs, int64_t toNs, float dx, float dy, float quality) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (toNs <= fromNs || toNs <= measured_.latestNs()) {
        return;   // out of order or empty: the record only grows forward
    }
    // A slide that starts before the newest entry ends is laid after it: counted over both, it would count twice.
    fromNs = std::max(fromNs, measured_.latestNs());
    const bool usable = quality >= kMinMeasurementQuality && std::isfinite(dx) && std::isfinite(dy);
    if (!usable) {
        // Nothing trustworthy was seen: assume the camera did what the assist's own moves say.
        float predictedX = 0.0f;
        float predictedY = 0.0f;
        modelShift(fromNs, toNs, &predictedX, &predictedY);
        measured_.add(fromNs, toNs, predictedX, predictedY, false);
        return;
    }
    measured_.add(fromNs, toNs, dx, dy);
    // A delayed frame may still include a manual turn even after the thumb lifted.
    if (!learn_ || (active_ == 1 && fromNs < scopedSinceNs_) || fromNs < manualThroughNs_.load(std::memory_order_relaxed)) {
        return;
    }
    // The sample teaches the state in use: hipfire measurements never move the scoped gain,
    // and scoped measurements never move the hipfire one.
    State& state = states_[active_];
    state.estimator.addSample(fingers_, {fromNs, toNs, dx, dy, quality});
    // A gain step the picture detector missed — a red-dot sight, a sensitivity change, a stored
    // gain that was wrong — shows up as consecutive samples misfitting the gain in use. Forget
    // this state's statistics fast so the estimate can re-learn, but never jump the gain itself:
    // it travels to the new value at the stepped adopt rate, as after any re-learn. Only a
    // state that has learned can be contradicted, only the state in use is touched, and at most
    // one reset per second per state, so noisy first estimates cannot re-trigger in a loop.
    if (state.hasLearned && state.estimator.stepSuspected() &&
        (state.lastStepNs == 0 || toNs - state.lastStepNs >= kStepCooldownNs)) {
        state.estimator.forgetFast(kStepForgetFactor);
        // RETUNE E5: the confidence the state held before the reset is saved, so adopt can
        // hold it through the rebuild (see adopt) instead of pulling it down. The brief's
        // pull-down (0.7x, floored at 0.55) throttles the travel cap to ~98 px at the reversal
        // just after the reset, exactly when the aim needs the most travel — and the gain
        // error itself limits the overshoot, because the gain just after a reset is too high
        // (1.42 for a true 0.75), so the controller under-moves rather than over-moves.
        state.confidenceBeforeStep = state.confidence;
        state.confidence = std::max(kStepConfidenceFloor, state.confidence * kStepConfidenceKeep);
        state.lastEstimateNs = 0;   // look at the rebuilt estimate at once
        state.lastStepNs = toNs;
        ++state.stepResets;
        state.relearningAfterStep = true;
        lastGainStepNs_ = toNs;
    }
    if (toNs - state.lastEstimateNs >= kEstimateEveryNs) {
        state.lastEstimateNs = toNs;
        adopt(state.estimator.estimate());
    }
}

void CameraMotion::adopt(const ResponseEstimator::Estimate& estimate) {
    if (!estimate.valid) {
        return;
    }
    State& state = states_[active_];
    // A state that has never learned jumps straight to its first confident estimate — but only
    // the hipfire state, whose first estimate is measured while the aim settles in at the start
    // of a run. The scoped state's first estimate is measured mid-fight, while the finger chases
    // a target at four times the speed and turns often, so the fit is noisy (it once read 2.04
    // for a true gain of 0.75) and jumping to it wholesale over-drives the aim; the scoped gain
    // is stepped towards instead, as a state that has already learned is. Once the scoped gain
    // has been learned, switching back to it needs no jump at all — the value is already there.
    const bool jump = active_ == 0 && !state.hasLearned && estimate.confidence >= kJumpConfidence;
    const float rate = std::clamp(estimate.confidence, 0.25f, 0.7f);
    const float maxFactor = jump ? kMaxGain : kMaxGainStep;
    const float stepRate = jump ? 1.0f : rate;

    // Most games use the same sensitivity both ways, so an axis the finger has not moved along
    // follows the one it has, keeping the ratio the player's own figures have.
    const float priorRatioY = prior_.gainY / std::max(prior_.gainX, kMinGain);
    float targetX = estimate.gainX;
    float targetY = estimate.gainY;
    if (!estimate.hasGainX) {
        targetX = estimate.gainY / std::max(priorRatioY, 0.1f);
    }
    if (!estimate.hasGainY) {
        targetY = estimate.gainX * priorRatioY;
    }
    if (jump || estimate.hasGainX || estimate.hasGainY) {
        state.current.gainX = stepGain(state.current.gainX, targetX, stepRate, maxFactor);
        state.current.gainY = stepGain(state.current.gainY, targetY, stepRate, maxFactor);
    }
    if (estimate.hasDelay) {
        const float wanted = std::clamp(estimate.delayS, 0.0f, kMaxDelayS);
        const float step = std::clamp(stepRate * (wanted - state.current.delayS), -kMaxDelayStepS, kMaxDelayStepS);
        state.current.delayS = jump ? wanted : state.current.delayS + step;
    }
    state.confidence = state.hasLearned ? state.confidence + kConfidencePull * (estimate.confidence - state.confidence)
                                        : estimate.confidence;
    // While the estimator rebuilds after a step reset, confidence is held at the value it had
    // before the reset (see addMeasurement), not pulled down with the young estimate's low
    // confidence: the pull-down would collapse the travel cap to ~98 px at the reversal just
    // after the reset, exactly when the aim needs the most travel. The gain error itself limits
    // the overshoot — the gain just after a reset is too high, so the controller under-moves.
    // Once the rebuild window (see kStepRebuildSamples) has passed, the hold lifts and the
    // usual pull takes over from the held value.
    if (state.relearningAfterStep) {
        state.confidence = state.confidenceBeforeStep;
        if (state.estimator.sampleCount() >= kStepRebuildSamples) {
            state.relearningAfterStep = false;
        }
    }
    state.hasLearned = true;
}

void CameraMotion::unseenFinger(float* dx, float* dy) const {
    std::lock_guard<std::mutex> lock(mutex_);
    // Everything that lands after the newest captured frame, however far ahead.
    fingers_.landedBetween(states_[active_].current.delayS, measured_.latestNs(), kForeverNs, dx, dy);
}

int64_t CameraMotion::measuredUntilNs() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return measured_.latestNs();
}

float CameraMotion::blindness(int64_t nowNs) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return blindnessLocked(nowNs);
}

float CameraMotion::blindnessLocked(int64_t nowNs) const {
    // Judged over the last second, or over what has been watched so far if that is less. With
    // hardly any history nothing can be said, unless frames came and none could be read.
    // The caller must hold mutex_ (see blindness() and playerMomentum()).
    if (measured_.empty()) {
        return 0.0f;
    }
    const int64_t fromNs = std::max(nowNs - kBlindnessWindowNs, measured_.earliestNs());
    float slideX = 0.0f;
    float slideY = 0.0f;
    int64_t coveredNs = 0;
    measured_.seenShiftBetween(fromNs, nowNs, &slideX, &slideY, &coveredNs);
    if (nowNs - fromNs < kBlindnessMinNs) {
        return coveredNs == 0 ? 1.0f : 0.0f;
    }
    return std::clamp(1.0f - static_cast<float>(coveredNs) / static_cast<float>(nowNs - fromNs), 0.0f, 1.0f);
}

CameraMotion::Answer CameraMotion::fingerAnswered(int64_t fromNs, int64_t toNs, float* fingerPx, float* slidePx) const {
    std::lock_guard<std::mutex> lock(mutex_);
    float fingerX = 0.0f;
    float fingerY = 0.0f;
    fingers_.landedBetween(states_[active_].current.delayS, fromNs, toNs, &fingerX, &fingerY);
    float slideX = 0.0f;
    float slideY = 0.0f;
    int64_t coveredNs = 0;
    measured_.seenShiftBetween(fromNs, toNs, &slideX, &slideY, &coveredNs);
    if (fingerPx != nullptr && slidePx != nullptr) {
        const bool alongX = std::fabs(fingerX) >= std::fabs(fingerY);
        *fingerPx = std::fabs(alongX ? fingerX : fingerY);
        *slidePx = std::fabs(alongX ? slideX : slideY);
    }
    if (static_cast<float>(coveredNs) < kAnswerMinCoverage * static_cast<float>(toNs - fromNs)) {
        return Answer::kUnknown;
    }
    // Each axis on its own, so a game that looks the other way up and down makes no difference.
    const bool xMoved = std::fabs(fingerX) >= kAnswerMinFingerPx;
    const bool yMoved = std::fabs(fingerY) >= kAnswerMinFingerPx;
    if (!xMoved && !yMoved) {
        return Answer::kUnknown;
    }
    const bool xAnswered = xMoved && std::fabs(slideX) >= kAnswerMinShare * std::fabs(fingerX);
    const bool yAnswered = yMoved && std::fabs(slideY) >= kAnswerMinShare * std::fabs(fingerY);
    return xAnswered || yAnswered ? Answer::kAnswered : Answer::kIgnored;
}

void CameraMotion::shiftBetween(int64_t fromNs, int64_t toNs, float* dx, float* dy) const {
    std::lock_guard<std::mutex> lock(mutex_);
    float seenX = 0.0f;
    float seenY = 0.0f;
    const int64_t seenUntilNs = measured_.latestNs();
    if (seenUntilNs > fromNs) {
        measured_.shiftBetween(fromNs, std::min(toNs, seenUntilNs), &seenX, &seenY);
    }
    // Past the newest captured frame the assist's own moves are known, and the player's own turn is
    // taken to go on a little. Without that, every box would trail the scene by as far as the
    // camera turns during the age of the frame it was found in, about 100 ms of the player's turning.
    float aheadX = 0.0f;
    float aheadY = 0.0f;
    const int64_t aheadFromNs = std::max(fromNs, seenUntilNs);
    if (toNs > aheadFromNs) {
        modelShift(aheadFromNs, toNs, &aheadX, &aheadY);
        float momentumX = 0.0f;
        float momentumY = 0.0f;
        playerMomentum(seenUntilNs, aheadFromNs, toNs, &momentumX, &momentumY);
        aheadX += momentumX;
        aheadY += momentumY;
    }
    *dx = seenX + aheadX;
    *dy = seenY + aheadY;
}

void CameraMotion::playerMomentum(int64_t seenUntilNs, int64_t fromNs, int64_t toNs, float* dx, float* dy) const {
    *dx = 0.0f;
    *dy = 0.0f;
    if (measured_.empty()) {
        return;
    }
    // Whole frames, so that what the frames saw and what the assist's moves are predicted to have done are of the same stretch of time.
    const int64_t windowFromNs = measured_.entryStartAtOrBefore(seenUntilNs - kMomentumWindowNs);
    const int64_t spanNs = seenUntilNs - windowFromNs;
    if (spanNs <= 0 || spanNs > kMomentumMaxSpanNs) {
        return;   // frames too rare to say how the scene is sliding now
    }
    float slideX = 0.0f;
    float slideY = 0.0f;
    int64_t coveredNs = 0;
    measured_.seenShiftBetween(windowFromNs, seenUntilNs, &slideX, &slideY, &coveredNs);
    if (static_cast<float>(coveredNs) < kMomentumMinCoverage * static_cast<float>(spanNs)) {
        return;   // the picture could not be read for much of that stretch: no rate to go by
    }

    // While the assist's finger is moving, how much of the slide was its own is a guess.
    float fingerX = 0.0f;
    float fingerY = 0.0f;
    fingers_.landedBetween(states_[active_].current.delayS, windowFromNs, seenUntilNs, &fingerX, &fingerY);
    if (std::hypot(fingerX, fingerY) > kMomentumAssistFingerPx) {
        return;
    }
    const float seconds = static_cast<float>(coveredNs) * 1e-9f;
    const float rateX = beyondDeadZone(slideX / seconds);
    const float rateY = beyondDeadZone(slideY / seconds);

    // The distance a rate that fades away exponentially covers between the two instants.
    const float startS = static_cast<float>(fromNs - seenUntilNs) * 1e-9f;
    const float endS = static_cast<float>(toNs - seenUntilNs) * 1e-9f;
    const float reach = kMomentumFadeS * (std::exp(-startS / kMomentumFadeS) - std::exp(-endS / kMomentumFadeS));
    *dx = rateX * reach * kMomentumKept;
    *dy = rateY * reach * kMomentumKept;
}

void CameraMotion::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    scopedByProbe_ = false;
    scopedByButton_ = false;
    active_ = 0;
    scopedSinceNs_ = 0;
    manualThroughNs_.store(0, std::memory_order_relaxed);
    fingers_.clear();
    measured_.clear();
    for (State& state : states_) {
        state.estimator.reset();
        state.lastEstimateNs = 0;
        state.lastStepNs = 0;
        state.stepResets = 0;
        state.relearningAfterStep = false;
    }
    lastGainStepNs_ = 0;
}

}  // namespace aimbuddy
