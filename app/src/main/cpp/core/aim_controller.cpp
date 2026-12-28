#include "aim_controller.h"

#include <algorithm>
#include <cmath>

namespace aimbuddy {

namespace {

/// Step length assumed for the first step, and the range a measured step is clamped to.
constexpr float kFirstStepS = 1.0f / 90.0f;
constexpr float kMinStepS = 0.002f;
constexpr float kMaxStepS = 0.05f;

/// A target must be at least this visible (opacity) to be followed.
constexpr float kMinTargetOpacity = 0.6f;

/// Once locked, a target may drift this much further out than the field of view before it is dropped.
constexpr float kLockedFovSlack = 1.2f;

/// While looking through a scope the field of view is this many times wider: zoom shrinks the
/// angular reach of a fixed pixel radius, so a target the assist would take hipfire is ignored
/// scoped, and a locked one is dropped sooner. The detector reports only that the player is
/// scoped, not which zoom, so one factor serves every scope: 2 restores the whole reach at 2x
/// zoom and half the lost reach at 4x. A starting value to calibrate on the phone, not a
/// measured zoom — the same starting factor widens the detector's region (see kScopedRoiScale).
constexpr float kScopedFovScale = 2.0f;

/// Time constants of the approach to the target: slowest at strength 0, fastest at strength 1.
constexpr float kSlowestTimeConstantS = 0.20f;
constexpr float kFastestTimeConstantS = 0.025f;

/// Finger speed limit at strength 0, as a fraction of the limit at strength 1.
constexpr float kMinSpeedShare = 0.4f;

/// The speed estimate is only believed when it is this many times larger than its own uncertainty;
/// the feed-forward fades in between the first and second value.
constexpr float kFeedForwardMinSnr = 1.0f;
constexpr float kFeedForwardFullSnr = 2.5f;

/// A target must have been matched this many times before its speed is trusted for feed-forward.
constexpr int kMinHitsForFeedForward = 4;

/// Size of the dead zone around a clearly moving target, as a fraction of the resting dead zone.
constexpr float kMovingDeadzoneShare = 0.3f;

/// When the finger is further than this share of its radius from the anchor, it is put back
/// at a moment when that will not cost a correction.
constexpr float kRecentreShare = 0.7f;

/// A re-centre only waits for a quiet moment while the error is below this fraction of the target's height.
constexpr float kQuietErrorBoxFraction = 0.25f;

/// Finger travel allowed to be on its way (moved but not yet visible on screen) is a small base
/// amount plus a part that grows steeply with how well the camera's response is known.
constexpr float kMinTravelCapPx = 8.0f;
constexpr float kTravelCapRangePx = 300.0f;

/// Swing detection: an error counts as on one side of the target beyond this many dead zones (or
/// this fraction of the target's height), and a swing is this many crossings within the window.
constexpr float kSwingMarginDeadzones = 3.0f;
constexpr float kSwingMarginBoxFraction = 0.10f;
constexpr int kSwingCrossings = 3;
constexpr float kSwingWindowS = 0.7f;

/// A swing takes the stability factor down by this share, to no less than the minimum; it comes
/// back at this rate (per second) once the aim has been calm for a while.
constexpr float kSwingStabilityKeep = 0.6f;
constexpr float kMinStability = 0.2f;
constexpr float kStabilityRecoveryPerS = 0.3f;
constexpr float kCalmBeforeRecoveryS = 0.5f;

/// A target is judged to be stuck to the screen when, over a stretch of at least this many seconds and
/// at least this many looks (and no longer than the window, after which the watch starts again), the
/// camera swept at least this many pixels in all, every place the target was seen at lay within the
/// larger of this many pixels and this share of its height, and it was on average further from the
/// crosshair than the larger of this many pixels and this share of its height. That must be so on this
/// many looks in a row. A target that runs or strafes, or one the camera is following, does not stay
/// put on the screen; one the aim is on is not far from the crosshair.
constexpr float kStuckMinSeconds = 0.4f;
constexpr int kStuckMinLooks = 4;
constexpr float kStuckWindowSeconds = 2.0f;
constexpr float kStuckMinSweepPx = 150.0f;
constexpr float kStuckSpreadPx = 14.0f;
constexpr float kStuckSpreadBoxFraction = 0.12f;
constexpr float kStuckMinErrorPx = 50.0f;
constexpr float kStuckErrorBoxFraction = 0.3f;
constexpr int kStuckLooks = 2;

/// A target given up on is left alone this long the first time, twice as long each time after, to the limit;
/// it is forgotten this long after that. Two boxes are the same one when their centres are within this share
/// of the larger one's height and their areas differ by less than this factor.
constexpr float kGiveUpFirstS = 3.0f;
constexpr float kGiveUpLongestS = 12.0f;
constexpr float kGiveUpForgetS = 30.0f;
constexpr float kSamePlaceBoxShare = 0.5f;
constexpr float kSameBoxAreaFactor = 2.5f;

/// A box given up on stays out of the picture this long after the assist is willing to try it again.
constexpr int64_t kDecoyHiddenExtraNs = 5'000'000'000;

/// A finger is given this long to show an effect before the game is judged to be ignoring it, and
/// only the most recent stretch of this length is looked at (the records of moves and slides are short).
constexpr float kAnswerWithinS = 1.4f;
constexpr float kAnswerWindowS = 1.5f;

/// The verdict "ignored" must hold this long before the finger is lifted, so a moment in which the
/// picture was hard to read cannot condemn a finger that is being answered.
constexpr float kIgnoredFor = 0.3f;

/// With the finger set to hands off, the crosshair must have stayed on the target this long before the correction counts as made.
/// It is on a still target when it is within the dead zone. Round a moving target the dead zone shrinks to a couple of pixels,
/// which following a strafing target hardly ever stays within, so the one correction was never counted as made: there it is
/// on the target within this share of the target's height, about the size of a head, as far as the target is sure to be moving.
constexpr float kLandedHoldS = 0.04f;
constexpr float kLandedBoxFraction = 0.06f;

/// After the first lift the finger waits this long before touching again; each further failure doubles it, to this limit.
constexpr float kRetryFirstS = 0.25f;
constexpr float kRetryLongestS = 4.0f;

/// A swipe above about 7% of display height per second. LookWatch fades after the swipe,
/// keeping the extra fingers off through brief pauses in a drag.
constexpr float kManualSteering = 0.25f;

/// Trigger bot: no fire while the player is steering this hard themselves (0 to 1). The old
/// release band (twice the dead zone around the head centre) is gone: the fire zone — the
/// body's upper half — already covers it, so the finger now holds while the crosshair is on
/// the person and lifts after the release grace once it leaves.
constexpr float kTriggerSteeringMax = 0.5f;

/// The gap between taps is never shorter than this, so a tap interval below the tap length cannot
/// ask for a second tap before the first has lifted.
constexpr int64_t kTriggerMinTapGapNs = 20'000'000;

float lerp(float a, float b, float t) { return a + (b - a) * t; }

float nsToSeconds(int64_t ns) { return static_cast<float>(ns) * 1e-9f; }

int64_t msToNs(float ms) { return static_cast<int64_t>(ms * 1e6f); }

/**
 * Low-pass filtering of a movement command with a bounded, deceleration-aware release.
 * There is no integrator and no state carried across a dead zone or touch release. A reversal or
 * deceleration is never held back by a previous frame's movement, so filtering cannot itself cause
 * overshoot; only an accelerating command in the same direction is damped.
 */
float stableAxisStep(float requested, float previous, float maxStepPx, float timeConstantS, float dtS) {
    if (!std::isfinite(requested) || !std::isfinite(previous)) {
        return 0.0f;
    }
    const float cap = std::max(0.0f, maxStepPx);
    if (requested == 0.0f || previous * requested <= 0.0f || std::fabs(requested) <= std::fabs(previous)) {
        return std::clamp(requested, -cap, cap);
    }
    const float alpha = 1.0f - std::exp(-std::max(0.0f, dtS) / std::max(timeConstantS, 0.001f));
    const float filtered = previous + alpha * (requested - previous);
    return std::clamp(filtered, -std::min(cap, std::fabs(requested)), std::min(cap, std::fabs(requested)));
}

/// While the camera cannot be watched, the finger moves, closes the gap and leads a moving target by
/// this much less at the most (each by its own share of the blindness, 0 to 1).
constexpr float kBlindTravelLoss = 0.75f;

/// While shooting, how many times the usual vertical cap a step against the view's climb may be.
constexpr float kShootingDownCapFactor = 3.0f;

/// Recoil learning only reads a target that is not moving up or down by itself faster than this share of its
/// height a second (a crouch or a jump would read as recoil), while the player's own thumb is not steering
/// harder than this, and while the aim is still on the target (within one height of it).
constexpr float kRecoilSampleMaxSpeedY = 0.6f;
constexpr float kRecoilSampleMaxSteering = 0.3f;
constexpr float kRecoilSampleMinConfidence = 0.3f;
/// The highest rates the settings allow, hipfire and scoped, px/s.
constexpr float kRecoilMaxPxS = 100.0f;
constexpr float kRecoilScopedMaxPxS = 300.0f;
constexpr float kBlindClosingLoss = 0.5f;

/// Finger travel that may be on its way at once, for a camera response trusted to `confidence` (0 to 1)
/// and a camera that could not be watched for the share `blindness` of the last second.
float travelCapFor(float confidence, float blindness) {
    const float c = std::clamp(confidence, 0.0f, 1.0f);
    return (kMinTravelCapPx + kTravelCapRangePx * c * c * c) * (1.0f - kBlindTravelLoss * blindness);
}

/**
 * True when `rival` beats `current` by the switch ratio. Metrics are "lower is better"; the ones
 * for size and certainty are negative, so for them the ratio works the other way round.
 */
bool clearlyBetter(float rival, float current, float ratio) {
    return current >= 0.0f ? rival < current * ratio : rival < current / ratio;
}

/// The number that ranks a target for the chosen priority; lower is better.
float priorityMetric(int priority, const TrackView& view, float distanceToCrosshair) {
    if (priority == 1) {
        return -view.height;  // the biggest on screen, so usually the closest to the player
    }
    if (priority == 2) {
        return -view.score;  // the one the detector is surest about
    }
    return distanceToCrosshair;
}

/**
 * How sure the tracker is that a target is running, from 0 (standing still) to 1 (clearly moving).
 * A speed is believed only when it is well above its own uncertainty, so a still target whose
 * estimate wobbles with detector noise is never mistaken for a runner.
 */
float movingShareOf(const TrackView& view) {
    if (view.hits < kMinHitsForFeedForward) {
        return 0.0f;
    }
    const float speed = std::hypot(view.velocityX, view.velocityY);
    const float snr = speed / std::max(view.velocitySigma, 1.0f);
    return std::clamp((snr - kFeedForwardMinSnr) / (kFeedForwardFullSnr - kFeedForwardMinSnr), 0.0f, 1.0f);
}

}  // namespace

void AimSettings::setSwitching(Switching switching) {
    switch (switching) {
        case Switching::kSticky:
            switchRatio = 0.55f;
            switchHoldSeconds = 0.30f;
            break;
        case Switching::kQuick:
            switchRatio = 0.85f;
            switchHoldSeconds = 0.06f;
            break;
        case Switching::kBalanced:
            switchRatio = 0.7f;
            switchHoldSeconds = 0.15f;
            break;
    }
}

AimController::AimController(const AimSettings& settings, CameraMotion* motion)
    : settings_(settings), motion_(motion) {}

AimOutput AimController::step(int64_t nowNs, const Tracker& tracker, const ModelProfile& profile,
                              const PlayerInput& player) {
    const float dt = advanceClock(nowNs);

    const bool manual = settings_.touchPriority && player.steering >= kManualSteering;
    if (manual) motion_->noteManualTurn(nowNs);
    if (releaseRequested_ || manual) {
        releaseRequested_ = false;
        AimOutput out = lift();
        // A swipe also cancels a pending shot and any movement left over from the previous target.
        attachTrigger(&out, nowNs, nullptr, player, /*releaseNow=*/true);
        forgetTarget();
        forgetFinger();
        forgetWatch();
        forgetSwinging();
        telemetry_.targetId = -1;
        noteFinger();
        return out;
    }

    const CameraResponse response = motion_->response();
    Pursuit pursuit;
    telemetry_.targetId = -1;
    if (!beginPursuit(nowNs, response, tracker, profile, &pursuit)) {
        // Nobody to follow: let go. A lock that is only briefly out of sight keeps the finger down, still.
        AimOutput out;
        if (lockedTrackId() < 0) {
            out = lift();
            endRun();
        }
        // No pursuit: the fire holds through its release grace, then lifts.
        attachTrigger(&out, nowNs, nullptr, player, /*releaseNow=*/false);
        noteFinger();
        return out;
    }
    telemetry_.targetId = pursuit.body->id;
    telemetry_.errorX = pursuit.errorX;
    telemetry_.errorY = pursuit.errorY;
    telemetry_.deadzone = pursuit.deadzone;
    telemetry_.movingShare = pursuit.movingShare;
    watchForSwinging(nowNs, dt, pursuit);
    if (cannotCloseOn(nowNs, tracker, *pursuit.body)) {
        // Not part of the scene: let go of it and of the finger, and look for another.
        AimOutput out = lift();
        endRun();
        // A decoy is never fired at: the fire finger lifts at once, with no grace.
        attachTrigger(&out, nowNs, nullptr, player, /*releaseNow=*/true);
        noteFinger();
        return out;
    }
    if (touching_ && fingerSeemsDead(nowNs)) {
        // The game is not answering this finger: lift it and try again after a wait.
        const float wait = std::min(kRetryLongestS, kRetryFirstS * static_cast<float>(1 << std::min(deadStreak_, 4)));
        mayTouchAfterNs_ = nowNs + static_cast<int64_t>(wait * 1e9f);
        ++deadStreak_;
        ++telemetry_.deadFingers;
        AimOutput out = lift();
        endRun();
        // The aim finger is lifted, so the fire finger lifts with it.
        attachTrigger(&out, nowNs, nullptr, player, /*releaseNow=*/true);
        noteFinger();
        return out;
    }
    if (settings_.afterLanding == AfterLanding::kHandsOff && hasLanded(nowNs, pursuit)) {
        // The one correction for this target has been made: hands off.
        AimOutput out = lift();
        endRun();
        // The crosshair is on the target and the lock is kept, so the trigger may still fire.
        attachTrigger(&out, nowNs, &pursuit, player, /*releaseNow=*/false);
        noteFinger();
        return out;
    }
    AimOutput out = touching_ ? moveFinger(nowNs, dt, pursuit, planFingerStep(nowNs, response, pursuit, player, dt))
                              : putFingerDown(nowNs, pursuit);
    attachTrigger(&out, nowNs, &pursuit, player, /*releaseNow=*/false);
    noteFinger();
    return out;
}

/// True when the finger has moved a good way and the screen has not slid in answer, for a while.
bool AimController::fingerSeemsDead(int64_t nowNs) {
    if (nsToSeconds(nowNs - runStartNs_) < kAnswerWithinS) {
        return false;
    }
    const int64_t fromNs = std::max(runStartNs_, nowNs - static_cast<int64_t>(kAnswerWindowS * 1e9f));
    float fingerPx = 0.0f;
    float slidePx = 0.0f;
    switch (motion_->fingerAnswered(fromNs, nowNs, &fingerPx, &slidePx)) {
        case CameraMotion::Answer::kAnswered:
            deadStreak_ = 0;
            ignoredSinceNs_ = 0;
            return false;
        case CameraMotion::Answer::kIgnored:
            if (ignoredSinceNs_ == 0) {
                ignoredSinceNs_ = nowNs;
            }
            telemetry_.deadFingerPx = fingerPx;
            telemetry_.deadSlidePx = slidePx;
            return nsToSeconds(nowNs - ignoredSinceNs_) >= kIgnoredFor;
        case CameraMotion::Answer::kUnknown:
            break;
    }
    ignoredSinceNs_ = 0;
    return false;
}

/// True once the crosshair has stayed on the target for a moment, and for as long as that target stays the lock.
bool AimController::hasLanded(int64_t nowNs, const Pursuit& pursuit) {
    if (landedId_ == pursuit.body->id) {
        return true;
    }
    if (pursuit.distance > std::max(pursuit.deadzone, kLandedBoxFraction * pursuit.body->height * pursuit.movingShare)) {
        onTargetSinceNs_ = 0;
        return false;
    }
    if (onTargetSinceNs_ == 0) {
        onTargetSinceNs_ = nowNs;
    }
    if (nsToSeconds(nowNs - onTargetSinceNs_) < kLandedHoldS) {
        return false;
    }
    landedId_ = pursuit.body->id;
    return true;
}

/// Ends the run of touches: the next finger gets the full time to show an effect, and a game that ignored
/// the one before is not held against it.
void AimController::endRun() {
    runStartNs_ = 0;
    ignoredSinceNs_ = 0;
}

/// Forgets everything held against the game for ignoring the finger, for a fresh start of the assist: it was
/// switched off, or the screen turned, and what the game did before says nothing about what it will do now.
void AimController::forgetFinger() {
    endRun();
    deadStreak_ = 0;
    mayTouchAfterNs_ = 0;
}

/// Copies the finger's state into the telemetry at the end of a step.
void AimController::noteFinger() {
    telemetry_.stability = stability_;
    telemetry_.fingerX = fingerX_;
    telemetry_.fingerY = fingerY_;
    telemetry_.touching = touching_;
}

float AimController::advanceClock(int64_t nowNs) {
    const float dt = lastStepNs_ == 0 ? kFirstStepS
                                      : std::clamp(nsToSeconds(nowNs - lastStepNs_), kMinStepS, kMaxStepS);
    lastStepNs_ = nowNs;
    return dt;
}

void AimController::forgetTarget() {
    lockedId_.store(-1, std::memory_order_relaxed);
    lostSinceNs_ = 0;
    rivalId_ = -1;
    landedId_ = -1;
    onTargetSinceNs_ = 0;
}

AimOutput AimController::lift() {
    AimOutput out;
    if (touching_) {
        out.action = AimAction::kTouchUp;
        touching_ = false;
    }
    previousStepX_ = 0.0f;
    previousStepY_ = 0.0f;
    fingerX_ = settings_.anchorX;
    fingerY_ = settings_.anchorY;
    return out;
}

/// Forgets a fire sequence, but not the cooldown a finished hold or burst is resting through.
void AimController::resetTrigger() {
    triggerActive_ = false;
    triggerDown_ = false;
    triggerLockedId_ = -1;
    triggerOnTargetSinceNs_ = 0;
    triggerLastGoodNs_ = 0;
    triggerFireStartNs_ = 0;
    triggerBurstLeft_ = 0;
    triggerTapChangeNs_ = 0;
}

/// Starts a fire sequence for `targetId`: the finger goes down at the fire button.
TriggerAction AimController::startTrigger(int64_t nowNs, int targetId) {
    triggerActive_ = true;
    triggerDown_ = true;
    triggerLockedId_ = targetId;
    triggerFireStartNs_ = nowNs;
    triggerTapChangeNs_ = nowNs;
    triggerBurstLeft_ = 0;
    if (settings_.triggerMode == 1) {
        triggerBurstLeft_ = settings_.triggerBurstRounds;
    } else if (settings_.triggerMode == 2) {
        triggerBurstLeft_ = 1;   // tap mode: one tap per interval
    }
    return TriggerAction::kFireDown;
}

/// Carries a fire sequence on: a hold lifts once it has run its course, a tap lifts after its
/// length and the next one starts after the gap, a burst ends after its rounds and rests for the
/// cooldown. A new tap or burst only starts while the aim is still good; a hold or a tap already
/// in progress rides out the release grace.
TriggerAction AimController::continueTrigger(int64_t nowNs, bool aimGood) {
    if (settings_.triggerMode == 0) {
        if (nsToSeconds(nowNs - triggerFireStartNs_) >= settings_.triggerMaxHoldMs / 1000.0f) {
            triggerCooldownUntilNs_ = nowNs + msToNs(settings_.triggerCooldownMs);
            resetTrigger();
            return TriggerAction::kFireUp;
        }
        return TriggerAction::kNone;
    }
    if (triggerDown_) {
        if (nsToSeconds(nowNs - triggerTapChangeNs_) < settings_.triggerTapMs / 1000.0f) {
            return TriggerAction::kNone;
        }
        triggerDown_ = false;
        triggerTapChangeNs_ = nowNs;
        --triggerBurstLeft_;
        if (triggerBurstLeft_ > 0) {
            return TriggerAction::kFireUp;
        }
        if (settings_.triggerMode == 2) {
            triggerBurstLeft_ = 1;   // tap mode: one tap every interval while the aim stays good
            return TriggerAction::kFireUp;
        }
        triggerCooldownUntilNs_ = nowNs + msToNs(settings_.triggerCooldownMs);
        resetTrigger();
        return TriggerAction::kFireUp;
    }
    if (!aimGood) {
        return TriggerAction::kNone;
    }
    const int64_t gapNs = std::max(kTriggerMinTapGapNs, msToNs(settings_.triggerTapIntervalMs - settings_.triggerTapMs));
    if (nowNs - triggerTapChangeNs_ < gapNs) {
        return TriggerAction::kNone;
    }
    triggerDown_ = true;
    triggerTapChangeNs_ = nowNs;
    return TriggerAction::kFireDown;
}

/// What to do with the fire finger this step.
///
/// The fire only starts after the crosshair has stayed inside the locked target's upper half
/// (head + chest) without a break for the hold time, and never while the player is steering hard
/// themselves. While firing, the finger stays down while the crosshair is in that zone; past
/// that, or when the target is lost, it holds for the release grace (muzzle flash blinds the
/// detector while firing) and then lifts. A lock that moves to another target ends the fire for
/// the old one at once.
TriggerAction AimController::updateTrigger(int64_t nowNs, const Pursuit* pursuit, const PlayerInput& player,
                                           bool releaseNow) {
    // The player's own thumb on the fire button wins: two fingers on one button confuse the game (it
    // follows one of them, and the player's drag on the button may stop turning the camera), so the
    // trigger bot lifts its finger at once and does not press while the player fires.
    if (!settings_.triggerEnabled || releaseNow || player.firing) {
        if (triggerDown_) {
            resetTrigger();
            return TriggerAction::kFireUp;
        }
        resetTrigger();
        return TriggerAction::kNone;
    }
    const bool steeringOk = player.steering <= kTriggerSteeringMax;
    // The fire gate is the body's upper half, not the head centre: the crosshair only has to be
    // on the person, not within a couple of pixels of one point. The aim point itself is
    // untouched — the finger still steers to the head.
    const bool inFireZone = pursuit != nullptr && pursuit->inFireZone(crosshairX_, crosshairY_) && steeringOk;
    const bool good = inFireZone;
    if (good) {
        triggerLastGoodNs_ = nowNs;
    }
    if (triggerActive_) {
        if (pursuit != nullptr && pursuit->body->id != triggerLockedId_) {
            if (triggerDown_) {
                resetTrigger();
                return TriggerAction::kFireUp;
            }
            resetTrigger();
            return TriggerAction::kNone;
        }
        if (!good && nsToSeconds(nowNs - triggerLastGoodNs_) >= settings_.triggerReleaseMs / 1000.0f) {
            if (triggerDown_) {
                resetTrigger();
                return TriggerAction::kFireUp;
            }
            resetTrigger();
            return TriggerAction::kNone;
        }
        return continueTrigger(nowNs, good);
    }
    if (!inFireZone) {
        triggerOnTargetSinceNs_ = 0;
        return TriggerAction::kNone;
    }
    if (triggerOnTargetSinceNs_ == 0) {
        triggerOnTargetSinceNs_ = nowNs;
    }
    if (nowNs < triggerCooldownUntilNs_) {
        return TriggerAction::kNone;
    }
    if (nsToSeconds(nowNs - triggerOnTargetSinceNs_) < settings_.triggerHoldMs / 1000.0f) {
        return TriggerAction::kNone;
    }
    return startTrigger(nowNs, pursuit->body->id);
}

/// Carries the fire decision into the step's output, with the fire button's place on screen.
void AimController::attachTrigger(AimOutput* out, int64_t nowNs, const Pursuit* pursuit, const PlayerInput& player,
                                  bool releaseNow) {
    out->trigger = updateTrigger(nowNs, pursuit, player, releaseNow);
    if (out->trigger == TriggerAction::kFireDown) {
        out->fireX = settings_.fireX;
        out->fireY = settings_.fireY;
    }
    telemetry_.firing = triggerDown_;
    learnRecoil(nowNs, pursuit, player);
    telemetry_.inFireZone = pursuit != nullptr && pursuit->inFireZone(crosshairX_, crosshairY_);
}

/// Feeds recoil learning one step: whether the player (or the trigger bot) is shooting, and, once per new
/// detection of a target fit to read, how far it sits below the aim point in finger pixels.
void AimController::learnRecoil(int64_t nowNs, const Pursuit* pursuit, const PlayerInput& player) {
    if (!settings_.recoilAutoLearn) {
        return;
    }
    const bool scoped = motion_->isScoped();
    const bool shooting = player.firing || triggerDown_;
    bool sampleOk = false;
    float fingerErrorY = 0.0f;
    if (pursuit != nullptr && pursuit->body != nullptr) {
        const TrackView& body = *pursuit->body;
        const CameraResponse response = motion_->response();
        const float gainY = std::clamp(response.gainY, 0.05f, 100.0f);
        sampleOk = body.lastSeenNs > 0 && body.lastSeenNs != recoilSampleSeenNs_ && std::isfinite(body.velocityY) &&
                   std::fabs(body.velocityY) < kRecoilSampleMaxSpeedY * body.height &&
                   player.steering <= kRecoilSampleMaxSteering && pursuit->distance < body.height &&
                   motion_->confidence() >= kRecoilSampleMinConfidence && std::isfinite(pursuit->errorY);
        if (sampleOk) {
            recoilSampleSeenNs_ = body.lastSeenNs;
            fingerErrorY = pursuit->errorY / gainY;
        }
    }
    recoilLearner_.observe(nowNs, shooting, scoped ? RecoilLearner::kScoped : RecoilLearner::kHipfire, sampleOk,
                           fingerErrorY, scoped ? kRecoilScopedMaxPxS : kRecoilMaxPxS);
}

void AimController::rankTargets(const TrackView* views, int count, const ModelProfile& profile, Candidate* best,
                                Candidate* locked) const {
    const int lockedId = lockedTrackId();
    for (int i = 0; i < count; ++i) {
        const TrackView& view = views[i];
        if (profile.roleOf(view.classId) != ClassRole::kBody || view.opacity < kMinTargetOpacity ||
            view.phase == TrackPhase::kTentative || isGivenUp(view, lastStepNs_)) {
            continue;
        }
        const AimPoint point = chooseAimPoint(view, nullptr, settings_.zone);
        const float distance = std::hypot(point.x - crosshairX_, point.y - crosshairY_);
        const bool isLocked = view.id == lockedId;
        float reach = settings_.fovRadiusPx;
        if (motion_ != nullptr && motion_->isScoped()) {
            reach *= kScopedFovScale;
        }
        if (isLocked) {
            reach *= kLockedFovSlack;
        }
        if (distance > reach) {
            continue;
        }
        const float metric = priorityMetric(settings_.priority, view, distance);
        if (best->index < 0 || metric < best->metric) {
            *best = {i, metric};
        }
        if (isLocked) {
            *locked = {i, metric};
        }
    }
}

/// True when the box is the one the entry was made for: the same target, or one in the same place of about the same size.
bool AimController::matchesGivenUp(const GivenUp& entry, const TrackView& view) {
    const float tallest = std::max(view.height, entry.height);
    const float areaRatio = std::max(view.width * view.height, entry.width * entry.height) /
                            std::max(1.0f, std::min(view.width * view.height, entry.width * entry.height));
    const bool samePlace = std::hypot(view.centerX - entry.centerX, view.centerY - entry.centerY) <= kSamePlaceBoxShare * tallest &&
                           areaRatio <= kSameBoxAreaFactor;
    return view.id == entry.trackId || samePlace;
}

/// True when the target is one that was given up on and is still being left alone.
bool AimController::isGivenUp(const TrackView& view, int64_t nowNs) const {
    std::lock_guard<std::mutex> lock(givenUpMutex_);
    for (const GivenUp& entry : givenUp_) {
        if (entry.trackId >= 0 && nowNs < entry.untilNs && matchesGivenUp(entry, view)) {
            return true;
        }
    }
    return false;
}

bool AimController::isDecoy(const TrackView& view, int64_t nowNs) const {
    // Past the wait the assist may try the box again, but the box has not become a person: it stays hidden
    // a few seconds longer, and a new giving up renews it. A real enemy who stands where the box was shows again soon.
    std::lock_guard<std::mutex> lock(givenUpMutex_);
    for (const GivenUp& entry : givenUp_) {
        if (entry.trackId >= 0 && nowNs < entry.untilNs + kDecoyHiddenExtraNs && matchesGivenUp(entry, view)) {
            return true;
        }
    }
    return false;
}

void AimController::forgetScene() {
    {
        std::lock_guard<std::mutex> lock(givenUpMutex_);
        givenUp_ = {};
    }
    forgetWatch();
    release();
}

/// Forgets what was seen of the target being watched, so the watch starts afresh at the next look.
void AimController::forgetWatch() {
    watchedId_ = -1;
    watchLastSeenNs_ = 0;
    watchLooks_ = 0;
    futileLooks_ = 0;
}

/**
 * Judges, at each new look the tracker has had at the target, whether the target is stuck to the
 * screen. The judging uses where the target was when it was last seen, not where it is projected
 * to be, because the projection moves with the assist's own finger and would make anything look
 * as if it were coming closer. Returns true once it is, after giving it up.
 */
bool AimController::cannotCloseOn(int64_t nowNs, const Tracker& tracker, const TrackView& body) {
    if (body.lastSeenNs <= 0 || body.phase == TrackPhase::kTentative || body.lastSeenNs == watchLastSeenNs_) {
        return false;   // nothing new has been seen since the last look
    }
    const int count = tracker.snapshot(body.lastSeenNs, watchViews_.data(), kMaxTracks, true);
    const TrackView* seen = nullptr;
    for (int i = 0; i < count; ++i) {
        if (watchViews_[i].id == body.id) {
            seen = &watchViews_[i];
            break;
        }
    }
    if (seen == nullptr) {
        return false;
    }
    const int64_t previousLookNs = watchLastSeenNs_;
    watchLastSeenNs_ = body.lastSeenNs;
    const AimPoint aim = chooseAimPoint(*seen, nullptr, settings_.zone);
    const float errorPx = std::hypot(aim.x - crosshairX_, aim.y - crosshairY_);
    const float watchedS = nsToSeconds(body.lastSeenNs - watchStartNs_);
    if (body.id != watchedId_ || watchedS > kStuckWindowSeconds || watchedS < 0.0f || previousLookNs <= 0) {
        watchedId_ = body.id;
        watchStartNs_ = body.lastSeenNs;
        watchMinX_ = watchMaxX_ = seen->centerX;
        watchMinY_ = watchMaxY_ = seen->centerY;
        watchSweptPx_ = 0.0f;
        watchCameraX_ = watchCameraY_ = 0.0f;
        watchCameraMinX_ = watchCameraMaxX_ = watchCameraMinY_ = watchCameraMaxY_ = 0.0f;
        watchErrorSumPx_ = errorPx;
        watchLooks_ = 1;
        futileLooks_ = 0;
        return false;
    }

    // Where the target has been seen, how far it was from the crosshair, and how far the camera swept
    // (as the frames measured it) between the last look and this one.
    watchMinX_ = std::min(watchMinX_, seen->centerX);
    watchMaxX_ = std::max(watchMaxX_, seen->centerX);
    watchMinY_ = std::min(watchMinY_, seen->centerY);
    watchMaxY_ = std::max(watchMaxY_, seen->centerY);
    watchErrorSumPx_ += errorPx;
    ++watchLooks_;
    // How far the camera swept is the span its position covered, not the sum of the slides' sizes: summed, the
    // measurement noise of a camera standing still added up with every look, and at 60 looks a second a real target
    // a little off the crosshair passed for a box stuck to the screen.
    float sweepX = 0.0f;
    float sweepY = 0.0f;
    motion_->shiftBetween(previousLookNs, body.lastSeenNs, &sweepX, &sweepY);
    watchCameraX_ += sweepX;
    watchCameraY_ += sweepY;
    watchCameraMinX_ = std::min(watchCameraMinX_, watchCameraX_);
    watchCameraMaxX_ = std::max(watchCameraMaxX_, watchCameraX_);
    watchCameraMinY_ = std::min(watchCameraMinY_, watchCameraY_);
    watchCameraMaxY_ = std::max(watchCameraMaxY_, watchCameraY_);
    watchSweptPx_ = std::max(watchCameraMaxX_ - watchCameraMinX_, watchCameraMaxY_ - watchCameraMinY_);

    const float spreadPx = std::max(watchMaxX_ - watchMinX_, watchMaxY_ - watchMinY_);
    const float meanErrorPx = watchErrorSumPx_ / static_cast<float>(watchLooks_);
    const bool stuck = watchedS >= kStuckMinSeconds && watchLooks_ >= kStuckMinLooks && watchSweptPx_ >= kStuckMinSweepPx &&
                       spreadPx <= std::max(kStuckSpreadPx, kStuckSpreadBoxFraction * seen->height) &&
                       meanErrorPx >= std::max(kStuckMinErrorPx, kStuckErrorBoxFraction * seen->height);
    futileLooks_ = stuck ? futileLooks_ + 1 : 0;
    if (futileLooks_ < kStuckLooks) {
        return false;
    }
    giveUpOn(nowNs, *seen);
    return true;
}

/// Leaves the target alone for a while, longer if it is the same one as before, and lets go of the lock.
void AimController::giveUpOn(int64_t nowNs, const TrackView& seen) {
    std::lock_guard<std::mutex> lock(givenUpMutex_);
    GivenUp* slot = nullptr;
    for (GivenUp& entry : givenUp_) {
        if (entry.trackId >= 0 && nowNs >= entry.forgottenNs) {
            entry = GivenUp();   // too long ago to count against it
        }
        const float tallest = std::max(seen.height, entry.height);
        const bool samePlace = entry.trackId >= 0 &&
                               std::hypot(seen.centerX - entry.centerX, seen.centerY - entry.centerY) <= kSamePlaceBoxShare * tallest;
        if (samePlace || entry.trackId == seen.id) {
            slot = &entry;
            break;
        }
    }
    if (slot == nullptr) {
        for (GivenUp& entry : givenUp_) {
            if (entry.trackId < 0) {
                slot = &entry;
                break;
            }
        }
    }
    bool sameBox = slot != nullptr && slot->trackId >= 0;
    if (slot == nullptr) {
        slot = &givenUp_[0];   // all taken: the oldest slot is as good as any, but its count is another box's
        for (GivenUp& entry : givenUp_) {
            if (entry.untilNs < slot->untilNs) {
                slot = &entry;
            }
        }
        sameBox = false;
    }
    const int times = sameBox ? slot->times + 1 : 1;
    const float waitS = std::min(kGiveUpLongestS, kGiveUpFirstS * static_cast<float>(1 << std::min(times - 1, 5)));
    slot->trackId = seen.id;
    slot->centerX = seen.centerX;
    slot->centerY = seen.centerY;
    slot->width = seen.width;
    slot->height = seen.height;
    slot->times = times;
    slot->untilNs = nowNs + static_cast<int64_t>(waitS * 1e9f);
    slot->forgottenNs = slot->untilNs + static_cast<int64_t>(kGiveUpForgetS * 1e9f);
    ++telemetry_.giveUps;
    forgetTarget();
    forgetWatch();
}

int AimController::keepOrSwitchLock(int64_t nowNs, const TrackView* views, const Candidate& best,
                                    const Candidate& locked) {
    lostSinceNs_ = 0;
    // Keep the lock unless a rival has been clearly better for a while, so the assist does not
    // flick between two enemies standing near each other.
    const bool rivalAhead = best.index >= 0 && best.index != locked.index &&
                            clearlyBetter(best.metric, locked.metric, settings_.switchRatio);
    if (!rivalAhead) {
        rivalId_ = -1;
        return locked.index;
    }
    const int rivalId = views[best.index].id;
    if (rivalId_ != rivalId) {
        rivalId_ = rivalId;
        rivalSinceNs_ = nowNs;
        return locked.index;
    }
    if (nsToSeconds(nowNs - rivalSinceNs_) >= settings_.switchHoldSeconds) {
        lockedId_.store(rivalId, std::memory_order_relaxed);
        rivalId_ = -1;
        // whether the crosshair landed on the old target says nothing of the new one, nor of the old one if the lock
        // comes back to it: it was let go of in between
        landedId_ = -1;
        onTargetSinceNs_ = 0;
        triggerOnTargetSinceNs_ = 0;   // the hold that was earned on the old target counts for nothing on the new one
        return best.index;
    }
    return locked.index;
}

bool AimController::waitingForLostTarget(int64_t nowNs) {
    if (lostSinceNs_ == 0) {
        lostSinceNs_ = nowNs;
    }
    return nsToSeconds(nowNs - lostSinceNs_) < settings_.lockLossSeconds;
}

int AimController::selectTarget(int64_t nowNs, const TrackView* views, int count, const ModelProfile& profile) {
    Candidate best;
    Candidate locked;
    rankTargets(views, count, profile, &best, &locked);

    if (lockedTrackId() >= 0) {
        if (locked.index >= 0) {
            return keepOrSwitchLock(nowNs, views, best, locked);
        }
        // The locked target is not visible right now: wait briefly in case it comes back.
        if (waitingForLostTarget(nowNs)) {
            return -1;
        }
        forgetTarget();
    }

    if (best.index >= 0) {
        lockedId_.store(views[best.index].id, std::memory_order_relaxed);
        lostSinceNs_ = 0;
        rivalId_ = -1;
    }
    return best.index;
}

bool AimController::beginPursuit(int64_t nowNs, const CameraResponse& response, const Tracker& tracker,
                                 const ModelProfile& profile, Pursuit* pursuit) {
    // Who to follow, judged by where targets are on screen right now.
    const int nowCount = tracker.snapshot(nowNs, nowViews_.data(), kMaxTracks);
    const int chosen = selectTarget(nowNs, nowViews_.data(), nowCount, profile);
    if (chosen < 0) {
        return false;
    }

    // Where that target will be when a move made now takes effect, with the camera slide already
    // promised by earlier moves included (the tracker adds it from the camera motion).
    const int64_t delayNs = static_cast<int64_t>(response.delayS * 1e9f);
    const int futureCount = tracker.snapshot(nowNs + delayNs, futureViews_.data(), kMaxTracks);
    const TrackView* body = &nowViews_[chosen];
    for (int i = 0; i < futureCount; ++i) {
        if (futureViews_[i].id == body->id) {
            body = &futureViews_[i];
            break;
        }
    }
    const TrackView* head = findHeadFor(*body, futureViews_.data(), futureCount, profile);
    const AimPoint aim = chooseAimPoint(*body, head, settings_.zone);

    pursuit->body = body;
    pursuit->errorX = aim.x - crosshairX_;
    pursuit->errorY = aim.y - crosshairY_;
    pursuit->distance = std::hypot(pursuit->errorX, pursuit->errorY);
    pursuit->movingShare = movingShareOf(*body);

    // The dead zone keeps the finger still when already on target. A moving target must be
    // followed closely, so the dead zone shrinks as the target's speed becomes certain.
    if (!std::isfinite(pursuit->errorX) || !std::isfinite(pursuit->errorY) ||
        !std::isfinite(body->height) || body->height <= 0.0f) {
        return false;
    }
    const float restingDeadzone = std::max(settings_.deadzoneMinPx, settings_.deadzoneBoxFraction * body->height);
    const float movingDeadzone = std::max(settings_.deadzoneMinPx, restingDeadzone * kMovingDeadzoneShare);
    pursuit->deadzone = lerp(restingDeadzone, movingDeadzone, pursuit->movingShare);
    return true;
}

AimOutput AimController::putFingerDown(int64_t nowNs, const Pursuit& pursuit) {
    if (pursuit.onTarget()) {
        endRun();   // nothing to do until the target moves, and the touch that follows is a new run
        return AimOutput();
    }
    if (nowNs < mayTouchAfterNs_) {
        return AimOutput();  // waiting after an ignored finger
    }
    // A finger put down again after reaching the edge of its circle carries on the run it was in: the time
    // the game has had to answer is counted from the first touch, not from this one.
    if (runStartNs_ == 0) {
        runStartNs_ = nowNs;
    }
    touching_ = true;
    previousStepX_ = 0.0f;
    previousStepY_ = 0.0f;
    fingerX_ = settings_.anchorX;
    fingerY_ = settings_.anchorY;
    return {AimAction::kTouchDown, fingerX_, fingerY_};
}

AimController::FingerStep AimController::planFingerStep(int64_t nowNs, const CameraResponse& response,
                                                        const Pursuit& pursuit, const PlayerInput& player,
                                                        float dt) {
    const TrackView& body = *pursuit.body;
    if (!std::isfinite(body.velocityX) || !std::isfinite(body.velocityY) ||
        !std::isfinite(response.gainX) || !std::isfinite(response.gainY)) {
        previousStepX_ = 0.0f;
        previousStepY_ = 0.0f;
        return FingerStep();
    }
    const float blindness = motion_->blindness(nowNs);
    // While scoped the scene moves faster per pixel of target motion (the same world speed is
    // more screen pixels at a zoom), so the finger must be allowed bigger steps and a stronger
    // recoil drag: both scale by the same 2.0 starting factor the reach and the detector's
    // region use. The speed cap below still bounds the overall motion.
    const float zoomScale = motion_->isScoped() ? kScopedFovScale : 1.0f;
    const float gainX = std::clamp(response.gainX, 0.05f, 100.0f);
    const float gainY = std::clamp(response.gainY, 0.05f, 100.0f);
    const float yDirection = response.invertY ? -1.0f : 1.0f;
    FingerStep step;

    // Feed-forward: a target running at speed v needs the scene to slide at v too, so the finger
    // is kept moving at v / gain even when the error is zero. Without it the aim would trail a
    // moving target by speed / (closing rate), several body widths at a run.
    // It leans on the camera's response being known, so it fades out while the camera cannot be watched.
    // It does not know whether the player's thumb is already turning the camera along with the target.
    // If it is, the two overshoot a little and the feedback below takes the excess back, which leaves the
    // assist helping a runner only a little, where it helps a strafing target a good deal.
    const float playerYield = lerp(1.0f, settings_.yieldWhileLooking, std::clamp(player.steering, 0.0f, 1.0f));
    const float followShare = pursuit.movingShare * std::clamp(0.5f + settings_.strength, 0.0f, 1.0f) * (1.0f - blindness) * playerYield;
    step.x += body.velocityX / gainX * dt * followShare;
    step.y += body.velocityY / gainY * dt * followShare * yDirection;

    // Feedback: close a fraction of the remaining error. It aims at the edge of the dead zone, not
    // its centre, so the finger comes to rest instead of twitching.
    if (!pursuit.onTarget()) {
        const float shrink = (pursuit.distance - pursuit.deadzone) / pursuit.distance;
        const float strength = settings_.strength * playerYield;
        const float timeConstant =
            lerp(kSlowestTimeConstantS, kFastestTimeConstantS, std::pow(std::clamp(strength, 0.0f, 1.0f), 0.7f));
        const float closing = (1.0f - std::exp(-dt / timeConstant)) * stability_ * (1.0f - kBlindClosingLoss * blindness);
        step.x += pursuit.errorX * shrink / gainX * closing;
        step.y += pursuit.errorY * shrink / gainY * closing * yDirection;
    }

    // Recoil control: a steady downward drag on the finger while firing on a target, to counter the
    // view's upward climb. The game's muzzle flash blinds the scene while shooting, so the climb cannot
    // be measured then and the feedback above cannot answer it; this open-loop pull does, at a rate
    // the player tunes per weapon. It pulls only while shooting: the player holding the fire button
    // (the helper says so once the button's place is set) or the trigger bot's finger being down.
    // Pulling whenever a target was held, as it used to, dragged the aim below a target the player
    // was only watching. Through a scope the climb is several times larger on screen, so a scope has
    // its own rate. Both are off (0) by default, so nothing changes until the player sets them.
    const bool shooting = player.firing || triggerDown_;
    const bool scoped = motion_->isScoped();
    const float settingPxS = scoped ? settings_.recoilControlScopedPxS : settings_.recoilControlPxS;
    const float recoilPxS = settings_.recoilAutoLearn
                                ? recoilLearner_.rate(scoped ? RecoilLearner::kScoped : RecoilLearner::kHipfire, settingPxS)
                                : settingPxS;
    if (shooting && recoilPxS > 0.0f) {
        step.y += recoilPxS * dt * yDirection;
    }

    // A speed limit keeps a big error from becoming a sudden flick.
    const float speedShare = lerp(kMinSpeedShare, 1.0f, std::clamp(settings_.strength, 0.0f, 1.0f));
    float allowed = settings_.maxFingerSpeedPxS * speedShare * dt;

    // While the camera's response is not known well, only a little finger travel may be on its
    // way at a time. A wrong guess then costs a small overshoot instead of a swing, and the
    // first small move shows how the camera really answers.
    float pendingX = 0.0f;
    float pendingY = 0.0f;
    motion_->unseenFinger(&pendingX, &pendingY);
    if (!std::isfinite(pendingX) || !std::isfinite(pendingY)) {
        return FingerStep();
    }
    const float room = std::max(0.0f, travelCapFor(motion_->confidence(), blindness) - std::hypot(pendingX, pendingY));
    allowed = std::min(allowed, room);

    const float length = std::hypot(step.x, step.y);
    if (!std::isfinite(length) || !std::isfinite(allowed)) {
        return FingerStep();
    }
    if (length > allowed) {
        const float scale = length > 0.0f ? allowed / length : 0.0f;
        step.x *= scale;
        step.y *= scale;
    }

    // Independently damp acceleration on X and Y, then apply absolute per-update caps. Vertical
    // filtering is deliberately stronger, and no invalid detector/gain result can reach dispatch.
    // While scoped the caps scale by the zoom factor, so a vertical correction that needs 12 px
    // a step at 4x is not squeezed through the 6 px hipfire cap.
    step.x = stableAxisStep(step.x, previousStepX_, settings_.maxFingerStepXPx * zoomScale, settings_.smoothingTimeXS, dt);
    // While shooting, a downward step (against the climb) may be several times the usual vertical cap:
    // the cap is there to contain a jumpy box, and at its usual size it cannot keep up with a rifle's
    // climb through a scope, so the aim rose off the target. Upward steps keep the usual cap.
    const bool againstClimb = step.y * yDirection > 0.0f;
    const float capY = shooting && againstClimb ? settings_.maxFingerStepYPx * kShootingDownCapFactor
                                                 : settings_.maxFingerStepYPx;
    step.y = stableAxisStep(step.y, previousStepY_, capY * zoomScale, settings_.smoothingTimeYS, dt);
    previousStepX_ = pursuit.onTarget() ? 0.0f : step.x;
    previousStepY_ = pursuit.onTarget() ? 0.0f : step.y;
    return step;
}

AimOutput AimController::moveFinger(int64_t nowNs, float dt, const Pursuit& pursuit, FingerStep step) {
    // Keep the finger inside its allowed circle. Hitting the edge (or drifting far out while the
    // error is small) means the finger should be lifted and put back at the anchor.
    float newX = fingerX_ + step.x;
    float newY = fingerY_ + step.y;
    const float offsetX = newX - settings_.anchorX;
    const float offsetY = newY - settings_.anchorY;
    const float offset = std::hypot(offsetX, offsetY);
    const float radius = std::max(settings_.anchorRadiusPx, 1.0f);
    const bool hitEdge = offset > radius;
    if (hitEdge) {
        newX = settings_.anchorX + offsetX * radius / offset;
        newY = settings_.anchorY + offsetY * radius / offset;
    }
    const bool quiet = pursuit.distance < kQuietErrorBoxFraction * pursuit.body->height;
    if (hitEdge || (offset > kRecentreShare * radius && quiet)) {
        return lift();  // the next step puts the finger down at the anchor again
    }

    const float movedX = newX - fingerX_;
    const float movedY = newY - fingerY_;
    fingerX_ = newX;
    fingerY_ = newY;
    if (movedX == 0.0f && movedY == 0.0f) {
        return AimOutput();
    }

    // Tell everyone who needs to know how the scene will slide because of this move.
    motion_->recordFinger(nowNs, static_cast<int64_t>(dt * 1e9f), movedX, movedY);
    return {AimAction::kTouchMove, fingerX_, fingerY_};
}

void AimController::forgetSwinging() {
    crossingCount_ = 0;
    sideX_ = 0;
    sideY_ = 0;
}

void AimController::watchForSwinging(int64_t nowNs, float dt, const Pursuit& pursuit) {
    // A different target restarts the watch: the first error to a new target says nothing about swinging.
    if (pursuit.body->id != swingTrackId_) {
        swingTrackId_ = pursuit.body->id;
        forgetSwinging();
    }

    // The aim swings when the error flips from one side of the target to the other, by a clear
    // margin each time, again and again. Crossing the target once is just arriving at it.
    const float margin = std::max(kSwingMarginDeadzones * pursuit.deadzone, kSwingMarginBoxFraction * pursuit.body->height);
    const auto side = [margin](float error) { return error > margin ? 1 : (error < -margin ? -1 : 0); };
    bool crossed = false;
    const int sideX = side(pursuit.errorX);
    const int sideY = side(pursuit.errorY);
    if (sideX != 0) {
        crossed = crossed || (sideX_ != 0 && sideX != sideX_);
        sideX_ = sideX;
    }
    if (sideY != 0) {
        crossed = crossed || (sideY_ != 0 && sideY != sideY_);
        sideY_ = sideY;
    }

    // Keep the recent crossings only.
    int kept = 0;
    for (int i = 0; i < crossingCount_; ++i) {
        if (nsToSeconds(nowNs - crossingNs_[i]) <= kSwingWindowS) {
            crossingNs_[kept++] = crossingNs_[i];
        }
    }
    crossingCount_ = kept;
    if (crossed && crossingCount_ < kMaxCrossings) {
        crossingNs_[crossingCount_++] = nowNs;
        lastCrossingNs_ = nowNs;
    }

    if (crossingCount_ >= kSwingCrossings) {
        stability_ = std::max(kMinStability, stability_ * kSwingStabilityKeep);
        crossingCount_ = 0;
    } else if (nsToSeconds(nowNs - lastCrossingNs_) > kCalmBeforeRecoveryS) {
        stability_ = std::min(1.0f, stability_ + kStabilityRecoveryPerS * dt);
    }
}

}  // namespace aimbuddy
