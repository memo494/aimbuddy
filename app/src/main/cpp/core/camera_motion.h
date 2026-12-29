#ifndef AIMBUDDY_CORE_CAMERA_MOTION_H
#define AIMBUDDY_CORE_CAMERA_MOTION_H

#include <atomic>
#include <cstdint>
#include <mutex>

#include "camera_response.h"
#include "ego_motion.h"
#include "finger_log.h"
#include "measured_motion.h"
#include "response_estimator.h"

namespace aimbuddy {

/**
 * Everything the app knows about how the camera is moving, in one place.
 *
 * It answers one question for the tracker and the aim controller: how far did the whole scene
 * slide across the screen between two instants? Time that was captured is answered from what was
 * measured on the captured frames. Time after the newest captured frame is answered from the
 * assist's own recent finger moves and the camera's learned response to them, which is how the
 * aim can account for moves that are on their way and not yet visible.
 *
 * It also learns the response (see ResponseEstimator) and hands out the best current figures.
 *
 * The response is kept twice over: once for aiming without a scope and once for aiming through
 * one. Looking through a scope changes how far the scene slides per finger pixel, so one learned
 * gain cannot serve both — after scoping in, a single gain has to be re-learned blind over a few
 * seconds, and the aim lags or swings for all of them. Each state keeps its own learned response
 * and its own estimator, and switching between them is immediate: the scoped gain the last
 * scope-in taught is the one the next scope-in starts from.
 *
 * Safe to use from several threads.
 */
class CameraMotion final : public EgoMotion {
public:
    CameraMotion() = default;

    /**
     * Sets the figures to use before the camera has been measured, and whether to measure at all.
     * With learning off the prior is used as is, for a player who set the numbers by hand.
     * The prior starts both states: the scoped one has nothing of its own until it is measured.
     */
    void setPrior(const CameraResponse& prior, bool learn);

    /// Starts from figures learned in an earlier run, trusted as much as `confidence` says (0 to 1).
    void seed(const CameraResponse& earlier, float confidence);

    /// The same, for the scoped state: figures an earlier run learned while looking through a scope.
    void seedScoped(const CameraResponse& earlier, float confidence);

    /// Switch sights without blending estimator samples. Zero confidence starts from the prior.
    void replaceScoped(const CameraResponse& earlier, float confidence, int64_t nowNs);

    /// The response to plan with: the measured one when it can be trusted, the prior otherwise.
    /// It is the response of the state in use — hipfire, or scoped after setScoped(true).
    CameraResponse response() const;

    /// 0 to 1: how far response() can be trusted.
    float confidence() const;

    /// How many times a gain step has been declared and forgotten, over both states: a step
    /// the picture detector missed (a red-dot sight, a sensitivity change) is caught from the
    /// estimator's own misfit and the old statistics forgotten, so the gain can re-learn.
    uint64_t gainStepResets() const;

    /// When the last gain step was declared, in nanoseconds on the steady clock, or 0 when none
    /// has been: the step event, for the tracker side — a gain that is about to move makes the
    /// ego-motion subtraction wrong until it settles, so whoever reads this can allow for it.
    int64_t lastGainStepNs() const;

    /// True once the camera has been measured in this run or seeded from an earlier one.
    bool hasLearned() const;

    /**
     * Says whether the player is looking through a scope, from the picture probe: the dark ring
     * of a magnified scope. Switching states is immediate: each state keeps the response it
     * learned, so scoping in again starts from the scoped gain the last scope-in taught instead
     * of re-learning from the hipfire one. Switching to a state that has never learned anything
     * uses the prior until it is measured.
     */
    void setScoped(bool scoped);
    /// The same, from the player's presses on the game's scope button — the sights the picture
    /// never recognises (red dots and holo sights). The two sources are ORed: the button can
    /// only add scoped, never take it away. A placed button used to switch the picture check
    /// off entirely, so a player who placed it and never tapped it kept the hipfire gain — and
    /// the hipfire recoil rate — through a scope, because nothing ever said they were scoped.
    void setScopedByButton(bool scoped);
    bool isScoped() const;

    /// What each state has learned so far, and how far each can be trusted (0 when a state has
    /// never been measured or seeded, so its figures are only the prior and must not be kept).
    struct LearnedResponses {
        CameraResponse hipfire;
        float hipfireConfidence = 0.0f;
        CameraResponse scoped;
        float scopedConfidence = 0.0f;
    };
    LearnedResponses learnedResponses() const;

    /// Keep the observed slide for tracking, but do not learn sensitivity from the player's own swipe.
    void noteManualTurn(int64_t nowNs) { manualThroughNs_.store(nowNs, std::memory_order_relaxed); }

    /// Notes that the assist moved its finger by (dx, dy) pixels, evenly between sentNs and sentNs + spreadNs.
    void recordFinger(int64_t sentNs, int64_t spreadNs, float dx, float dy);

    /**
     * Adds the slide of the scene measured between two captured frames, in screen pixels.
     * `quality` (0 to 1) says how far to trust it; a measurement that is too poor is replaced by
     * what the response predicts, so the record never has gaps. The sample teaches the estimator
     * of the state in use, so hipfire measurements never move the scoped gain and the reverse.
     */
    void addMeasurement(int64_t fromNs, int64_t toNs, float dx, float dy, float quality);

    /// Finger travel in pixels that has been moved but whose effect no captured frame shows yet.
    void unseenFinger(float* dx, float* dy) const;

    /// Capture time of the newest measured frame, or 0 when nothing has been measured yet. A shift
    /// asked up to this instant is measured only, with no model or momentum extrapolation ahead of it.
    int64_t measuredUntilNs() const;

    /**
     * 0 to 1: how much of the last second the picture could not be compared between frames (a bare
     * sky, a scene too busy to read, no frames at all). While it is high, the camera's real answer
     * to the finger is unknown, and the figures in use are only a belief.
     */
    float blindness(int64_t nowNs) const;

    /// What the scene did in answer to the assist's finger over a stretch of time.
    enum class Answer {
        kUnknown,   ///< The finger moved too little, or the frames could not be compared well enough, to say.
        kAnswered,  ///< The scene slid with the finger.
        kIgnored,   ///< The finger moved a good way and the scene did not slide.
    };

    /**
     * Judges whether the scene answered the finger's net movement inside (fromNs, toNs]. Only slides
     * that were really seen count. Net movement is compared, not paths: the little jitter of a
     * measurement of a still picture cancels out, where a path would pile it up. When given,
     * `fingerPx` and `slidePx` receive the net travel of the finger and the net slide of the scene on
     * the axis the finger moved most along.
     */
    Answer fingerAnswered(int64_t fromNs, int64_t toNs, float* fingerPx = nullptr, float* slidePx = nullptr) const;

    void shiftBetween(int64_t fromNs, int64_t toNs, float* dx, float* dy) const override;

    /// Starts unscoped with a fresh motion history. Both learned responses stay.
    void clear();

private:
    void modelShift(int64_t fromNs, int64_t toNs, float* dx, float* dy) const;

    /// blindness() without taking the lock, for callers that already hold mutex_.
    float blindnessLocked(int64_t nowNs) const;

    /// How far the player's own turning carries the scene between two instants after the newest frame, going by how it was sliding just before.
    void playerMomentum(int64_t seenUntilNs, int64_t fromNs, int64_t toNs, float* dx, float* dy) const;
    void adopt(const ResponseEstimator::Estimate& estimate);

    /// What one state — hipfire (0) or scoped (1) — has learned about the camera's answer.
    struct State {
        CameraResponse current;       ///< The response to plan with in this state.
        ResponseEstimator estimator;  ///< What this state's measurements have taught so far.
        bool hasLearned = false;      ///< True once this state was measured or seeded in this run.
        float confidence = 0.0f;      ///< 0 to 1: how far this state's response can be trusted.
        int64_t lastEstimateNs = 0;   ///< When this state's estimate was last looked at.
        int64_t lastStepNs = 0;       ///< When this state's statistics were last forgotten for a gain step, or 0.
        uint64_t stepResets = 0;      ///< How many gain steps have been declared in this state.
        bool relearningAfterStep = false;   ///< True while the estimator rebuilds after a step reset.
        // RETUNE E5: the confidence the state held just before a step reset. While the
        // estimator rebuilds, confidence is held at this value (see adopt) instead of being
        // pulled down: the pull-down throttles the travel cap at the reversal just after the
        // reset, exactly when the aim needs the most travel.
        float confidenceBeforeStep = 0.0f;
    };

    /// Starts one state from figures learned in an earlier run. The caller must hold mutex_.
    static void seedState(State& state, const CameraResponse& earlier, float confidence, bool invertY);

    mutable std::mutex mutex_;
    std::atomic<int64_t> manualThroughNs_{0};
    FingerLog fingers_;
    MeasuredMotion measured_;

    CameraResponse prior_;
    State states_[2];   ///< 0 hipfire, 1 scoped.
    int64_t scopedSinceNs_ = 0;  ///< Reject late frames captured through the previous sight.
    int active_ = 0;    ///< Which state's response is in use.
    bool scopedByProbe_ = false;    ///< The picture probe says the player is scoped.
    bool scopedByButton_ = false;   ///< The scope button says the player is scoped.
    int64_t lastGainStepNs_ = 0;   ///< When the last gain step was declared, in either state, or 0.
    bool learn_ = true;
};

}  // namespace aimbuddy

#endif  // AIMBUDDY_CORE_CAMERA_MOTION_H
