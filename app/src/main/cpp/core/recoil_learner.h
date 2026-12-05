#ifndef AIMBUDDY_CORE_RECOIL_LEARNER_H
#define AIMBUDDY_CORE_RECOIL_LEARNER_H

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace aimbuddy {

/**
 * Learns the recoil control rate from the player's own sprays, hipfire and scoped apart.
 *
 * Recoil control is an open-loop downward pull while shooting. The feedback that closes the aim
 * error is proportional: against a steady climb it settles with the target a constant distance
 * below the crosshair, and that leftover is exactly the climb the pull does not yet cover. So
 * while shooting on a target that holds still up and down, this averages how far the target sits
 * below the aim point (in finger pixels, so a scope's larger gain is taken out), and after each
 * stretch of shooting moves the rate a step towards cancelling it: integral action on the error
 * the feedback leaves. Target below the crosshair: pull more. Above: pull less.
 *
 * Small steps, bounded, and only from samples the caller vouches for (a fresh detection of the
 * locked target, not moving up or down by itself, the player's thumb not steering): a wrong
 * reading costs a few px/s, and the next sprays take it back.
 *
 * The player's slider stays in charge: a value set by hand (one that differs from the last one
 * this learner saw) replaces what was learned, and learning goes on from there.
 */
class RecoilLearner {
public:
    static constexpr int kHipfire = 0;
    static constexpr int kScoped = 1;

    /// How strongly a stretch's mean leftover (finger px) moves the rate (px/s): about the
    /// feedback's closing rate, halved, so a reading is followed half way.
    static constexpr float kLearnGainPerS = 3.0f;
    /// The most one stretch may move the rate, px/s.
    static constexpr float kMaxStepPxS = 25.0f;
    /// Samples before this long into a stretch are the aim still arriving, not the climb.
    static constexpr int64_t kSettleNs = 150'000'000;
    /// A stretch is applied every this long during a long spray, and at its end.
    static constexpr int64_t kStretchNs = 1'000'000'000;
    /// The shortest stretch worth learning from, and the fewest samples in it.
    static constexpr int64_t kMinStretchNs = 300'000'000;
    static constexpr int kMinSamples = 5;

    /// The rate to use now for a state, given the player's setting for it (see the class comment).
    float rate(int state, float settingPxS) {
        const int s = state == kScoped ? kScoped : kHipfire;
        // A setting that changed to something this learner never produced is the player's hand; one
        // that changed to a value it learned is its own, written back (perhaps a step or two behind,
        // since keeping it is slower than learning it).
        if (settingPxS != seenSetting_[s]) {
            seenSetting_[s] = settingPxS;
            if (!producedRecently(s, settingPxS)) {
                learned_[s] = settingPxS;
            }
        }
        return learned_[s];
    }

    /// One aim step. `sampleOk` says whether `fingerErrorY` (target below the aim point, finger px)
    /// may be learned from this step; `maxPxS` is the highest rate the state allows.
    void observe(int64_t nowNs, bool shooting, int state, bool sampleOk, float fingerErrorY, float maxPxS) {
        const int s = state == kScoped ? kScoped : kHipfire;
        if (!shooting) {
            finishStretch(nowNs, maxPxS);
            inBurst_ = false;
            return;
        }
        if (!inBurst_ || s != state_) {
            // A new spray, or the scope opened or closed in the middle of one: what came before
            // belongs to the other state's sensitivity, so it is dropped, not applied.
            inBurst_ = true;
            state_ = s;
            burstStartNs_ = nowNs;
            startStretch(nowNs);
        }
        if (nowNs - burstStartNs_ >= kSettleNs && sampleOk && std::isfinite(fingerErrorY)) {
            sum_ += fingerErrorY;
            ++samples_;
        }
        if (nowNs - stretchStartNs_ >= kStretchNs) {
            finishStretch(nowNs, maxPxS);
            startStretch(nowNs);
        }
    }

    /// True once after a learned rate changed, with both rates, so they can be kept in the settings.
    bool takeChange(float* hipfire, float* scoped) {
        if (!changed_) {
            return false;
        }
        changed_ = false;
        *hipfire = learned_[kHipfire];
        *scoped = learned_[kScoped];
        return true;
    }

    float learned(int state) const { return learned_[state == kScoped ? kScoped : kHipfire]; }

private:
    static constexpr int kProducedKept = 8;

    bool producedRecently(int s, float value) const {
        for (int i = 0; i < kProducedKept; ++i) {
            if (produced_[s][i] == value) {
                return true;
            }
        }
        return false;
    }

    void startStretch(int64_t nowNs) {
        stretchStartNs_ = nowNs;
        sum_ = 0.0f;
        samples_ = 0;
    }

    void finishStretch(int64_t nowNs, float maxPxS) {
        if (!inBurst_ || samples_ < kMinSamples || nowNs - std::max(stretchStartNs_, burstStartNs_ + kSettleNs) < kMinStretchNs) {
            samples_ = 0;
            sum_ = 0.0f;
            return;
        }
        const float mean = sum_ / static_cast<float>(samples_);
        const float step = std::clamp(kLearnGainPerS * mean, -kMaxStepPxS, kMaxStepPxS);
        const float before = learned_[state_];
        learned_[state_] = std::clamp(before + step, 0.0f, std::max(maxPxS, 0.0f));
        // Whole px/s, as the setting keeps it, so the value written back reads as the learner's own.
        learned_[state_] = std::round(learned_[state_]);
        if (learned_[state_] != before) {
            changed_ = true;
            produced_[state_][producedNext_[state_]] = learned_[state_];
            producedNext_[state_] = (producedNext_[state_] + 1) % kProducedKept;
        }
        samples_ = 0;
        sum_ = 0.0f;
    }

    float learned_[2] = {0.0f, 0.0f};
    float seenSetting_[2] = {-1.0f, -1.0f};   ///< The setting as last seen, to tell the player's changes apart.
    bool inBurst_ = false;
    int state_ = kHipfire;
    int64_t burstStartNs_ = 0;
    int64_t stretchStartNs_ = 0;
    float sum_ = 0.0f;
    int samples_ = 0;
    bool changed_ = false;
    float produced_[2][kProducedKept] = {{-1, -1, -1, -1, -1, -1, -1, -1}, {-1, -1, -1, -1, -1, -1, -1, -1}};
    int producedNext_[2] = {0, 0};
};

}  // namespace aimbuddy

#endif  // AIMBUDDY_CORE_RECOIL_LEARNER_H
