#ifndef AIMBUDDY_CORE_AIM_DECISION_LOG_H
#define AIMBUDDY_CORE_AIM_DECISION_LOG_H

#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "aim_controller.h"

namespace aimbuddy {

/**
 * One aiming decision, end to end: what the controller saw on a step, what it decided to do
 * with the assist's finger, and what it asked of the fire finger.
 *
 * The aim loop fills one of these in after every step it carries out and hands it to
 * AimDecisionLogger. The fields are the ones the controller itself reports (its telemetry and
 * its output), plus the player's own input and the scoped state in use, so a logged decision
 * can be re-read later without guessing what the inputs were.
 */
struct AimDecision {
    int targetId = -1;        ///< The target being followed, or -1 for none (AimTelemetry::targetId).
    float errorX = 0.0f;      ///< From the crosshair to the aim point, screen pixels, as the controller judged it.
    float errorY = 0.0f;
    bool scoped = false;      ///< The player was looking through a scope (a zoom/crop state of the picture, not a detection).
    float steering = 0.0f;    ///< 0 to 1: how much the player was steering the camera themselves on this step.
    bool playerFiring = false;   ///< The player was holding the game's fire button.
    AimAction action = AimAction::kNone;   ///< What the controller did with the assist's finger.
    float fingerX = 0.0f;     ///< Where the assist's finger is after the step, display pixels.
    float fingerY = 0.0f;
    TriggerAction trigger = TriggerAction::kNone;   ///< What the controller asked of the fire finger.
};

/**
 * Turns the aim loop's decisions into lines for the session log.
 *
 * The controller decides many times a second, far more often than a log can hold, so this
 * keeps a line only when a decision changes something the last kept line had: the target, the
 * finger's action, the scoped state or the fire finger. A run of identical decisions — the
 * common case while the aim settles on one target — becomes one line, and the counts say how
 * many decisions each line stands for. Every decision is counted and the latest is kept, so
 * the numbers a later step wants (decisions a second, how long a lock was held) can be worked
 * out from the same record.
 *
 * Not thread safe: the aim loop owns it, like the controller itself.
 */
class AimDecisionLogger {
public:
    /**
     * Notes one decision. When it changes something the last noted decision had, writes a
     * one-line account of it into `line` (always null terminated) and returns true; otherwise
     * returns false and leaves `line` alone.
     */
    bool record(const AimDecision& decision, char* line, size_t lineSize) {
        latest_ = decision;
        ++count_;
        const bool noteworthy = !hasNoted_ || decision.targetId != lastNoted_.targetId ||
                                decision.action != lastNoted_.action ||
                                decision.scoped != lastNoted_.scoped ||
                                decision.trigger != lastNoted_.trigger;
        if (!noteworthy) {
            return false;
        }
        lastNoted_ = decision;
        hasNoted_ = true;
        ++notedCount_;
        format(decision, line, lineSize);
        return true;
    }

    /// How many decisions have been noted in total, noted and unnoted alike.
    int64_t count() const { return count_; }

    /// How many of them produced a line.
    int64_t notedCount() const { return notedCount_; }

    /// The most recent decision, whether it produced a line or not.
    const AimDecision& latest() const { return latest_; }

    /// Forgets everything, as at the start of a run: the next decision always produces a line.
    void reset() {
        hasNoted_ = false;
        lastNoted_ = AimDecision{};
        latest_ = AimDecision{};
        count_ = 0;
        notedCount_ = 0;
    }

private:
    /// Writes the one-line account: the target and the error first, then the state, then what was done.
    static void format(const AimDecision& decision, char* line, size_t lineSize) {
        char target[24];
        if (decision.targetId >= 0) {
            std::snprintf(target, sizeof(target), "target %d", decision.targetId);
        } else {
            std::snprintf(target, sizeof(target), "no target");
        }
        char action[48];
        switch (decision.action) {
            case AimAction::kTouchDown:
                std::snprintf(action, sizeof(action), "finger down at (%.0f, %.0f)", decision.fingerX, decision.fingerY);
                break;
            case AimAction::kTouchMove:
                std::snprintf(action, sizeof(action), "finger moved to (%.0f, %.0f)", decision.fingerX, decision.fingerY);
                break;
            case AimAction::kTouchUp:
                std::snprintf(action, sizeof(action), "finger up");
                break;
            case AimAction::kNone:
                std::snprintf(action, sizeof(action), "no move");
                break;
        }
        char steering[32] = "";
        if (decision.steering > 0.01f) {
            std::snprintf(steering, sizeof(steering), ", player steering %.0f%%", decision.steering * 100.0f);
        }
        const char* firing = decision.playerFiring ? ", player firing" : "";
        const char* trigger = decision.trigger == TriggerAction::kFireDown ? ", fire finger down"
                              : decision.trigger == TriggerAction::kFireUp ? ", fire finger up"
                                                                           : "";
        std::snprintf(line, lineSize, "Decision: %s, error %+.0f/%+.0f px, %s%s%s, %s%s", target, decision.errorX,
                      decision.errorY, decision.scoped ? "scoped" : "hip", steering, firing, action, trigger);
    }

    bool hasNoted_ = false;
    AimDecision lastNoted_{};
    AimDecision latest_{};
    int64_t count_ = 0;
    int64_t notedCount_ = 0;
};

}  // namespace aimbuddy

#endif  // AIMBUDDY_CORE_AIM_DECISION_LOG_H
