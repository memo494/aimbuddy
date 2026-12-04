#ifndef AIMBUDDY_CORE_SCOPE_BUTTON_H
#define AIMBUDDY_CORE_SCOPE_BUTTON_H

#include <cstdint>

namespace aimbuddy {

/**
 * Whether the player is looking through a scope, told by their own presses on the game's scope
 * button rather than by the picture (which misses red dots and holo sights).
 *
 * Two ways the game can be set up, chosen by the player to match it:
 *  - Tap: each press opens or closes the scope. The touch helper counts the presses, so a tap
 *    shorter than one of its reports is still seen.
 *  - Hold: the scope is open while the button is held.
 *
 * In tap mode the game can close the scope by itself (reloading, sprinting, getting knocked); this
 * cannot see that and stays scoped until the next press. Hold mode does not have that problem.
 */
class ScopeButton {
public:
    enum Mode : int { kTap = 0, kHold = 1 };

    /// A fresh helper counts from zero again: the next report is taken as the starting count.
    void forgetCount() { haveCount_ = false; }

    /// Clears the state (the button was moved or forgotten, the assist was switched off).
    void reset() {
        haveCount_ = false;
        scoped_ = false;
    }

    /// One report from the helper. `fresh` says the report is recent enough to believe a held button.
    /// Returns whether the player is scoped now.
    bool update(int mode, bool held, uint16_t presses, bool fresh) {
        if (mode == kHold) {
            haveCount_ = true;
            lastPresses_ = presses;
            scoped_ = held && fresh;
            return scoped_;
        }
        if (!haveCount_) {
            haveCount_ = true;
            lastPresses_ = presses;
            return scoped_;
        }
        const uint16_t newPresses = static_cast<uint16_t>(presses - lastPresses_);
        lastPresses_ = presses;
        // A count that jumped far is a restarted helper or a lost report run, not hundreds of taps:
        // only its parity is not to be trusted, so it is taken as the new start.
        if (newPresses > 0 && newPresses < 32 && (newPresses & 1u) != 0) {
            scoped_ = !scoped_;
        }
        return scoped_;
    }

    bool scoped() const { return scoped_; }

private:
    bool haveCount_ = false;
    uint16_t lastPresses_ = 0;
    bool scoped_ = false;
};

}  // namespace aimbuddy

#endif  // AIMBUDDY_CORE_SCOPE_BUTTON_H
