#include "player_fingers.h"

#include <algorithm>
#include <cmath>

namespace aimbuddy::touch {

namespace {

/// Time constant of the smoothing of a finger's speed: it follows a change within about two of these.
constexpr float kRiseS = 0.020f;
constexpr float kFallS = 0.050f;
constexpr int64_t kReportIntervalNs = 8'000'000;

constexpr float kSecondsPerNs = 1e-9f;

}  // namespace

void PlayerFingers::reset() {
    trackCount_ = 0;
    lastReportNs_ = 0;
    activity_ = Activity();
}

void PlayerFingers::setScopeZone(float x, float y, float radiusPx) {
    const bool valid = std::isfinite(x) && std::isfinite(y) && std::isfinite(radiusPx) && radiusPx > 0.0f;
    scopeX_ = valid ? x : 0.0f;
    scopeY_ = valid ? y : 0.0f;
    scopeRadiusPx_ = valid ? radiusPx : 0.0f;
}

void PlayerFingers::setFireZone(float x, float y, float radiusPx) {
    const bool valid = std::isfinite(x) && std::isfinite(y) && std::isfinite(radiusPx) && radiusPx > 0.0f;
    fireX_ = valid ? x : 0.0f;
    fireY_ = valid ? y : 0.0f;
    fireRadiusPx_ = valid ? radiusPx : 0.0f;
}

/// The track a finger had at the last update, or nullptr for a finger that has only just come down.
const PlayerFingers::Track* PlayerFingers::findTrack(int32_t id) const {
    for (int t = 0; t < trackCount_; ++t) {
        if (tracks_[t].id == id) {
            return &tracks_[t];
        }
    }
    return nullptr;
}

/// Moves a track on to where its finger is now, bringing its speed towards the one the move shows.
PlayerFingers::Track PlayerFingers::advance(const Track& before, const Finger& finger, int64_t nowNs) {
    const int64_t spanNs = nowNs - before.sinceNs;
    if (spanNs <= 0) {
        return before;   // the same instant again: nothing has had time to move
    }
    const float seconds = static_cast<float>(spanNs) * kSecondsPerNs;
    const float instantPxS = std::hypot(finger.x - before.x, finger.y - before.y) / seconds;
    Track track = before;
    track.x = finger.x;
    track.y = finger.y;
    track.sinceNs = nowNs;
    const float smoothingS = instantPxS > before.speedPxS ? kRiseS : kFallS;
    track.speedPxS = before.speedPxS + (instantPxS - before.speedPxS) * (1.0f - std::exp(-seconds / smoothingS));
    return track;
}

bool PlayerFingers::reportDue(int64_t nowNs, int count) const {
    // Send a baseline even with no touches so the first scope tap can change the count.
    return lastReportNs_ == 0 || count != trackCount_ || (count > 0 && nowNs - lastReportNs_ >= kReportIntervalNs);
}

void PlayerFingers::update(int64_t nowNs, const Finger* fingers, int count, float displayWidth) {
    lastReportNs_ = nowNs;
    std::array<Track, kMaxFingers> next{};
    int nextCount = 0;
    for (int i = 0; i < count && nextCount < kMaxFingers; ++i) {
        const Finger& finger = fingers[i];
        const Track* before = findTrack(finger.id);
        if (before != nullptr) {
            next[nextCount++] = advance(*before, finger, nowNs);
        } else {
            // A finger that has just come down: on the fire button if it landed within its radius.
            bool onFire = fireRadiusPx_ > 0.0f && std::hypot(finger.x - fireX_, finger.y - fireY_) <= fireRadiusPx_;
            // The scope button is checked only for a finger not taken by the fire button, the nearer of the two
            // winning when the zones overlap.
            bool onScope = scopeRadiusPx_ > 0.0f && std::hypot(finger.x - scopeX_, finger.y - scopeY_) <= scopeRadiusPx_;
            if (onFire && onScope) {
                const bool scopeNearer = std::hypot(finger.x - scopeX_, finger.y - scopeY_) <
                                         std::hypot(finger.x - fireX_, finger.y - fireY_);
                onScope = scopeNearer;
                onFire = !scopeNearer;
            }
            if (onScope) {
                ++scopePresses_;
            }
            const bool left = finger.x < displayWidth * 0.5f;
            next[nextCount++] = Track{finger.id, finger.x, finger.y, nowNs, 0.0f, onFire, left, onScope};
        }
    }
    tracks_ = next;
    trackCount_ = nextCount;

    activity_ = Activity();
    activity_.fingersDown = trackCount_;
    activity_.scopePresses = scopePresses_;
    for (int t = 0; t < trackCount_; ++t) {
        // A fire finger dragged across the screen turns the camera in PUBG, so it still counts for speed.
        activity_.fireHeld = activity_.fireHeld || tracks_[t].onFire;
        activity_.scopeHeld = activity_.scopeHeld || tracks_[t].onScope;
        float& quickest = tracks_[t].left ? activity_.leftPxS : activity_.rightPxS;
        quickest = std::max(quickest, tracks_[t].speedPxS);
    }
}

}  // namespace aimbuddy::touch
