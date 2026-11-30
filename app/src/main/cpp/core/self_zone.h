#ifndef AIMBUDDY_CORE_SELF_ZONE_H
#define AIMBUDDY_CORE_SELF_ZONE_H

#include "model_profile.h"
#include "tracker.h"

namespace aimbuddy {

/// Where the player's own character stands in a third-person game, as fractions of the screen:
/// low centre, where the head sits and the body runs down out of what the detector sees.
/// From the training side's own-place rule (training/universal/own_character.py), narrowed to
/// what the runtime can see: the detector only looks at a square around the screen centre, so
/// the body it sees is cut off at that square's bottom edge and its visible height is small.
constexpr float kSelfZoneLeft = 0.30f;
constexpr float kSelfZoneRight = 0.70f;
constexpr float kSelfZoneTop = 0.52f;
constexpr float kSelfZoneBottom = 0.75f;

/// A body in the zone counts as the player's own only when it is cut off at the bottom of
/// the scanned region. Height alone cannot tell them apart: an enemy the aim has already
/// centred on is tall and low-centre too, so a height test would drop the very target the aim
/// just closed on and the lock would die. Only the clip separates them — the player's own body
/// runs off the bottom of the region, while an aimed enemy's body is whole inside it. (A very
/// close enemy whose body also runs off the bottom is suppressed too; that is the accepted
/// miss — no aim while someone stands exactly where the player stands.) Heads have no such
/// test: the head is what the aim lands on, and a head in the zone is the player often enough
/// that the miss is cheaper than the lock.

/// True when a detection in screen pixels is the player's own character rather than a target.
///
/// The box centre must sit strictly inside the zone: a box exactly on its edge is not the
/// player, so a target brushing the zone's edge still aims. Detections of an ignore class are
/// never the player's own to suppress here — the model itself already keeps them out of the
/// aim, so the zone rule must not run on top of it. A screen of no size suppresses nothing.
inline bool isOwnCharacter(const Detection& detection, ClassRole role, float screenWidth, float screenHeight) {
    if (role == ClassRole::kIgnore || screenWidth <= 0.0f || screenHeight <= 0.0f) {
        return false;
    }
    const float centreX = (detection.x + 0.5f * detection.width) / screenWidth;
    const float centreY = (detection.y + 0.5f * detection.height) / screenHeight;
    const bool inZone = centreX > kSelfZoneLeft && centreX < kSelfZoneRight && centreY > kSelfZoneTop &&
                        centreY < kSelfZoneBottom;
    if (!inZone) {
        return false;
    }
    if (role == ClassRole::kHead) {
        return true;
    }
    return (detection.clipFlags & kClipBottom) != 0;
}

}  // namespace aimbuddy

#endif  // AIMBUDDY_CORE_SELF_ZONE_H
