#ifndef AIMBUDDY_CORE_EXCLUSION_ZONE_H
#define AIMBUDDY_CORE_EXCLUSION_ZONE_H

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "model_profile.h"
#include "tracker.h"

namespace aimbuddy {

/// One place on the screen the detector never sees, as fractions of the display (0..1), so it
/// survives rotation and a change of resolution. The stored text holds one zone per ';' entry, so
/// a later zone is one more entry after a ';' — the list grows with no migration.
struct ExclusionZone {
    float left = 0.0f;
    float top = 0.0f;
    float right = 0.0f;
    float bottom = 0.0f;
};

/// How many zones the app keeps. One is all the editor draws today; the storage already holds more.
constexpr int kMaxExclusionZones = 8;

/// A zone covering more than this share of the screen is treated as unset: it would drop nearly
/// every target, and that is a mistake in drawing, not a zone.
constexpr float kExclusionZoneGuardFraction = 0.80f;

/// How far above a zone's top edge a head box may hang and still be dropped, as a share of the
/// screen height. The player's own head sits just above the rectangle drawn around their body:
/// its centre is above the top edge, so the centre rule misses it, and the aim locks onto it.
/// A head whose bottom edge ends within this reach above the top edge, in the zone's column, is
/// dropped too. Only heads: a body in the same place is a real enemy standing where the player
/// stands, and the aim locks onto bodies — dropping the head only moves the aim point to the
/// body's own estimate, it never loses the lock. A centred enemy's body is tall and its bottom
/// sits far below the top edge, so it is never caught here either.
constexpr float kExclusionZoneHeadReach = 0.08f;

/// True when the zone covers more than the guard share of the screen.
inline bool exclusionZoneCoversScreen(const ExclusionZone& zone) {
    const float width = zone.right - zone.left;
    const float height = zone.bottom - zone.top;
    if (width <= 0.0f || height <= 0.0f) {
        return false;
    }
    return width * height > kExclusionZoneGuardFraction;
}

/// Reads zones from "left,top,right,bottom;..." — one zone per ';', four numbers per zone. A
/// number outside 0..1 is brought inside; a zone drawn backwards is turned around; an entry that
/// is not four numbers, has no area, or covers more than the guard share is left out, so a
/// damaged line costs that one zone, not the rest. Returns how many zones were kept.
inline int parseExclusionZones(const char* text, ExclusionZone* zones, int maxZones) {
    if (text == nullptr || zones == nullptr || maxZones <= 0) {
        return 0;
    }
    int kept = 0;
    const char* p = text;
    while (*p != '\0' && kept < maxZones) {
        while (*p == ';' || *p == ' ' || *p == '\t') {
            ++p;
        }
        if (*p == '\0') {
            break;
        }
        float values[4];
        bool ok = true;
        for (int i = 0; i < 4; ++i) {
            char* end = nullptr;
            const float parsed = std::strtof(p, &end);
            if (end == p || !std::isfinite(parsed)) {
                ok = false;
                break;
            }
            values[i] = parsed;
            p = end;
            while (*p == ' ' || *p == '\t') {
                ++p;
            }
            if (i < 3) {
                if (*p != ',') {
                    ok = false;
                    break;
                }
                ++p;
                while (*p == ' ' || *p == '\t') {
                    ++p;
                }
            }
        }
        if (!ok) {
            while (*p != '\0' && *p != ';') {
                ++p;
            }
            continue;
        }
        ExclusionZone zone;
        zone.left = std::clamp(values[0], 0.0f, 1.0f);
        zone.top = std::clamp(values[1], 0.0f, 1.0f);
        zone.right = std::clamp(values[2], 0.0f, 1.0f);
        zone.bottom = std::clamp(values[3], 0.0f, 1.0f);
        if (zone.left > zone.right) {
            std::swap(zone.left, zone.right);
        }
        if (zone.top > zone.bottom) {
            std::swap(zone.top, zone.bottom);
        }
        if (zone.right - zone.left <= 0.0f || zone.bottom - zone.top <= 0.0f) {
            continue;   // no area: its centre can never sit inside it
        }
        if (exclusionZoneCoversScreen(zone)) {
            continue;   // the guard: treated as unset until the player draws a smaller one
        }
        zones[kept++] = zone;
    }
    return kept;
}

/// Writes zones back as "left,top,right,bottom;...", the text the settings file keeps. Returns
/// the characters written, not counting the terminator; 0 when there was no room for even one zone.
inline int formatExclusionZones(const ExclusionZone* zones, int zoneCount, char* out, int outSize) {
    if (out == nullptr || outSize <= 0) {
        return 0;
    }
    out[0] = '\0';
    int written = 0;
    for (int i = 0; i < zoneCount; ++i) {
        const int added = std::snprintf(out + written, static_cast<size_t>(outSize - written), "%s%.4f,%.4f,%.4f,%.4f",
                                        i > 0 ? ";" : "", zones[i].left, zones[i].top, zones[i].right, zones[i].bottom);
        if (added < 0 || added >= outSize - written) {
            out[written] = '\0';
            return written;
        }
        written += added;
    }
    return written;
}

/// True when a detection belongs to a zone and must be dropped. Two rules, either one drops it.
///
/// 1. Its box centre sits strictly inside a zone. A box exactly on a zone's edge is outside
///    it, so a target brushing the edge still aims — the same rule as the own-character zone.
/// 2. It is a head hanging over a zone's top edge: its bottom edge ends within
///    kExclusionZoneHeadReach above the top edge, in the zone's column. The player's own head
///    sits just above the rectangle drawn around their body, so the centre rule misses it —
///    and a head is all the aim needs to lock onto the player, since the body below it is
///    already dropped by the own-character rule. Only heads are caught here, because the aim
///    locks onto bodies: dropping a head only moves the aim point to the body's own estimate,
///    while dropping a body would lose a real enemy standing in the same place. A centred
///    enemy's body is tall with its bottom far below the top edge, so it is never caught.
///
/// A screen of no size keeps everything.
///
/// Why there is no "the box overlaps the zone a lot" rule: for a rectangle, more than half the
/// box's area inside a zone already means its centre is inside it, so such a rule adds
/// nothing at a bar that is safe — and at a lower bar it eats a centred enemy, whose box
/// overlaps the zone by about 46-48% (its centre sits ~72 px below the crosshair, just above
/// a zone top drawn at the player's head). The head rule above is the one that catches the
/// boxes the centre rule misses without touching a centred enemy.
inline bool isInExclusionZone(const Detection& detection, ClassRole role, const ExclusionZone* zones,
                              int zoneCount, float screenWidth, float screenHeight) {
    if (zones == nullptr || zoneCount <= 0 || screenWidth <= 0.0f || screenHeight <= 0.0f) {
        return false;
    }
    const float centreX = (detection.x + 0.5f * detection.width) / screenWidth;
    const float centreY = (detection.y + 0.5f * detection.height) / screenHeight;
    const float bottomY = detection.y + detection.height;
    for (int i = 0; i < zoneCount; ++i) {
        if (centreX > zones[i].left && centreX < zones[i].right && centreY > zones[i].top &&
            centreY < zones[i].bottom) {
            return true;
        }
        if (role == ClassRole::kHead) {
            const float gap = zones[i].top * screenHeight - bottomY;
            if (gap >= 0.0f && gap <= kExclusionZoneHeadReach * screenHeight && centreX > zones[i].left &&
                centreX < zones[i].right) {
                return true;
            }
        }
    }
    return false;
}

/// Drops the detections that belong to a zone, in place, and returns how many are left.
/// `droppedOut` counts how many were dropped, when given. A few comparisons per box: nothing
/// here allocates or reads a picture. `profile` says which class is a head, for the
/// hanging-over-the-top rule.
inline int filterExclusionZones(Detection* detections, int count, const ExclusionZone* zones, int zoneCount,
                                float screenWidth, float screenHeight, const ModelProfile& profile,
                                int* droppedOut) {
    int kept = 0;
    int dropped = 0;
    for (int i = 0; i < count; ++i) {
        if (isInExclusionZone(detections[i], profile.roleOf(detections[i].classId), zones, zoneCount, screenWidth,
                              screenHeight)) {
            ++dropped;
            continue;
        }
        detections[kept++] = detections[i];
    }
    if (droppedOut != nullptr) {
        *droppedOut = dropped;
    }
    return kept;
}

}  // namespace aimbuddy

#endif  // AIMBUDDY_CORE_EXCLUSION_ZONE_H
