#include <cmath>
#include <string>
#include <vector>

#include "core/exclusion_zone.h"
#include "core/model_profile.h"
#include "settings/settings_store.h"
#include "simulated_game.h"
#include "test_harness.h"

using namespace aimbuddy;
using namespace simulation;

namespace {

/// The simulated game's screen: the crosshair sits at its centre (1200, 540).
constexpr float kScreenW = 2400.0f;
constexpr float kScreenH = 1080.0f;
/// The zone the tests draw: x 0.40-0.60, y 0.65-0.85 — low on the screen, where the player's own
/// character stands. It sits below where a centred enemy's box centre lands (0.50, ~0.57: the box
/// centre is 0.4 of the box height below the aim point), so a real enemy the aim has centred on
/// still locks — a zone drawn over the crosshair would eat it too, and that cost has its own test
/// below.
constexpr char kZoneText[] = "0.40,0.65,0.60,0.85";

/// A detection whose box centre sits at the given fractions of the screen.
Detection boxAt(float centreXF, float centreYF, float width, float height) {
    Detection d;
    d.x = centreXF * kScreenW - width * 0.5f;
    d.y = centreYF * kScreenH - height * 0.5f;
    d.width = width;
    d.height = height;
    d.score = 0.85f;
    d.classId = 0;
    return d;
}

int parseZone(const char* text, ExclusionZone* zones, int maxZones = kMaxExclusionZones) {
    return parseExclusionZones(text, zones, maxZones);
}

/// The pipeline's exclusion filter, as run() applies it: drops detections whose box centre sits
/// in the zone, in screen pixels.
int dropInZone(std::vector<Detection>* detections) {
    ExclusionZone zones[kMaxExclusionZones];
    const int count = parseZone(kZoneText, zones);
    int dropped = 0;
    const int kept = filterExclusionZones(detections->data(), static_cast<int>(detections->size()), zones, count,
                                          kScreenW, kScreenH, ModelProfile::defaultsFor(1), &dropped);
    detections->resize(static_cast<size_t>(kept));
    return dropped;
}

/// A game with a real enemy standing still off to the side and a box glued to the zone, as the
/// detector reports it every frame.
SimulatedGame::Truth truthWithZoneBox(bool filterOn) {
    SimulatedGame::Truth truth;
    truth.detectionLatencyMs = 40;
    truth.cameraPeriodMs = 33;
    FalseBox inZone;
    inZone.fixedToScreen = true;
    inZone.x = 1200.0f;
    inZone.y = 810.0f;
    inZone.width = 120.0f;
    inZone.height = 260.0f;
    inZone.presence = 1.0f;
    truth.falseBoxes = {inZone};
    if (filterOn) {
        truth.filterDetections = [](std::vector<Detection>* detections) { dropInZone(detections); };
    }
    return truth;
}

/// True when the assist's lock is on the box glued to the zone: a track near (1200, 810) with
/// that box's size (120x260). The real target's box is 60x180, and once the aim has centred on
/// it its centre sits far from the zone — near in size, but not in place — so size alone would
/// mistake it for the zone box.
bool lockedOnZoneBox(SimulatedGame* game, float t) {
    const int64_t nowNs = SimulatedGame::clockAt(t);
    TrackView views[kMaxTracks];
    const int count = game->tracker().snapshot(nowNs, views, kMaxTracks);
    const int locked = game->controller().lockedTrackId();
    for (int i = 0; i < count; ++i) {
        if (views[i].id != locked) {
            continue;
        }
        return std::hypot(views[i].centerX - 1200.0f, views[i].centerY - 810.0f) <= 60.0f && views[i].height >= 220.0f;
    }
    return false;
}

}  // namespace

TEST(exclusion_parse_one_zone) {
    ExclusionZone zones[kMaxExclusionZones];
    CHECK(parseZone("0.40,0.65,0.60,0.85", zones) == 1);
    CHECK_NEAR(zones[0].left, 0.40, 1e-6);
    CHECK_NEAR(zones[0].top, 0.65, 1e-6);
    CHECK_NEAR(zones[0].right, 0.60, 1e-6);
    CHECK_NEAR(zones[0].bottom, 0.85, 1e-6);
}

TEST(exclusion_parse_two_zones) {
    ExclusionZone zones[kMaxExclusionZones];
    CHECK(parseZone("0.10,0.10,0.20,0.20;0.70,0.70,0.90,0.90", zones) == 2);
    CHECK_NEAR(zones[1].left, 0.70, 1e-6);
    CHECK_NEAR(zones[1].bottom, 0.90, 1e-6);
}

TEST(exclusion_parse_empty_is_no_zone) {
    ExclusionZone zones[kMaxExclusionZones];
    CHECK(parseZone("", zones) == 0);
    CHECK(parseZone(";;;", zones) == 0);
}

TEST(exclusion_parse_damaged_entry_costs_only_itself) {
    ExclusionZone zones[kMaxExclusionZones];
    CHECK(parseZone("not-a-zone;0.40,0.65,0.60,0.85;0.1,0.2", zones) == 1);
    CHECK_NEAR(zones[0].left, 0.40, 1e-6);
}

TEST(exclusion_parse_backwards_zone_is_turned_around) {
    ExclusionZone zones[kMaxExclusionZones];
    CHECK(parseZone("0.60,0.85,0.40,0.65", zones) == 1);
    CHECK_NEAR(zones[0].left, 0.40, 1e-6);
    CHECK_NEAR(zones[0].bottom, 0.85, 1e-6);
}

TEST(exclusion_parse_numbers_are_brought_inside) {
    ExclusionZone zones[kMaxExclusionZones];
    CHECK(parseZone("-0.5,0.65,1.5,0.85", zones) == 1);
    CHECK_NEAR(zones[0].left, 0.0, 1e-6);
    CHECK_NEAR(zones[0].right, 1.0, 1e-6);
}

TEST(exclusion_parse_zero_area_zone_is_dropped) {
    ExclusionZone zones[kMaxExclusionZones];
    CHECK(parseZone("0.50,0.65,0.50,0.85", zones) == 0);
    CHECK(parseZone("0.40,0.75,0.60,0.75", zones) == 0);
}

TEST(exclusion_parse_guard_drops_a_zone_covering_most_of_the_screen) {
    ExclusionZone zones[kMaxExclusionZones];
    // 0.9 x 0.9 = 81% of the screen: treated as unset.
    CHECK(parseZone("0.05,0.05,0.95,0.95", zones) == 0);
    // 0.9 x 0.8 = 72%: kept.
    CHECK(parseZone("0.05,0.10,0.95,0.90", zones) == 1);
    // Exactly 80% is not more than 80%: kept.
    CHECK(parseZone("0.10,0.10,0.90,0.90", zones) == 1);
}

TEST(exclusion_format_round_trip) {
    ExclusionZone zones[kMaxExclusionZones];
    const int count = parseZone("0.40,0.65,0.60,0.85;0.10,0.10,0.20,0.20", zones);
    char text[128];
    CHECK(formatExclusionZones(zones, count, text, sizeof(text)) > 0);
    ExclusionZone again[kMaxExclusionZones];
    CHECK(parseZone(text, again) == 2);
    CHECK_NEAR(again[0].left, 0.40, 1e-4);
    CHECK_NEAR(again[1].bottom, 0.20, 1e-4);
}

TEST(exclusion_centre_inside_is_in) {
    ExclusionZone zones[kMaxExclusionZones];
    const int count = parseZone(kZoneText, zones);
    CHECK(isInExclusionZone(boxAt(0.50f, 0.75f, 60.0f, 180.0f), ClassRole::kBody, zones, count, kScreenW, kScreenH));
    CHECK(isInExclusionZone(boxAt(0.41f, 0.66f, 30.0f, 30.0f), ClassRole::kBody, zones, count, kScreenW, kScreenH));
    CHECK(isInExclusionZone(boxAt(0.59f, 0.84f, 30.0f, 30.0f), ClassRole::kBody, zones, count, kScreenW, kScreenH));
}

TEST(exclusion_centre_outside_is_out) {
    ExclusionZone zones[kMaxExclusionZones];
    const int count = parseZone(kZoneText, zones);
    CHECK(!isInExclusionZone(boxAt(0.20f, 0.75f, 60.0f, 180.0f), ClassRole::kBody, zones, count, kScreenW, kScreenH));
    CHECK(!isInExclusionZone(boxAt(0.80f, 0.75f, 60.0f, 180.0f), ClassRole::kBody, zones, count, kScreenW, kScreenH));
    CHECK(!isInExclusionZone(boxAt(0.50f, 0.30f, 60.0f, 180.0f), ClassRole::kBody, zones, count, kScreenW, kScreenH));
    CHECK(!isInExclusionZone(boxAt(0.50f, 0.90f, 60.0f, 180.0f), ClassRole::kBody, zones, count, kScreenW, kScreenH));
    // Where a centred enemy's box centre lands: above this low zone, so it still aims.
    CHECK(!isInExclusionZone(boxAt(0.50f, 0.57f, 60.0f, 180.0f), ClassRole::kBody, zones, count, kScreenW, kScreenH));
}

TEST(exclusion_centre_on_the_edge_is_out) {
    // The zone's edges are not inside it: a target brushing the edge still aims.
    ExclusionZone zones[kMaxExclusionZones];
    const int count = parseZone(kZoneText, zones);
    CHECK(!isInExclusionZone(boxAt(0.40f, 0.75f, 30.0f, 30.0f), ClassRole::kBody, zones, count, kScreenW, kScreenH));
    CHECK(!isInExclusionZone(boxAt(0.60f, 0.75f, 30.0f, 30.0f), ClassRole::kBody, zones, count, kScreenW, kScreenH));
    CHECK(!isInExclusionZone(boxAt(0.50f, 0.65f, 30.0f, 30.0f), ClassRole::kBody, zones, count, kScreenW, kScreenH));
    CHECK(!isInExclusionZone(boxAt(0.50f, 0.85f, 30.0f, 30.0f), ClassRole::kBody, zones, count, kScreenW, kScreenH));
}

TEST(exclusion_box_overlapping_the_zone_is_kept_when_its_centre_is_out) {
    // Only the centre decides for a body: a wide box reaching into the zone still aims.
    // (A head hanging over the zone's top edge is the exception; see below.)
    ExclusionZone zones[kMaxExclusionZones];
    const int count = parseZone(kZoneText, zones);
    CHECK(!isInExclusionZone(boxAt(0.30f, 0.75f, 400.0f, 180.0f), ClassRole::kBody, zones, count, kScreenW, kScreenH));
}

/// The zone the user drew on the phone: x 0.32-0.66, top at y 0.57, down to the bottom of the
/// screen — around their own character, whose head sits just above its top edge.
constexpr char kUserZoneText[] = "0.32,0.57,0.66,1.00";

/// A head box at the given centre fractions, class 1 (a head in defaultsFor(2)).
Detection headAt(float centreXF, float centreYF, float width, float height) {
    Detection d = boxAt(centreXF, centreYF, width, height);
    d.classId = 1;
    return d;
}

TEST(exclusion_head_hanging_over_the_zone_top_is_dropped) {
    // The phone report: weak 25%/26% boxes on the player's own head and shoulders, their
    // centres just above the zone's top edge (~y 0.57), so the centre rule missed them and
    // the aim locked onto the player. A head whose bottom edge ends within the reach above
    // the top edge is dropped too.
    ExclusionZone zones[kMaxExclusionZones];
    const int count = parseZone(kUserZoneText, zones);
    // Bottom 577.5 px, 38 px (3.5% of the height) above the top edge at 615.6 px.
    CHECK(isInExclusionZone(headAt(0.45f, 0.50f, 70.0f, 75.0f), ClassRole::kHead, zones, count, kScreenW,
                            kScreenH));
    // Bottom 561 px, 54 px (5.0%) above the edge.
    CHECK(isInExclusionZone(headAt(0.45f, 0.485f, 70.0f, 75.0f), ClassRole::kHead, zones, count, kScreenW,
                            kScreenH));
    // A head far above the edge is not the player's: it still aims.
    CHECK(!isInExclusionZone(headAt(0.45f, 0.40f, 70.0f, 75.0f), ClassRole::kHead, zones, count, kScreenW,
                             kScreenH));
}

TEST(exclusion_body_hanging_over_the_zone_top_still_aims) {
    // The head rule is heads only: a body in the same place is a real enemy standing where the
    // player stands, and the aim locks onto bodies.
    ExclusionZone zones[kMaxExclusionZones];
    const int count = parseZone(kUserZoneText, zones);
    CHECK(!isInExclusionZone(boxAt(0.45f, 0.50f, 70.0f, 75.0f), ClassRole::kBody, zones, count, kScreenW,
                             kScreenH));
}

TEST(exclusion_centred_enemy_is_not_dropped_by_the_head_rule) {
    // A real enemy the aim has centred on, against the user's zone (top 0.57): its box centre
    // sits 72 px below the crosshair, just above the top edge, and its bottom far below it —
    // so neither the centre rule nor the head rule touches its body, and the lock holds.
    ExclusionZone zones[kMaxExclusionZones];
    const int count = parseZone(kUserZoneText, zones);
    const ModelProfile profile = ModelProfile::defaultsFor(2);
    Detection enemy = boxAt(0.50f, (540.0f + 72.0f) / kScreenH, 120.0f, 220.0f);
    CHECK(!isInExclusionZone(enemy, profile.roleOf(enemy.classId), zones, count, kScreenW, kScreenH));
    // The same enemy's head is dropped by the head rule — by design: the aim point then falls
    // back to the body's own estimate instead of the measured head, and the lock itself, which
    // is on the body, is untouched.
    Detection enemyHead = headAt(0.50f, 0.485f, 60.0f, 65.0f);
    CHECK(isInExclusionZone(enemyHead, profile.roleOf(enemyHead.classId), zones, count, kScreenW, kScreenH));
}

TEST(exclusion_filter_drops_the_hanging_head_and_keeps_the_centred_enemy) {
    // The whole filter on one batch, as the pipeline runs it: the player's head above the zone
    // top goes, the centred enemy's body stays, and a head far above the zone stays too.
    ExclusionZone zones[kMaxExclusionZones];
    const int count = parseZone(kUserZoneText, zones);
    const ModelProfile profile = ModelProfile::defaultsFor(2);
    Detection detections[3] = {headAt(0.45f, 0.50f, 70.0f, 75.0f),
                               boxAt(0.50f, (540.0f + 72.0f) / kScreenH, 120.0f, 220.0f),
                               headAt(0.45f, 0.40f, 70.0f, 75.0f)};
    int dropped = -1;
    const int kept = filterExclusionZones(detections, 3, zones, count, kScreenW, kScreenH, profile, &dropped);
    CHECK(kept == 2);
    CHECK(dropped == 1);
    CHECK_NEAR(detections[0].x + 0.5f * detections[0].width, 0.50f * kScreenW, 1.0f);
    CHECK_NEAR(detections[1].x + 0.5f * detections[1].width, 0.45f * kScreenW, 1.0f);
}

TEST(exclusion_nothing_without_zones_or_a_screen) {
    ExclusionZone zones[kMaxExclusionZones];
    const int count = parseZone(kZoneText, zones);
    CHECK(!isInExclusionZone(boxAt(0.50f, 0.75f, 30.0f, 30.0f), ClassRole::kBody, zones, 0, kScreenW, kScreenH));
    CHECK(!isInExclusionZone(boxAt(0.50f, 0.75f, 30.0f, 30.0f), ClassRole::kBody, nullptr, 0, kScreenW, kScreenH));
    CHECK(!isInExclusionZone(boxAt(0.50f, 0.75f, 30.0f, 30.0f), ClassRole::kBody, zones, count, 0.0f, 0.0f));
}

TEST(exclusion_filter_drops_only_the_boxes_inside) {
    ExclusionZone zones[kMaxExclusionZones];
    const int count = parseZone(kZoneText, zones);
    Detection detections[4] = {boxAt(0.50f, 0.75f, 60.0f, 180.0f), boxAt(0.20f, 0.30f, 60.0f, 180.0f),
                               boxAt(0.55f, 0.80f, 30.0f, 30.0f), boxAt(0.80f, 0.20f, 60.0f, 180.0f)};
    int dropped = -1;
    const int kept = filterExclusionZones(detections, 4, zones, count, kScreenW, kScreenH,
                                          ModelProfile::defaultsFor(1), &dropped);
    CHECK(kept == 2);
    CHECK(dropped == 2);
    CHECK_NEAR(detections[0].x + 0.5f * detections[0].width, 0.20f * kScreenW, 1.0f);
    CHECK_NEAR(detections[1].x + 0.5f * detections[1].width, 0.80f * kScreenW, 1.0f);
}

TEST(exclusion_filter_keeps_everything_when_no_zone_is_set) {
    Detection detections[2] = {boxAt(0.50f, 0.75f, 60.0f, 180.0f), boxAt(0.20f, 0.30f, 60.0f, 180.0f)};
    int dropped = -1;
    CHECK(filterExclusionZones(detections, 2, nullptr, 0, kScreenW, kScreenH, ModelProfile::defaultsFor(1),
                               &dropped) == 2);
    CHECK(dropped == 0);
}

TEST(exclusion_settings_survive_a_round_trip) {
    Settings original;
    original.exclusionZoneEnabled = true;
    original.exclusionZones = "0.40,0.65,0.60,0.85;0.10,0.10,0.20,0.20";
    const Settings loaded = SettingsStore::parse(SettingsStore::serialize(original));
    CHECK(loaded.exclusionZoneEnabled);
    CHECK(loaded.exclusionZones == "0.40,0.65,0.60,0.85;0.10,0.10,0.20,0.20");
}

TEST(exclusion_settings_default_to_no_zone) {
    const Settings loaded = SettingsStore::parse("");
    CHECK(!loaded.exclusionZoneEnabled);
    CHECK(loaded.exclusionZones.empty());
}

TEST(exclusion_zone_never_locks_a_box_inside_it) {
    SimulatedGame game(truthWithZoneBox(true), baseSettings(), stationary(300.0f, -150.0f), 1);
    bool lockedZone = false;
    bool lockedAny = false;
    game.run(4.0f, [&](float t, float, float) {
        if (t < 1.0f) {
            return;
        }
        if (lockedOnZoneBox(&game, t)) {
            lockedZone = true;
        }
        if (game.controller().lockedTrackId() >= 0) {
            lockedAny = true;
        }
    });
    CHECK(!lockedZone);
    CHECK(lockedAny);   // the real enemy off to the side is still locked
}

TEST(without_the_filter_the_zone_box_is_locked) {
    // The control: with no filter the box glued to the zone is a target like any other.
    SimulatedGame game(truthWithZoneBox(false), baseSettings(), stationary(300.0f, -150.0f), 1);
    bool lockedZone = false;
    game.run(4.0f, [&](float t, float, float) {
        if (t < 1.0f) {
            return;
        }
        if (lockedOnZoneBox(&game, t)) {
            lockedZone = true;
        }
    });
    CHECK(lockedZone);
}

TEST(exclusion_zone_releases_an_enemy_that_walks_out) {
    // Detections in the zone never reach the tracker, so a target that starts there has no
    // track; the moment it walks out, its detections arrive and it confirms in 3 hits.
    AimSettings settings = baseSettings();
    CameraMotion motion;
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, false);
    AimController controller(settings, &motion);
    controller.setCrosshair(1200.0f, 540.0f);
    Tracker tracker;
    // The enemy stands in the zone: centre (0.50, 0.75).
    Detection inZone = boxAt(0.50f, 0.75f, 120.0f, 260.0f);
    for (int i = 0; i < 30; ++i) {
        std::vector<Detection> batch = {inZone};
        dropInZone(&batch);
        const int64_t nowNs = (1000 + i * 33) * kMs;
        tracker.update(batch.data(), static_cast<int>(batch.size()), nowNs, nullptr, nowNs);
        controller.step(nowNs, tracker, ModelProfile::defaultsFor(1), PlayerInput());
        CHECK(controller.lockedTrackId() < 0);
    }
    // It walks out to (0.50, 0.30), above the zone: three detections confirm it.
    Detection outZone = boxAt(0.50f, 0.30f, 120.0f, 260.0f);
    for (int i = 30; i < 33; ++i) {
        const int64_t nowNs = (1000 + i * 33) * kMs;
        tracker.update(&outZone, 1, nowNs, nullptr, nowNs);
        controller.step(nowNs, tracker, ModelProfile::defaultsFor(1), PlayerInput());
    }
    CHECK(controller.lockedTrackId() >= 0);
}

TEST(exclusion_zone_over_the_crosshair_eats_a_centred_enemy) {
    // The cost of the centre rule, measured: a zone drawn over the crosshair also drops a real
    // enemy, because once the aim has centred on it the enemy's box centre sits 72 px below the
    // crosshair — inside the zone. The lock forms while the enemy is still off-centre, then dies
    // as the aim closes on it and never comes back while the aim sits there. The editor's hint
    // says to draw the zone low, where the player's own character stands.
    SimulatedGame::Truth truth;
    truth.detectionLatencyMs = 40;
    truth.cameraPeriodMs = 33;
    truth.filterDetections = [](std::vector<Detection>* detections) {
        ExclusionZone zones[kMaxExclusionZones];
        const int count = parseExclusionZones("0.40,0.50,0.60,0.70", zones, kMaxExclusionZones);
        int dropped = 0;
        const int kept = filterExclusionZones(detections->data(), static_cast<int>(detections->size()), zones, count,
                                              kScreenW, kScreenH, ModelProfile::defaultsFor(1), &dropped);
        detections->resize(static_cast<size_t>(kept));
    };
    SimulatedGame game(truth, baseSettings(), stationary(300.0f, -150.0f), 1);
    bool lockedLate = false;
    game.run(4.0f, [&](float t, float, float) {
        if (t >= 3.0f && game.controller().lockedTrackId() >= 0) {
            lockedLate = true;
        }
    });
    CHECK(!lockedLate);
    // The control, with no zone at all: the same enemy holds its lock to the end.
    SimulatedGame::Truth plain;
    plain.detectionLatencyMs = 40;
    plain.cameraPeriodMs = 33;
    SimulatedGame control(plain, baseSettings(), stationary(300.0f, -150.0f), 1);
    bool controlLockedLate = false;
    control.run(4.0f, [&](float t, float, float) {
        if (t >= 3.0f && control.controller().lockedTrackId() >= 0) {
            controlLockedLate = true;
        }
    });
    CHECK(controlLockedLate);
}
