#include <cmath>
#include <vector>

#include "core/model_profile.h"
#include "core/self_zone.h"
#include "simulated_game.h"
#include "test_harness.h"

using namespace simulation;

namespace {

/// The simulated game's screen: the crosshair sits at its centre (1200, 540).
constexpr float kScreenW = 2400.0f;
constexpr float kScreenH = 1080.0f;
/// Where the player's own character stands on that screen: low centre.
constexpr float kSelfX = 1200.0f;
constexpr float kSelfY = 648.0f;

/// A detection whose box centre sits at the given fractions of the screen.
Detection boxAt(float centreXF, float centreYF, float width, float height, ClassRole role) {
    Detection d;
    d.x = centreXF * kScreenW - width * 0.5f;
    d.y = centreYF * kScreenH - height * 0.5f;
    d.width = width;
    d.height = height;
    d.score = 0.85f;
    d.classId = role == ClassRole::kHead ? 1 : 0;
    return d;
}

/// The pipeline's own-character filter, as run() applies it: drops detections in the self
/// zone for a model with no ignore class (the simulated game's one-body profile).
void dropOwnCharacter(std::vector<Detection>* detections) {
    const ModelProfile profile = ModelProfile::defaultsFor(1);
    int kept = 0;
    for (size_t i = 0; i < detections->size(); ++i) {
        const Detection& d = (*detections)[i];
        if (!isOwnCharacter(d, profile.roleOf(d.classId), kScreenW, kScreenH)) {
            (*detections)[kept++] = d;
        }
    }
    detections->resize(kept);
}

/// A game with a real enemy standing still off to the side and the player's own character
/// glued to the low centre of the screen, as a body the detector reports every frame.
SimulatedGame::Truth truthWithSelf(bool filterOn) {
    SimulatedGame::Truth truth;
    truth.detectionLatencyMs = 40;
    truth.cameraPeriodMs = 33;
    FalseBox self;
    self.fixedToScreen = true;
    self.x = kSelfX;
    self.y = kSelfY;
    self.width = 120.0f;
    self.height = 260.0f;
    self.clipBottom = true;   // the body runs off the bottom of the scanned region, as in the app
    self.presence = 1.0f;
    truth.falseBoxes = {self};
    if (filterOn) {
        truth.filterDetections = dropOwnCharacter;
    }
    return truth;
}

/// True when the assist's lock is on the player's own character: a track near the self place
/// with the self's box (120x260). The real target's box is 60x180, and once the aim has
/// centred on it its centre sits 36 px from the self place — near in position, but not in
/// size — so position alone would mistake it for the player.
bool lockedOnSelf(SimulatedGame* game, float t) {
    const int64_t nowNs = SimulatedGame::clockAt(t);
    TrackView views[kMaxTracks];
    const int count = game->tracker().snapshot(nowNs, views, kMaxTracks);
    const int locked = game->controller().lockedTrackId();
    for (int i = 0; i < count; ++i) {
        if (views[i].id != locked) {
            continue;
        }
        return std::hypot(views[i].centerX - kSelfX, views[i].centerY - kSelfY) <= 60.0f && views[i].height >= 220.0f;
    }
    return false;
}

}  // namespace

TEST(self_zone_suppresses_a_head_in_the_zone) {
    CHECK(isOwnCharacter(boxAt(0.50f, 0.60f, 30.0f, 30.0f, ClassRole::kHead), ClassRole::kHead, kScreenW, kScreenH));
}

TEST(self_zone_keeps_a_head_above_the_zone) {
    CHECK(!isOwnCharacter(boxAt(0.50f, 0.40f, 30.0f, 30.0f, ClassRole::kHead), ClassRole::kHead, kScreenW, kScreenH));
}

TEST(self_zone_keeps_a_head_beside_the_zone) {
    CHECK(!isOwnCharacter(boxAt(0.20f, 0.60f, 30.0f, 30.0f, ClassRole::kHead), ClassRole::kHead, kScreenW, kScreenH));
    CHECK(!isOwnCharacter(boxAt(0.80f, 0.60f, 30.0f, 30.0f, ClassRole::kHead), ClassRole::kHead, kScreenW, kScreenH));
}

TEST(self_zone_keeps_a_box_on_the_zone_edge) {
    // The zone's edges are not the player: a target brushing the edge still aims.
    CHECK(!isOwnCharacter(boxAt(0.30f, 0.60f, 30.0f, 30.0f, ClassRole::kHead), ClassRole::kHead, kScreenW, kScreenH));
    CHECK(!isOwnCharacter(boxAt(0.70f, 0.60f, 30.0f, 30.0f, ClassRole::kHead), ClassRole::kHead, kScreenW, kScreenH));
    CHECK(!isOwnCharacter(boxAt(0.50f, 0.52f, 30.0f, 30.0f, ClassRole::kHead), ClassRole::kHead, kScreenW, kScreenH));
    CHECK(!isOwnCharacter(boxAt(0.50f, 0.75f, 30.0f, 30.0f, ClassRole::kHead), ClassRole::kHead, kScreenW, kScreenH));
}

TEST(self_zone_keeps_a_tall_whole_body_in_the_zone) {
    // Height alone does not make a body the player: an enemy the aim has centred on is tall
    // and low-centre too, and its body is whole inside the scanned region. Only the clip
    // separates it from the player.
    CHECK(!isOwnCharacter(boxAt(0.50f, 0.60f, 120.0f, 260.0f, ClassRole::kBody), ClassRole::kBody, kScreenW, kScreenH));
}

TEST(self_zone_suppresses_a_body_clipped_at_the_roi_bottom) {
    Detection body = boxAt(0.50f, 0.60f, 120.0f, 100.0f, ClassRole::kBody);
    body.clipFlags = kClipBottom;
    CHECK(isOwnCharacter(body, ClassRole::kBody, kScreenW, kScreenH));
}

TEST(self_zone_keeps_a_small_whole_body_in_the_zone) {
    // A distant enemy can stand in the same place; small and whole, it is not the player.
    CHECK(!isOwnCharacter(boxAt(0.50f, 0.60f, 120.0f, 100.0f, ClassRole::kBody), ClassRole::kBody, kScreenW, kScreenH));
}

TEST(self_zone_never_suppresses_an_ignore_class) {
    CHECK(!isOwnCharacter(boxAt(0.50f, 0.60f, 30.0f, 30.0f, ClassRole::kHead), ClassRole::kIgnore, kScreenW, kScreenH));
    CHECK(!isOwnCharacter(boxAt(0.50f, 0.60f, 120.0f, 260.0f, ClassRole::kBody), ClassRole::kIgnore, kScreenW, kScreenH));
}

TEST(self_zone_suppresses_nothing_without_a_screen) {
    CHECK(!isOwnCharacter(boxAt(0.50f, 0.60f, 30.0f, 30.0f, ClassRole::kHead), ClassRole::kHead, 0.0f, 0.0f));
}

TEST(profile_reports_whether_it_has_an_ignore_class) {
    CHECK(ModelProfile::parseRoles("body,head,ignore", 3).hasIgnoreClass());
    CHECK(!ModelProfile::parseRoles("head,body", 2).hasIgnoreClass());
    CHECK(!ModelProfile::parseRoles("body", 1).hasIgnoreClass());
    CHECK(!ModelProfile::defaultsFor(2).hasIgnoreClass());
    CHECK(!ModelProfile::defaultsFor(1).hasIgnoreClass());
    CHECK(!ModelProfile::parseRoles("", 2).hasIgnoreClass());
}

TEST(self_zone_never_locks_the_player) {
    SimulatedGame game(truthWithSelf(true), baseSettings(), stationary(300.0f, -150.0f), 1);
    bool lockedSelf = false;
    bool lockedAny = false;
    game.run(4.0f, [&](float t, float, float) {
        if (t < 1.0f) {
            return;
        }
        if (lockedOnSelf(&game, t)) {
            lockedSelf = true;
        }
        if (game.controller().lockedTrackId() >= 0) {
            lockedAny = true;
        }
    });
    CHECK(!lockedSelf);
    CHECK(lockedAny);   // the real enemy off to the side is still locked
}

TEST(without_the_filter_the_player_is_locked) {
    // The bug this fix removes: with no filter the closest, biggest, most confident box is
    // the player's own character, and the assist locks onto it.
    SimulatedGame game(truthWithSelf(false), baseSettings(), stationary(300.0f, -150.0f), 1);
    bool lockedSelf = false;
    game.run(4.0f, [&](float t, float, float) {
        if (t < 1.0f) {
            return;
        }
        if (lockedOnSelf(&game, t)) {
            lockedSelf = true;
        }
    });
    CHECK(lockedSelf);
}

TEST(self_zone_keeps_a_centred_enemy_locked) {
    // An enemy the aim has already centred on must stay a target: its head is at the
    // crosshair, above the zone, and its body is whole inside the scanned region.
    SimulatedGame::Truth truth;
    truth.filterDetections = dropOwnCharacter;
    SimulatedGame game(truth, baseSettings(), stationary(0.0f, 0.0f), 1);
    bool locked = false;
    game.run(4.0f, [&](float t, float, float) {
        if (t < 1.0f) {
            return;
        }
        if (game.controller().lockedTrackId() >= 0) {
            locked = true;
        }
    });
    CHECK(locked);
}

TEST(self_zone_releases_an_enemy_that_walks_out) {
    // Detections in the zone never reach the tracker, so a target that starts there has no
    // track; the moment it walks out, its detections arrive and it confirms in 3 hits.
    AimSettings settings = baseSettings();
    CameraMotion motion;
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, false);
    AimController controller(settings, &motion);
    controller.setCrosshair(1200.0f, 540.0f);
    Tracker tracker;
    const ModelProfile profile = ModelProfile::defaultsFor(1);   // one body class, no ignore class
    // The enemy stands where the player stands: centre (0.50, 0.60), clipped at the ROI bottom.
    Detection inZone = boxAt(0.50f, 0.60f, 120.0f, 260.0f, ClassRole::kBody);
    inZone.clipFlags = kClipBottom;
    for (int i = 0; i < 30; ++i) {
        Detection kept[1];
        int keptCount = 0;
        if (!isOwnCharacter(inZone, profile.roleOf(inZone.classId), kScreenW, kScreenH)) {
            kept[keptCount++] = inZone;
        }
        const int64_t nowNs = (1000 + i * 33) * kMs;
        tracker.update(kept, keptCount, nowNs, nullptr, nowNs);
        controller.step(nowNs, tracker, profile, PlayerInput());
        CHECK(controller.lockedTrackId() < 0);
    }
    // It walks out to (0.50, 0.30), above the zone: three detections confirm it.
    Detection outZone = boxAt(0.50f, 0.30f, 120.0f, 260.0f, ClassRole::kBody);
    for (int i = 30; i < 33; ++i) {
        const int64_t nowNs = (1000 + i * 33) * kMs;
        tracker.update(&outZone, 1, nowNs, nullptr, nowNs);
        controller.step(nowNs, tracker, profile, PlayerInput());
    }
    CHECK(controller.lockedTrackId() >= 0);
}
