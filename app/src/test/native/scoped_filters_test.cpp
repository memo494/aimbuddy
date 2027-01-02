#include <vector>

#include "core/exclusion_zone.h"
#include "core/model_profile.h"
#include "core/self_zone.h"
#include "test_harness.h"

using namespace aimbuddy;

namespace {

/// The screen the tests use: the crosshair sits at its centre (1200, 540).
constexpr float kScreenW = 2400.0f;
constexpr float kScreenH = 1080.0f;

/// The profile of a model with no ignore class of its own (class 0 body, class 1 head): the
/// case the pipeline's own-character rule is armed for.
const ModelProfile& selfLessProfile() {
    static const ModelProfile profile = ModelProfile::defaultsFor(2);
    return profile;
}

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

/// The player's own body: low centre, cut off at the bottom of the scanned region.
Detection selfBody() {
    Detection d = boxAt(0.50f, 0.68f, 140.0f, 300.0f, ClassRole::kBody);
    d.clipFlags = kClipBottom;
    return d;
}

/// The two filters of DetectionPipeline::run(), applied in the pipeline's order and under the
/// pipeline's conditions, as the fix leaves them: the own-character rule runs only while the
/// player is not scoped; the exclusion zone runs whenever it is enabled, scoped or not. The
/// zone is the standard player-drawn block over the own character (0.38,0.55)-(0.62,0.98).
void applyPipelineFilters(std::vector<Detection>* detections, bool scoped, bool ownCharacterOn, bool zoneOn) {
    const ModelProfile& profile = selfLessProfile();
    if (ownCharacterOn && !scoped) {
        int kept = 0;
        for (size_t i = 0; i < detections->size(); ++i) {
            const Detection& d = (*detections)[i];
            if (!isOwnCharacter(d, profile.roleOf(d.classId), kScreenW, kScreenH)) {
                (*detections)[kept++] = d;
            }
        }
        detections->resize(static_cast<size_t>(kept));
    }
    if (zoneOn) {
        const ExclusionZone zones[1] = {{0.38f, 0.55f, 0.62f, 0.98f}};
        const int kept = filterExclusionZones(detections->data(), static_cast<int>(detections->size()), zones, 1,
                                              kScreenW, kScreenH, profile, nullptr);
        detections->resize(static_cast<size_t>(kept));
    }
}

bool survives(std::vector<Detection> detections, bool scoped, bool ownCharacterOn, bool zoneOn) {
    applyPipelineFilters(&detections, scoped, ownCharacterOn, zoneOn);
    return detections.size() == 1;
}

}  // namespace

/// Gap (i): the exclusion zone used to switch off whenever the app believed the scope was
/// open. With the own-character rule off (the zone-alone setup), a box on the own character
/// must still be dropped while scoped, and a control enemy outside the zone must survive.
TEST(scoped_exclusion_zone_still_drops_box_on_character) {
    CHECK(survives({selfBody()}, true, false, true) == false);
    CHECK(survives({boxAt(0.10f, 0.50f, 120.0f, 260.0f, ClassRole::kBody)}, true, false, true) == true);
}

/// Gap (ii): the own-character rule used to drop any head whose centre fell in the self band,
/// with no scoped exception — including a real enemy head just below the crosshair while the
/// player aims through the scope. Scoped, that head must reach the tracker; unscoped, the
/// same head is still dropped as before.
TEST(scoped_centre_head_survives_own_character_rule) {
    const Detection enemyHead = boxAt(0.50f, 0.60f, 46.0f, 46.0f, ClassRole::kHead);
    CHECK(survives({enemyHead}, true, true, false) == true);
    CHECK(survives({enemyHead}, false, true, false) == false);
}

/// The two fixes interlock: with the scoped state stale (the scope closed, a signal stayed
/// up), the own-character rule stands down but the drawn zone still covers the character —
/// body and head alike — because the zone now runs while scoped too.
TEST(scoped_stale_state_character_still_covered_by_zone) {
    CHECK(survives({selfBody()}, true, true, true) == false);
    CHECK(survives({boxAt(0.50f, 0.60f, 46.0f, 46.0f, ClassRole::kHead)}, true, true, true) == false);
}

/// Unscoped behaviour is unchanged: with both filters on, the own character's body and head
/// are dropped, and an enemy standing outside both zones is untouched.
TEST(unscoped_self_still_dropped_with_both_filters_on) {
    CHECK(survives({selfBody()}, false, true, true) == false);
    CHECK(survives({boxAt(0.50f, 0.60f, 46.0f, 46.0f, ClassRole::kHead)}, false, true, true) == false);
    CHECK(survives({boxAt(0.85f, 0.35f, 120.0f, 260.0f, ClassRole::kBody)}, false, true, true) == true);
}
