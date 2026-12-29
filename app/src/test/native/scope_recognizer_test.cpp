#include <array>
#include <cstdint>
#include <vector>
#include "core/scope_detect.h"
#include "core/scope_recognizer.h"
#include "core/scope_defaults.h"
#include "scope_probe_frames.h"
#include "test_harness.h"

using namespace aimbuddy;

namespace {
using Picture = std::array<uint8_t, 64 * 64>;
constexpr int64_t tick = 125'000'000;

Picture sight(int radius, int brightness = 165) {
    Picture image{};
    for (int y = 0; y < 64; ++y) {
        for (int x = 0; x < 64; ++x) {
            const int r2 = (x - 32) * (x - 32) + (y - 32) * (y - 32);
            const bool tube = r2 >= radius * radius && r2 < (radius + 7) * (radius + 7);
            image[y * 64 + x] = tube ? 18 : brightness;
        }
    }
    return image;
}

void teach(ScopeRecognizer& model, int slot, const Picture& image) {
    model.learn(slot, 0);
    CHECK(model.status(slot) == ScopeRecognizer::Status::kLearning);
    for (int i = 0; i < 6; ++i) model.observe(image.data(), slot > 1, (24 + i) * tick, false);
    CHECK(model.status(slot) == ScopeRecognizer::Status::kSaved);
}
}  // namespace

TEST(scope_samples_are_centred_and_ignore_padding_and_alpha) {
    constexpr int stride = 8 * 4 + 8;
    std::vector<uint8_t> rgba(stride * 8, 255);
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            for (int c = 0; c < 3; ++c) rgba[y * stride + x * 4 + c] = (y / 4) * 60 + (x / 4) * 20;
        }
    }
    uint8_t result[4] = {};
    sampleScopeSquare(rgba.data(), 8, stride, result, 2);
    CHECK(result[0] == 0 && result[1] == 20 && result[2] == 60 && result[3] == 80);
    sampleScopeSquare(rgba.data(), 8, 31, result, 2);
    CHECK(result[3] == 80);
}

TEST(sight_recognizer_waits_for_two_matches_and_rejects_ambiguous_sights) {
    ScopeRecognizer model;
    teach(model, 3, sight(18));
    teach(model, 4, sight(24));
    const auto darker = sight(18, 120);
    CHECK(model.observe(darker.data(), true, 32 * tick, true) == 0);
    CHECK(model.observe(darker.data(), true, 33 * tick, true) == 3);
    CHECK(model.observe(darker.data(), true, 34 * tick, false) == 0);
    teach(model, 5, sight(18));  // indistinguishable labels
    CHECK(model.observe(darker.data(), true, 35 * tick, true) == 0);
    CHECK(model.observe(darker.data(), true, 36 * tick, true) == 0);
    model.forget(5);
    CHECK(model.status(5) == ScopeRecognizer::Status::kEmpty);
    CHECK(model.observe(darker.data(), true, 37 * tick, true) == 0);
    CHECK(model.observe(darker.data(), true, 38 * tick, true) == 3);
    CHECK(model.observe(darker.data(), true, 50 * tick, true) == 0);
}

TEST(learning_a_sight_requires_valid_samples_and_preserves_an_earlier_template_on_failure) {
    ScopeRecognizer model;
    teach(model, 6, sight(21));
    const auto saved = model.library();
    Picture dark{};
    model.learn(6, 0);
    model.observe(dark.data(), false, 1 * tick, false);  // countdown
    CHECK(model.status(6) == ScopeRecognizer::Status::kLearning);
    model.observe(dark.data(), false, 24 * tick, false);
    CHECK(model.status(6) == ScopeRecognizer::Status::kFailed);
    CHECK(model.library() == saved);
    ScopeRecognizer other;
    other.load(saved);
    CHECK(other.status(6) == ScopeRecognizer::Status::kSaved);
    other.learn(1, 0);
    other.observe(dark.data(), false, 24 * tick, false);
    CHECK(other.status(1) == ScopeRecognizer::Status::kFailed);
    other.learn(9, 0);
    CHECK(other.status(9) == ScopeRecognizer::Status::kEmpty);
}

TEST(non_magnified_sights_cannot_match_a_magnified_ring) {
    ScopeRecognizer model;
    const auto dot = sight(8);
    teach(model, 1, dot);
    CHECK(model.observe(dot.data(), true, 32 * tick, true) == 0);
    CHECK(model.observe(dot.data(), true, 33 * tick, true) == 0);
    CHECK(model.observe(dot.data(), false, 34 * tick, true) == 0);
    CHECK(model.observe(dot.data(), false, 35 * tick, true) == 1);
}

TEST(bundled_templates_require_confirmation_and_do_not_recognize_hipfire) {
    ScopeRecognizer model;
    model.load(initialSights());
    CHECK(model.status(4) == ScopeRecognizer::Status::kSaved);
    CHECK(model.status(5) == ScopeRecognizer::Status::kSaved);
    for (int slot : {1, 2, 3, 6}) CHECK(model.status(slot) == ScopeRecognizer::Status::kEmpty);
    using namespace scope_probe_frames;
    int64_t now = 0;
    for (const auto* grey : {kHipfireTypical, kHipfireHard, kHipfireLetterboxed, kReddot}) {
        for (int i = 0; i < 3; ++i) {
            now += tick;
            CHECK(model.observe(grey, looksScopedProbe(grey, 64), now, true) == 0);
        }
    }
    CHECK(model.observe(kScoped6x, true, now + tick, true) == 0);
    CHECK(model.observe(kScoped6x, true, now + 2 * tick, true) == 5);
    CHECK(model.observe(kHipfireTypical, false, now + 3 * tick, true) == 5);
    CHECK(model.observe(kHipfireTypical, false, now + 4 * tick, true) == 0);
}

TEST(visual_scope_state_ignores_one_dark_frame_or_one_flash_even_in_manual_mode) {
    ScopeRecognizer model;
    const auto image = sight(20);
    model.observe(image.data(), true, tick, false);
    CHECK(!model.magnified());
    model.observe(image.data(), false, 2 * tick, false);
    model.observe(image.data(), true, 3 * tick, false);
    CHECK(!model.magnified());
    model.observe(image.data(), true, 4 * tick, false);
    CHECK(model.magnified());
    model.observe(image.data(), false, 5 * tick, false);
    CHECK(model.magnified());
    model.observe(image.data(), false, 6 * tick, false);
    CHECK(!model.magnified());
    model.observe(image.data(), true, 7 * tick, false);
    model.observe(image.data(), true, 16 * tick, false);
    CHECK(!model.magnified());
}

TEST(two_different_misses_release_a_stale_sight_without_selecting_an_unconfirmed_one) {
    ScopeRecognizer model;
    const auto a = sight(18);
    const auto b = sight(24);
    teach(model, 3, a);
    teach(model, 4, b);
    CHECK(model.observe(a.data(), true, 32 * tick, true) == 0);
    CHECK(model.observe(a.data(), true, 33 * tick, true) == 3);
    CHECK(model.observe(b.data(), true, 34 * tick, true) == 3);
    CHECK(model.observe(b.data(), false, 35 * tick, true) == 0);
    CHECK(model.observe(b.data(), true, 36 * tick, true) == 0);
    CHECK(model.observe(b.data(), true, 37 * tick, true) == 4);
}
