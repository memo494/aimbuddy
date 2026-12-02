#include <cmath>
#include <cstdint>
#include <vector>

#include "core/scope_detect.h"
#include "scope_probe_frames.h"
#include "test_harness.h"

using namespace aimbuddy;

namespace {

constexpr int kSide = 256;

/// The probe the scope-circle check reads, downscaled to 64 by 64.
constexpr int kProbeSide = 64;

/// A grey probe of one brightness.
std::vector<uint8_t> greyProbe(int side, int value) {
    return std::vector<uint8_t>(static_cast<size_t>(side) * side, static_cast<uint8_t>(value));
}

/// A grey probe with a bright interior and a dark ring around it, the way a magnified scope
/// looks: the game through the lens inside, the scope's tube outside.
std::vector<uint8_t> ringProbe(int side) {
    std::vector<uint8_t> grey(static_cast<size_t>(side) * side);
    const float half = static_cast<float>(side) / 2.0f;
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            const float dx = static_cast<float>(x) - half + 0.5f;
            const float dy = static_cast<float>(y) - half + 0.5f;
            const float r = std::sqrt(dx * dx + dy * dy) / half;
            uint8_t value = 170;  // the game through the lens
            if (r >= 0.55f && r < 0.95f) {
                value = 20;  // the scope's tube
            } else if (r >= 0.95f) {
                value = 150;  // outside the tube, the game's edge
            }
            grey[static_cast<size_t>(y) * side + x] = value;
        }
    }
    return grey;
}

/// A picture filled with one brightness.
std::vector<uint8_t> flatFrame(int value) {
    std::vector<uint8_t> rgba(static_cast<size_t>(kSide) * kSide * 4);
    for (size_t i = 0; i < rgba.size(); i += 4) {
        rgba[i] = static_cast<uint8_t>(value);
        rgba[i + 1] = static_cast<uint8_t>(value);
        rgba[i + 2] = static_cast<uint8_t>(value);
        rgba[i + 3] = 255;
    }
    return rgba;
}

/// Sets one pixel of a frame to a brightness.
void setPixel(std::vector<uint8_t>& rgba, int x, int y, int value) {
    uint8_t* pixel = &rgba[(static_cast<size_t>(y) * kSide + x) * 4];
    pixel[0] = static_cast<uint8_t>(value);
    pixel[1] = static_cast<uint8_t>(value);
    pixel[2] = static_cast<uint8_t>(value);
}

}  // namespace

TEST(scope_detect_says_nothing_on_a_plain_or_dark_picture) {
    const std::vector<uint8_t> bright = flatFrame(160);
    CHECK(!looksScoped(bright.data(), kSide));
    const std::vector<uint8_t> dark = flatFrame(20);
    CHECK(!looksScoped(dark.data(), kSide));
    CHECK(!looksScoped(nullptr, kSide));
    CHECK(!looksScoped(bright.data(), 0));
    CHECK(!looksScoped(bright.data(), 16));
}

TEST(scope_detect_sees_the_vignette) {
    // Lit middle, near-black corners: the scope's dark ring.
    std::vector<uint8_t> frame = flatFrame(170);
    const int corner = kSide / 8;
    for (int y = 0; y < kSide; ++y) {
        for (int x = 0; x < kSide; ++x) {
            const bool inCorner = (x < corner || x >= kSide - corner) && (y < corner || y >= kSide - corner);
            if (inCorner) {
                setPixel(frame, x, y, 12);
            }
        }
    }
    CHECK(looksScoped(frame.data(), kSide));
}

TEST(scope_detect_does_not_read_a_dark_scene_as_a_vignette) {
    // Dark everywhere: corners and middle alike, so there is no ring to see.
    std::vector<uint8_t> frame = flatFrame(45);
    const int corner = kSide / 8;
    for (int y = 0; y < kSide; ++y) {
        for (int x = 0; x < kSide; ++x) {
            const bool inCorner = (x < corner || x >= kSide - corner) && (y < corner || y >= kSide - corner);
            if (inCorner) {
                setPixel(frame, x, y, 10);
            }
        }
    }
    CHECK(!looksScoped(frame.data(), kSide));
}

TEST(scope_detect_does_not_read_a_horizon_as_a_vignette) {
    // Bright sky above, dark ground below: two corners dark, two bright — no ring.
    std::vector<uint8_t> frame = flatFrame(170);
    for (int y = kSide / 2; y < kSide; ++y) {
        for (int x = 0; x < kSide; ++x) {
            setPixel(frame, x, y, 30);
        }
    }
    CHECK(!looksScoped(frame.data(), kSide));
}

TEST(scope_detect_sees_the_reticle) {
    // Lit scene with long dark lines crossing the whole view through the middle: the scope's reticle.
    std::vector<uint8_t> frame = flatFrame(165);
    for (int x = 0; x < kSide; ++x) {
        for (int d = -1; d <= 1; ++d) {
            setPixel(frame, x, kSide / 2 + d, 15);
        }
    }
    for (int y = 0; y < kSide; ++y) {
        for (int d = -1; d <= 1; ++d) {
            setPixel(frame, kSide / 2 + d, y, 15);
        }
    }
    CHECK(looksScoped(frame.data(), kSide));
}

TEST(scope_detect_needs_both_lines_of_the_reticle) {
    // Only the horizontal line: a dark horizon, not a reticle.
    std::vector<uint8_t> frame = flatFrame(165);
    for (int x = 0; x < kSide; ++x) {
        for (int d = -1; d <= 1; ++d) {
            setPixel(frame, x, kSide / 2 + d, 15);
        }
    }
    CHECK(!looksScoped(frame.data(), kSide));
}

TEST(scope_detect_does_not_read_the_hipfire_crosshair_as_a_reticle) {
    // The game's own small crosshair: short dark arms around the middle, not lines across the view.
    std::vector<uint8_t> frame = flatFrame(165);
    const int arm = 14;
    for (int d = -arm; d <= arm; ++d) {
        for (int t = -1; t <= 1; ++t) {
            setPixel(frame, kSide / 2 + d, kSide / 2 + t, 15);
            setPixel(frame, kSide / 2 + t, kSide / 2 + d, 15);
        }
    }
    CHECK(!looksScoped(frame.data(), kSide));
}

TEST(scope_detect_says_nothing_on_noise) {
    testing::Random random(9);
    std::vector<uint8_t> frame(static_cast<size_t>(kSide) * kSide * 4);
    for (size_t i = 0; i < frame.size(); i += 4) {
        const uint8_t value = static_cast<uint8_t>(60 + random.uniform() * 140.0);
        frame[i] = value;
        frame[i + 1] = value;
        frame[i + 2] = value;
        frame[i + 3] = 255;
    }
    CHECK(!looksScoped(frame.data(), kSide));
}

TEST(scope_probe_sees_the_ring) {
    // Bright interior, dark annulus: the scope's tube around the game through the lens.
    const std::vector<uint8_t> probe = ringProbe(192);
    const ScopeProbeEvidence evidence = analyseScopeProbe(probe.data(), 192);
    CHECK(evidence.scoped);
    CHECK(looksScopedProbe(probe.data(), 192));
    CHECK(evidence.interior > 35.0f);
    CHECK(evidence.ringRatio < 0.55f);
}

TEST(scope_probe_says_nothing_on_a_plain_or_black_picture) {
    const std::vector<uint8_t> bright = greyProbe(kProbeSide, 160);
    CHECK(!looksScopedProbe(bright.data(), kProbeSide));
    const std::vector<uint8_t> dark = greyProbe(kProbeSide, 20);
    CHECK(!looksScopedProbe(dark.data(), kProbeSide));
    CHECK(!looksScopedProbe(nullptr, kProbeSide));
    CHECK(!looksScopedProbe(bright.data(), 0));
    CHECK(!looksScopedProbe(bright.data(), 16));
}

TEST(scope_probe_says_nothing_on_a_dark_scene) {
    // Dark everywhere, but lit enough not to be black: the ring is no darker than the middle.
    const std::vector<uint8_t> scene = greyProbe(kProbeSide, 45);
    const ScopeProbeEvidence evidence = analyseScopeProbe(scene.data(), kProbeSide);
    CHECK(!evidence.scoped);
    CHECK(evidence.ringRatio > 0.9f);
}

TEST(scope_probe_does_not_read_letterbox_bars_as_a_ring) {
    // Black bars above and below a lit picture: dark at the top and bottom only, so the ring
    // — which needs darkness all the way round — is bright.
    std::vector<uint8_t> probe = greyProbe(kProbeSide, 170);
    for (int y = 0; y < kProbeSide / 8; ++y) {
        for (int x = 0; x < kProbeSide; ++x) {
            probe[static_cast<size_t>(y) * kProbeSide + x] = 8;
            probe[static_cast<size_t>(kProbeSide - 1 - y) * kProbeSide + x] = 8;
        }
    }
    CHECK(!looksScopedProbe(probe.data(), kProbeSide));
}

TEST(scope_probe_says_nothing_when_the_circle_is_larger_than_the_probe) {
    // A scope circle wider than the probe: only the corners are dark, the ring bins are all
    // bright interior. The check cannot see it — a known limit, not a detection.
    std::vector<uint8_t> probe(static_cast<size_t>(kProbeSide) * kProbeSide);
    const float half = static_cast<float>(kProbeSide) / 2.0f;
    for (int y = 0; y < kProbeSide; ++y) {
        for (int x = 0; x < kProbeSide; ++x) {
            const float dx = static_cast<float>(x) - half + 0.5f;
            const float dy = static_cast<float>(y) - half + 0.5f;
            const float r = std::sqrt(dx * dx + dy * dy) / half;
            probe[static_cast<size_t>(y) * kProbeSide + x] = r >= 1.0f ? 15 : 170;
        }
    }
    CHECK(!looksScopedProbe(probe.data(), kProbeSide));
}

TEST(scope_probe_fires_on_real_scoped_frames) {
    // Real probes from the measured set (scope_probe_frames.h): an 8x scope and a 6x scope,
    // and the hardest scoped frame that still fires (ring ratio 0.543 at 192 px).
    CHECK(looksScopedProbe(scope_probe_frames::kScopedTypical, kProbeSide));
    CHECK(looksScopedProbe(scope_probe_frames::kScoped6x, kProbeSide));
    CHECK(looksScopedProbe(scope_probe_frames::kScopedHard, kProbeSide));
}

TEST(scope_probe_does_not_fire_on_real_hipfire_frames) {
    // Real probes from the measured set: plain hipfire, the hardest hipfire frame that does
    // not fire (ring ratio 0.555 at 192 px), a letterboxed video's hipfire, and red-dot ADS
    // (no ring, no reticle lines — still explicitly unsupported).
    CHECK(!looksScopedProbe(scope_probe_frames::kHipfireTypical, kProbeSide));
    CHECK(!looksScopedProbe(scope_probe_frames::kHipfireHard, kProbeSide));
    CHECK(!looksScopedProbe(scope_probe_frames::kHipfireLetterboxed, kProbeSide));
    CHECK(!looksScopedProbe(scope_probe_frames::kReddot, kProbeSide));
}

TEST(scope_probe_downscale_takes_the_centre_square) {
    // A frame wider than tall: the probe is the centre square, box-averaged to grey. The left
    // half of the square is bright red, the right half dark blue; the top and bottom strips
    // outside the square are green and must not reach the probe.
    const int width = 8;
    const int height = 4;
    std::vector<uint8_t> rgba(static_cast<size_t>(width) * height * 4, 0);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            uint8_t* pixel = &rgba[(static_cast<size_t>(y) * width + x) * 4];
            if (x < 2 || x >= 6) {
                pixel[1] = 200;  // outside the centre square: green, must be ignored
            } else if (x < 4) {
                pixel[0] = 240;  // left half of the square: red, grey 80
            } else {
                pixel[2] = 30;  // right half of the square: blue, grey 10
            }
            pixel[3] = 255;
        }
    }
    std::vector<uint8_t> grey(4 * 4, 99);
    makeScopeProbeGrey(rgba.data(), width, height, static_cast<size_t>(width) * 4, grey.data(), 4);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            CHECK(grey[static_cast<size_t>(y) * 4 + x] == (x < 2 ? 80 : 10));
        }
    }
}

TEST(scope_probe_downscale_writes_nothing_for_a_bad_frame) {
    std::vector<uint8_t> grey(4 * 4, 77);
    const std::vector<uint8_t> rgba(4 * 4 * 4, 200);
    makeScopeProbeGrey(nullptr, 4, 4, 16, grey.data(), 4);
    makeScopeProbeGrey(rgba.data(), 4, 4, 16, nullptr, 4);
    makeScopeProbeGrey(rgba.data(), 2, 2, 8, grey.data(), 4);  // frame smaller than the probe
    for (const uint8_t value : grey) {
        CHECK(value == 77);
    }
}
