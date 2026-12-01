#include <cstdint>
#include <vector>

#include "core/scope_detect.h"
#include "test_harness.h"

using namespace aimbuddy;

namespace {

constexpr int kSide = 256;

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
