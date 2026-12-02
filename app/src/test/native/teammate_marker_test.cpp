#include <cstdint>
#include <vector>

#include "core/teammate_marker.h"
#include "test_harness.h"

using namespace aimbuddy;

namespace {

constexpr int kSide = 256;

/// A picture filled with one grey level.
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

/// Sets one pixel of a frame to a colour.
void setRgb(std::vector<uint8_t>& rgba, int x, int y, int r, int g, int b) {
    if (x < 0 || x >= kSide || y < 0 || y >= kSide) {
        return;
    }
    uint8_t* pixel = &rgba[(static_cast<size_t>(y) * kSide + x) * 4];
    pixel[0] = static_cast<uint8_t>(r);
    pixel[1] = static_cast<uint8_t>(g);
    pixel[2] = static_cast<uint8_t>(b);
}

/// A filled disc of the dark green PUBG draws the teammate marker in.
void paintDisc(std::vector<uint8_t>& rgba, int centreX, int centreY, int radius) {
    for (int y = centreY - radius; y <= centreY + radius; ++y) {
        for (int x = centreX - radius; x <= centreX + radius; ++x) {
            const int dx = x - centreX;
            const int dy = y - centreY;
            if (dx * dx + dy * dy <= radius * radius) {
                setRgb(rgba, x, y, 90, 130, 60);
            }
        }
    }
}

/// The digit "4", 5 by 7 pixels, centred on (centreX, centreY).
void paintDigit4(std::vector<uint8_t>& rgba, int centreX, int centreY, int r, int g, int b) {
    static constexpr const char* kFour[7] = {
        "..X..",
        ".X.X.",
        "X..X.",
        "XXXXX",
        "...X.",
        "...X.",
        "...X.",
    };
    for (int row = 0; row < 7; ++row) {
        for (int col = 0; col < 5; ++col) {
            if (kFour[row][col] == 'X') {
                setRgb(rgba, centreX - 2 + col, centreY - 3 + row, r, g, b);
            }
        }
    }
}

/// A head box with the marker above it, as measured at 256 px: disc ~10 px across, digit ~5x7,
/// disc centre ~0.9 head-heights above the head top, centred on the head.
void paintMarkerAbove(std::vector<uint8_t>& rgba, const TeammateMarkerBox& head) {
    const int centreX = static_cast<int>(head.x + head.width * 0.5f);
    const int centreY = static_cast<int>(head.y - 0.9f * head.height);
    paintDisc(rgba, centreX, centreY, 5);
    paintDigit4(rgba, centreX, centreY, 200, 200, 200);  // White digit, as on the phone.
}

}  // namespace

TEST(teammate_marker_sees_the_marker_above_a_head) {
    std::vector<uint8_t> frame = flatFrame(60);
    const TeammateMarkerBox head{100.0f, 140.0f, 25.0f, 25.0f};
    paintMarkerAbove(frame, head);
    CHECK(hasTeammateMarker(frame.data(), kSide, head, true));
}

TEST(teammate_marker_sees_a_light_green_digit_too) {
    // The digit as the video shows it: light green, part of the disc's own green patch.
    std::vector<uint8_t> frame = flatFrame(60);
    const TeammateMarkerBox head{100.0f, 140.0f, 25.0f, 25.0f};
    const int centreX = static_cast<int>(head.x + head.width * 0.5f);
    const int centreY = static_cast<int>(head.y - 0.9f * head.height);
    paintDisc(frame, centreX, centreY, 5);
    paintDigit4(frame, centreX, centreY, 170, 190, 150);
    CHECK(hasTeammateMarker(frame.data(), kSide, head, true));
}

TEST(teammate_marker_sees_the_marker_above_a_body) {
    std::vector<uint8_t> frame = flatFrame(60);
    const TeammateMarkerBox body{80.0f, 120.0f, 60.0f, 120.0f};
    // The head the body implies: 24 px wide, on the body top, centred at x = 110.
    const TeammateMarkerBox head{98.0f, 120.0f, 24.0f, 24.0f};
    paintMarkerAbove(frame, head);
    CHECK(hasTeammateMarker(frame.data(), kSide, body, false));
}

TEST(teammate_marker_says_nothing_without_a_marker) {
    std::vector<uint8_t> frame = flatFrame(60);
    const TeammateMarkerBox head{100.0f, 140.0f, 25.0f, 25.0f};
    CHECK(!hasTeammateMarker(frame.data(), kSide, head, true));
    CHECK(!hasTeammateMarker(nullptr, kSide, head, true));
    CHECK(!hasTeammateMarker(frame.data(), 0, head, true));
    CHECK(!hasTeammateMarker(frame.data(), 16, head, true));
}

TEST(teammate_marker_needs_the_digit) {
    // A green disc with nothing in it: a green blob, not a teammate marker.
    std::vector<uint8_t> frame = flatFrame(60);
    const TeammateMarkerBox head{100.0f, 140.0f, 25.0f, 25.0f};
    const int centreX = static_cast<int>(head.x + head.width * 0.5f);
    const int centreY = static_cast<int>(head.y - 0.9f * head.height);
    paintDisc(frame, centreX, centreY, 5);
    CHECK(!hasTeammateMarker(frame.data(), kSide, head, true));
}

TEST(teammate_marker_needs_the_green_disc) {
    // A white digit floating above the head with no green disc under it.
    std::vector<uint8_t> frame = flatFrame(60);
    const TeammateMarkerBox head{100.0f, 140.0f, 25.0f, 25.0f};
    const int centreX = static_cast<int>(head.x + head.width * 0.5f);
    const int centreY = static_cast<int>(head.y - 0.9f * head.height);
    paintDigit4(frame, centreX, centreY, 200, 200, 200);
    CHECK(!hasTeammateMarker(frame.data(), kSide, head, true));
}

TEST(teammate_marker_ignores_a_marker_beside_the_head) {
    // The marker of a teammate standing next to this head, not above it.
    std::vector<uint8_t> frame = flatFrame(60);
    const TeammateMarkerBox head{100.0f, 140.0f, 25.0f, 25.0f};
    const int centreX = static_cast<int>(head.x + head.width * 0.5f + 1.5f * head.width);
    const int centreY = static_cast<int>(head.y - 0.9f * head.height);
    paintDisc(frame, centreX, centreY, 5);
    paintDigit4(frame, centreX, centreY, 200, 200, 200);
    CHECK(!hasTeammateMarker(frame.data(), kSide, head, true));
}

TEST(teammate_marker_ignores_a_marker_too_far_above) {
    // A marker 2.5 head-heights above the head: not this head's marker.
    std::vector<uint8_t> frame = flatFrame(60);
    const TeammateMarkerBox head{100.0f, 140.0f, 25.0f, 25.0f};
    const int centreX = static_cast<int>(head.x + head.width * 0.5f);
    const int centreY = static_cast<int>(head.y - 2.5f * head.height);
    paintDisc(frame, centreX, centreY, 5);
    paintDigit4(frame, centreX, centreY, 200, 200, 200);
    CHECK(!hasTeammateMarker(frame.data(), kSide, head, true));
}

TEST(teammate_marker_ignores_sunlit_foliage) {
    // A green patch above the head with scattered bright specks in it, as sunlit leaves make:
    // the bright pixels are two small blobs, never one digit.
    std::vector<uint8_t> frame = flatFrame(60);
    const TeammateMarkerBox head{100.0f, 140.0f, 25.0f, 25.0f};
    const int centreX = static_cast<int>(head.x + head.width * 0.5f);
    const int centreY = static_cast<int>(head.y - 0.9f * head.height);
    for (int y = centreY - 8; y <= centreY + 8; ++y) {
        for (int x = centreX - 10; x <= centreX + 10; ++x) {
            setRgb(frame, x, y, 80, 120, 60);
        }
    }
    for (int i = 0; i < 6; ++i) {
        setRgb(frame, centreX - 8 + i, centreY - 4, 200, 200, 200);
        setRgb(frame, centreX + 2 + i, centreY + 5, 200, 200, 200);
    }
    CHECK(!hasTeammateMarker(frame.data(), kSide, head, true));
}

TEST(teammate_marker_ignores_killfeed_digits) {
    // White digits in the corner of the frame (a killfeed), with a head in the middle that has
    // nothing above it.
    std::vector<uint8_t> frame = flatFrame(60);
    const TeammateMarkerBox head{100.0f, 140.0f, 25.0f, 25.0f};
    paintDigit4(frame, 20, 20, 200, 200, 200);
    paintDigit4(frame, 30, 20, 200, 200, 200);
    CHECK(!hasTeammateMarker(frame.data(), kSide, head, true));
}

TEST(teammate_marker_ignores_a_tiny_head) {
    // A far-away head, too small for a readable disc.
    std::vector<uint8_t> frame = flatFrame(60);
    const TeammateMarkerBox head{100.0f, 140.0f, 6.0f, 6.0f};
    paintMarkerAbove(frame, head);
    CHECK(!hasTeammateMarker(frame.data(), kSide, head, true));
}

TEST(teammate_marker_ignores_a_head_at_the_top_edge) {
    // The head is at the top edge of the ROI, so the strip above it is clipped away.
    std::vector<uint8_t> frame = flatFrame(60);
    const TeammateMarkerBox head{100.0f, 0.0f, 25.0f, 25.0f};
    paintMarkerAbove(frame, head);
    CHECK(!hasTeammateMarker(frame.data(), kSide, head, true));
}
