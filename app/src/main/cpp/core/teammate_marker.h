#ifndef AIMBUDDY_CORE_TEAMMATE_MARKER_H
#define AIMBUDDY_CORE_TEAMMATE_MARKER_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace aimbuddy {

/// A head or body box, in the pixels of the frame the marker is looked for in.
struct TeammateMarkerBox {
    float x = 0.0f;
    float y = 0.0f;
    float width = 0.0f;
    float height = 0.0f;
};

namespace detail {

/// One connected patch of pixels: its size and its box, in the pixels of the mask it was labelled in.
struct MarkerComponent {
    int area = 0;
    int left = 0;
    int top = 0;
    int width = 0;
    int height = 0;
};

/// Labels the set pixels of a mask (8-connected) and writes each patch's size and box, biggest first.
/// `labels` must hold w * h ints; returns how many patches were written (at most `capacity`).
/// The mask is read only; the labelling is done with an explicit stack, so no recursion.
inline int labelMarkerComponents(const uint8_t* mask, int w, int h, int* labels, MarkerComponent* out,
                                 int capacity) {
    const int size = w * h;
    for (int i = 0; i < size; ++i) {
        labels[i] = -1;
    }
    std::vector<int> stack;
    int count = 0;
    for (int start = 0; start < size; ++start) {
        if (mask[start] == 0 || labels[start] >= 0) {
            continue;
        }
        const int id = count;
        int area = 0;
        int left = w;
        int top = h;
        int right = -1;
        int bottom = -1;
        stack.clear();
        stack.push_back(start);
        labels[start] = id;
        while (!stack.empty()) {
            const int at = stack.back();
            stack.pop_back();
            const int x = at % w;
            const int y = at / w;
            ++area;
            left = std::min(left, x);
            top = std::min(top, y);
            right = std::max(right, x);
            bottom = std::max(bottom, y);
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) {
                        continue;
                    }
                    const int nx = x + dx;
                    const int ny = y + dy;
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) {
                        continue;
                    }
                    const int next = ny * w + nx;
                    if (mask[next] != 0 && labels[next] < 0) {
                        labels[next] = id;
                        stack.push_back(next);
                    }
                }
            }
        }
        if (count < capacity) {
            out[count].area = area;
            out[count].left = left;
            out[count].top = top;
            out[count].width = right - left + 1;
            out[count].height = bottom - top + 1;
        }
        ++count;
    }
    // Biggest first, so the first entries are the ones worth looking at.
    const int kept = std::min(count, capacity);
    for (int i = 0; i < kept; ++i) {
        for (int j = i + 1; j < kept; ++j) {
            if (out[j].area > out[i].area) {
                std::swap(out[i], out[j]);
            }
        }
    }
    return count;
}

}  // namespace detail

/**
 * Whether a teammate's green marker sits directly above a detected person.
 *
 * PUBG Mobile draws a green disc with the teammate's number (1-4) in it above a teammate's head,
 * and the name above that. Enemies have no such disc. A trained teammate class would need hundreds
 * of labelled teammate pictures; there are about sixteen in existence, all of one teammate in one
 * scene — so this check reads the disc from the picture instead, at run time.
 *
 * It reads the ROI frame the detector just read, not the 256 px model input: at 256 px the disc is
 * only ~10x8 px, its green is weak (G beats max(R, B) by ~17-24 levels), and the digit is a 4-6 px
 * glyph no one can read. The check keys on the green DISC, with the bright digit blob inside it as
 * confirmation — it never tries to read which number it is, and the name text above the disc is too
 * faint at this size to be a machine signal (it contributes no green pixels at 256 px).
 *
 * Measured on the 28-frame validation set (aUcD revive window + the user's own drive-2 clip,
 * two teammates, two scenes) at the 256 px ROI resolution: 19 of 20 aUcD heads with a marker are
 * recognised (the one miss has almost no green left in the disc at all — its greenest pixel beats
 * max(R, B) by 10), and both clean drive-2 frames fire (one head+body, one body). Two drive-2
 * frames sit at the ROI's right edge with the head outside it and are correctly silent. On 170
 * enemy boxes from squad videos and labelled PUBG pictures at the same resolution: 0 false
 * suppressions. Sunlit leaves make green patches too, but their bright pixels are scattered or
 * huge, never one compact digit-sized blob centred in a small disc — that is what the digit tests
 * below are for. Known gap: teammate "1" wears a YELLOW disc, not a green one (seen once); this
 * check covers green only.
 *
 * Cheap: only the strip above each head box is read, never the whole frame. A head box is checked
 * as it stands; a body box is checked by the head it implies (head width 0.4 x body width, sitting
 * on the body top, centred). Returns false when the strip is clipped away (the head is at the
 * top edge of the ROI) or the head is too small to hold a readable disc.
 */
inline bool hasTeammateMarker(const uint8_t* rgba, int side, const TeammateMarkerBox& box, bool isHead) {
    if (rgba == nullptr || side < 32 || box.width <= 0.0f || box.height <= 0.0f) {
        return false;
    }
    float headX = box.x;
    float headY = box.y;
    float headW = box.width;
    float headH = box.height;
    if (!isHead) {
        // The head the body implies: 0.4 x body width, sitting on the body top, centred.
        headW = 0.4f * box.width;
        headX = box.x + box.width * 0.5f - headW * 0.5f;
        headY = box.y;
        headH = headW;
    }
    if (headH < 8.0f) {
        return false;
    }
    const float centreX = headX + headW * 0.5f;
    const int stripLeft = std::max(0, static_cast<int>(std::floor(centreX - 0.75f * headW)));
    const int stripRight = std::min(side, static_cast<int>(std::floor(centreX + 0.75f * headW)));
    const int stripTop = std::max(0, static_cast<int>(std::floor(headY - 1.8f * headH)));
    const int stripBottom = std::max(0, static_cast<int>(std::floor(headY - 0.1f * headH)));
    const int stripW = stripRight - stripLeft;
    const int stripH = stripBottom - stripTop;
    if (stripW < 4 || stripH < 4) {
        return false;
    }
    // The disc's green: green clearly above red and blue, but not so bright it is white.
    // Loose on purpose — at 256 px the disc's green beats max(R, B) by only ~17-24 levels.
    const auto isGreen = [](int r, int g, int b) {
        return (g - r >= 10) && (g - b >= 15) && g >= 60 && g <= 235;
    };
    const int stripSize = stripW * stripH;
    std::vector<uint8_t> greenMask(static_cast<size_t>(stripSize), 0);
    for (int y = 0; y < stripH; ++y) {
        const uint8_t* row = rgba + (static_cast<size_t>(stripTop + y) * side + stripLeft) * 4;
        for (int x = 0; x < stripW; ++x) {
            const uint8_t* pixel = row + static_cast<size_t>(x) * 4;
            const int r = pixel[0];
            const int g = pixel[1];
            const int b = pixel[2];
            greenMask[static_cast<size_t>(y) * stripW + x] = isGreen(r, g, b) ? 1 : 0;
        }
    }
    std::vector<int> labels(static_cast<size_t>(stripSize), -1);
    constexpr int kMaxGreen = 64;
    detail::MarkerComponent green[kMaxGreen];
    const int greenCount = detail::labelMarkerComponents(greenMask.data(), stripW, stripH, labels.data(),
                                                         green, kMaxGreen);
    const float minD = 0.18f * headH;
    const float maxD = 1.0f * headH;
    for (int gi = 0; gi < std::min(greenCount, kMaxGreen); ++gi) {
        const detail::MarkerComponent& disc = green[gi];
        if (disc.area < 4) {
            continue;
        }
        const int d = std::max(disc.width, disc.height);
        if (static_cast<float>(d) < minD || static_cast<float>(d) > maxD) {
            continue;  // Too small to be a disc, or a whole tree, not a marker.
        }
        if (std::min(disc.width, disc.height) < 0.4f * static_cast<float>(d)) {
            continue;  // A streak, not a disc.
        }
        // The digit: bright pixels inside the disc's box (a pixel out in every direction).
        // Bright on its own, green or not — on the phone the digit may be white, not light green.
        const int boxLeft = std::max(0, disc.left - 1);
        const int boxTop = std::max(0, disc.top - 1);
        const int boxRight = std::min(stripW, disc.left + disc.width + 1);
        const int boxBottom = std::min(stripH, disc.top + disc.height + 1);
        const int boxW = boxRight - boxLeft;
        const int boxH = boxBottom - boxTop;
        std::vector<uint8_t> brightMask(static_cast<size_t>(boxW) * boxH, 0);
        int brightTotal = 0;
        for (int y = 0; y < boxH; ++y) {
            const uint8_t* row = rgba + (static_cast<size_t>(stripTop + boxTop + y) * side + stripLeft + boxLeft) * 4;
            for (int x = 0; x < boxW; ++x) {
                const uint8_t* pixel = row + static_cast<size_t>(x) * 4;
                const int sum = static_cast<int>(pixel[0]) + static_cast<int>(pixel[1]) + static_cast<int>(pixel[2]);
                if (sum > 405) {  // Mean brightness over 135.
                    brightMask[static_cast<size_t>(y) * boxW + x] = 1;
                    ++brightTotal;
                }
            }
        }
        if (brightTotal < 5) {
            continue;  // A disc with no digit in it is not a teammate marker.
        }
        std::vector<int> brightLabels(static_cast<size_t>(boxW) * boxH, -1);
        constexpr int kMaxBright = 16;
        detail::MarkerComponent bright[kMaxBright];
        const int brightCount = detail::labelMarkerComponents(brightMask.data(), boxW, boxH, brightLabels.data(),
                                                              bright, kMaxBright);
        if (brightCount < 1) {
            continue;
        }
        // The biggest bright patch is the digit: one blob, most of the bright pixels, and a small
        // part of the disc — at 256 px the digit is a large part of the small disc, and the disc's
        // own light-green edge pixels count as bright too (a real digit is ~73% of the bright
        // pixels), so the dominance bar is 0.7, not 0.8; the shape tests below are what keep
        // sunlit leaves out.
        const detail::MarkerComponent& digit = bright[0];
        if (digit.area < 5 || digit.area < 0.7f * static_cast<float>(brightTotal) ||
            digit.area > 0.8f * static_cast<float>(disc.area)) {
            continue;
        }
        // Digit proportions inside the disc: tall-ish, narrow, never as wide as the disc.
        if (static_cast<float>(digit.height) < 0.3f * static_cast<float>(disc.height) ||
            static_cast<float>(digit.height) > 1.0f * static_cast<float>(disc.height) ||
            static_cast<float>(digit.width) < 0.15f * static_cast<float>(disc.width) ||
            static_cast<float>(digit.width) > 0.75f * static_cast<float>(disc.width)) {
            continue;
        }
        // The digit sits in the middle of the disc, not at its edge.
        float brightSumX = 0.0f;
        float brightSumY = 0.0f;
        for (int y = 0; y < boxH; ++y) {
            for (int x = 0; x < boxW; ++x) {
                if (brightMask[static_cast<size_t>(y) * boxW + x] != 0) {
                    brightSumX += static_cast<float>(x);
                    brightSumY += static_cast<float>(y);
                }
            }
        }
        const float brightCentreX = brightSumX / static_cast<float>(brightTotal);
        const float brightCentreY = brightSumY / static_cast<float>(brightTotal);
        const float discCentreX = static_cast<float>(disc.left) + static_cast<float>(disc.width) * 0.5f -
                                  static_cast<float>(boxLeft);
        const float discCentreY = static_cast<float>(disc.top) + static_cast<float>(disc.height) * 0.5f -
                                  static_cast<float>(boxTop);
        if (std::abs(brightCentreX - discCentreX) > 0.45f * static_cast<float>(disc.width) ||
            std::abs(brightCentreY - discCentreY) > 0.45f * static_cast<float>(disc.height)) {
            continue;
        }
        return true;
    }
    return false;
}

}  // namespace aimbuddy

#endif  // AIMBUDDY_CORE_TEAMMATE_MARKER_H
