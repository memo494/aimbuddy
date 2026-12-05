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
/// `id` is the label that patch's pixels carry in the labels array, so the patch's pixels can be
/// found again after the patches are sorted by size.
struct MarkerComponent {
    int id = -1;
    int area = 0;
    int left = 0;
    int top = 0;
    int width = 0;
    int height = 0;
};

/// Buffers the check reuses from frame to frame, one set per thread: the check runs for every detection
/// of every frame, and allocating them each time was a measurable part of its cost. They only grow.
struct MarkerScratch {
    std::vector<uint8_t> colours;   ///< Per strip pixel, one bit per marker colour it matches.
    std::vector<uint8_t> mask;
    std::vector<int> labels;
    std::vector<int> stack;
    std::vector<uint8_t> brightMask;
    std::vector<int> brightLabels;
};

inline MarkerScratch& markerScratch() {
    thread_local MarkerScratch scratch;
    return scratch;
}

/// Labels the set pixels of a mask (8-connected) and writes each patch's size and box, biggest first.
/// `labels` must hold w * h ints; returns how many patches were written (at most `capacity`).
/// The mask is read only; the labelling is done with an explicit stack, so no recursion. The stack is
/// `stackScratch` when given, so a caller that labels every frame does not allocate one each time.
inline int labelMarkerComponents(const uint8_t* mask, int w, int h, int* labels, MarkerComponent* out,
                                 int capacity, std::vector<int>* stackScratch = nullptr) {
    const int size = w * h;
    for (int i = 0; i < size; ++i) {
        labels[i] = -1;
    }
    std::vector<int> ownStack;
    std::vector<int>& stack = stackScratch != nullptr ? *stackScratch : ownStack;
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
            out[count].id = id;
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

/// The disc tests for one marker colour, run over the strip above a head.
///
/// `colours` holds, for each strip pixel, a bit per marker colour it matches; `colourBit` picks out
/// the disc's colour. `brightAbsolute` picks the digit test:
/// green's digit is bright white on a dark green disc, so an absolute bar (mean brightness over
/// 135) separates it; yellow, orange and blue discs are pale, nearly as bright as their digit,
/// so the bar is relative — brighter than the disc's own box mean by 20. The pale discs also get
/// looser digit proportions (the digit fills more of a tiny pale disc, and its bright blob may
/// stick out 1 px past the colour mask) plus three guards the green path does not need, because
/// yellow, orange and blue are common scene colours (sand, sky, UI, fire) while green is not:
/// the disc must be small next to the head (diameter at most 0.5 x head height), close above it
/// (centre at most 1.0 head-height above the head top), and its bright blob must be clearly
/// brighter than the rest of the disc (luminance gap of at least `minGap`).
/// The green call passes the original v4 parameters, so its outcome is unchanged.
inline bool checkMarkerColour(const uint8_t* rgba, int side, int stripLeft, int stripTop, int stripW,
                              int stripH, float headY, float headH, const uint8_t* colours, uint8_t colourBit,
                              bool brightAbsolute, float digitWidthMax, float digitHeightMax,
                              float digitHeightExtra, bool useGuards, float minGap) {
    const int stripSize = stripW * stripH;
    MarkerScratch& scratch = markerScratch();
    std::vector<uint8_t>& mask = scratch.mask;
    mask.resize(static_cast<size_t>(stripSize));
    for (int i = 0; i < stripSize; ++i) {
        mask[static_cast<size_t>(i)] = (colours[i] & colourBit) != 0 ? 1 : 0;
    }
    std::vector<int>& labels = scratch.labels;
    labels.assign(static_cast<size_t>(stripSize), -1);
    constexpr int kMaxDiscs = 64;
    detail::MarkerComponent discs[kMaxDiscs];
    const int discCount = detail::labelMarkerComponents(mask.data(), stripW, stripH, labels.data(), discs, kMaxDiscs,
                                                        &scratch.stack);
    const float minD = 0.18f * headH;
    const float maxD = 1.0f * headH;
    for (int di = 0; di < std::min(discCount, kMaxDiscs); ++di) {
        const detail::MarkerComponent& disc = discs[di];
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
        if (useGuards) {
            if (static_cast<float>(d) > 0.5f * headH) {
                continue;  // Real discs are small next to the head; sand and sky patches are not.
            }
            const float discCentreY =
                static_cast<float>(stripTop + disc.top) + static_cast<float>(disc.height) * 0.5f;
            if ((headY - discCentreY) / headH > 1.0f) {
                continue;  // Too far above the head to be this head's marker.
            }
        }
        // The digit: bright pixels inside the disc's box (a pixel out in every direction).
        const int boxLeft = std::max(0, disc.left - 1);
        const int boxTop = std::max(0, disc.top - 1);
        const int boxRight = std::min(stripW, disc.left + disc.width + 1);
        const int boxBottom = std::min(stripH, disc.top + disc.height + 1);
        const int boxW = boxRight - boxLeft;
        const int boxH = boxBottom - boxTop;
        float boxMean = 0.0f;
        if (!brightAbsolute) {
            float sum = 0.0f;
            for (int y = 0; y < boxH; ++y) {
                const uint8_t* row =
                    rgba + (static_cast<size_t>(stripTop + boxTop + y) * side + stripLeft + boxLeft) * 4;
                for (int x = 0; x < boxW; ++x) {
                    const uint8_t* pixel = row + static_cast<size_t>(x) * 4;
                    sum += (static_cast<float>(pixel[0]) + static_cast<float>(pixel[1]) +
                            static_cast<float>(pixel[2])) /
                           3.0f;
                }
            }
            boxMean = sum / static_cast<float>(boxW * boxH);
        }
        std::vector<uint8_t>& brightMask = scratch.brightMask;
        brightMask.assign(static_cast<size_t>(boxW) * boxH, 0);
        int brightTotal = 0;
        for (int y = 0; y < boxH; ++y) {
            const uint8_t* row = rgba + (static_cast<size_t>(stripTop + boxTop + y) * side + stripLeft + boxLeft) * 4;
            for (int x = 0; x < boxW; ++x) {
                const uint8_t* pixel = row + static_cast<size_t>(x) * 4;
                const float mean = (static_cast<float>(pixel[0]) + static_cast<float>(pixel[1]) +
                                    static_cast<float>(pixel[2])) /
                                   3.0f;
                const bool bright = brightAbsolute ? (mean > 135.0f) : (mean > boxMean + 20.0f);
                if (bright) {
                    brightMask[static_cast<size_t>(y) * boxW + x] = 1;
                    ++brightTotal;
                }
            }
        }
        if (brightTotal < 5) {
            continue;  // A disc with no digit in it is not a teammate marker.
        }
        std::vector<int>& brightLabels = scratch.brightLabels;
        brightLabels.assign(static_cast<size_t>(boxW) * boxH, -1);
        constexpr int kMaxBright = 16;
        detail::MarkerComponent bright[kMaxBright];
        const int brightCount = detail::labelMarkerComponents(brightMask.data(), boxW, boxH, brightLabels.data(),
                                                              bright, kMaxBright, &scratch.stack);
        if (brightCount < 1) {
            continue;
        }
        // The biggest bright patch is the digit: one blob, most of the bright pixels, and a small
        // part of the disc — at 256 px the digit is a large part of the small disc, and the disc's
        // own light edge pixels count as bright too (a real digit is ~73% of the bright pixels),
        // so the dominance bar is 0.7, not 0.8; the shape tests below are what keep sunlit leaves out.
        const detail::MarkerComponent& digit = bright[0];
        if (digit.area < 5 || digit.area < 0.7f * static_cast<float>(brightTotal) ||
            digit.area > 0.8f * static_cast<float>(disc.area)) {
            continue;
        }
        // Digit proportions inside the disc: tall-ish, narrow, never as wide as the disc.
        // Pale discs get looser bars: the digit may be as wide as the disc and 2 px taller than it.
        if (static_cast<float>(digit.height) < 0.3f * static_cast<float>(disc.height) ||
            static_cast<float>(digit.height) > digitHeightMax * static_cast<float>(disc.height) + digitHeightExtra ||
            static_cast<float>(digit.width) < 0.15f * static_cast<float>(disc.width) ||
            static_cast<float>(digit.width) > digitWidthMax * static_cast<float>(disc.width)) {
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
        if (useGuards && minGap > 0.0f) {
            // The bright blob must be clearly brighter than the rest of the disc — a sunlit patch
            // is only slightly brighter than the sand or sky around it, a white digit is not.
            // Digit pixels are the bright blob's pixels that are also disc pixels; the rest of
            // the disc is the disc's pixels outside the bright blob.
            float digitSum = 0.0f;
            int digitCount = 0;
            float discSum = 0.0f;
            int discCount2 = 0;
            for (int y = 0; y < stripH; ++y) {
                for (int x = 0; x < stripW; ++x) {
                    if (labels[static_cast<size_t>(y) * stripW + x] != disc.id) {
                        continue;
                    }
                    const int bx = x - boxLeft;
                    const int by = y - boxTop;
                    const bool inDigit = bx >= 0 && bx < boxW && by >= 0 && by < boxH &&
                                         brightLabels[static_cast<size_t>(by) * boxW + bx] == digit.id;
                    const uint8_t* pixel =
                        rgba + (static_cast<size_t>(stripTop + y) * side + stripLeft + x) * 4;
                    const float mean = (static_cast<float>(pixel[0]) + static_cast<float>(pixel[1]) +
                                        static_cast<float>(pixel[2])) /
                                       3.0f;
                    if (inDigit) {
                        digitSum += mean;
                        ++digitCount;
                    } else {
                        discSum += mean;
                        ++discCount2;
                    }
                }
            }
            if (digitCount < 3 || discCount2 < 3) {
                continue;
            }
            const float gap = digitSum / static_cast<float>(digitCount) - discSum / static_cast<float>(discCount2);
            if (gap < minGap) {
                continue;
            }
        }
        return true;
    }
    return false;
}

}  // namespace detail

/**
 * Whether a teammate's number marker sits directly above a detected person.
 *
 * PUBG Mobile draws a coloured disc with the teammate's number (1-4) in it above a teammate's
 * head, and the name above that. The disc colour depends on the number: 1 is yellow, 2 is orange,
 * 3 is blue, 4 is green. Enemies have no such disc. A trained teammate class would need hundreds
 * of labelled teammate pictures; there are about sixteen in existence, all of one teammate in one
 * scene — so this check reads the disc from the picture instead, at run time.
 *
 * It reads the ROI frame the detector just read, not the 256 px model input: at 256 px the disc is
 * only ~10x8 px, its colour is weak (video compression washes it out), and the digit is a 4-6 px
 * glyph no one can read. The check keys on the coloured DISC, with the bright digit blob inside it
 * as confirmation — it never tries to read which number it is, and the name text above the disc is
 * too faint at this size to be a machine signal.
 *
 * Measured on the 44-frame validation set (aUcD revive window + the user's own drive clips,
 * several teammates, several scenes) at the 256 px ROI resolution, union detector boxes:
 * green fires on 23/28 frames, byte-identical to the green-only rule; blue on 4/8 frames
 * (3 more are 2-3 px discs, below readable size at 256 px); yellow on 6/9 frames; orange on
 * its only confirmed frame (its disc also matches the yellow predicate, so it fires as yellow).
 * On 807 enemy boxes from labelled PC-game pictures: 0 false suppressions. On 827 detector
 * boxes from the squad videos: 6 clear false fires (a fire effect, a yellow sign, a blue UI
 * panel, an orange car, sky, a wooden wall) — yellow, orange and blue are common scene colours,
 * so the rule is guarded (small disc, close above the head, bright digit) and still catches
 * about two thirds of the visible non-green discs. The green rule on its own had 0 false
 * suppressions on 170 enemy boxes; in the squad videos it also fires on trees and smoke above
 * a head in a few frames, which is worth a look but was not a confirmed enemy false fire.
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
    // Yellow "1": high red and green, low blue. Measured in-world means ~(159-186, 145-177, 63-118).
    const auto isYellow = [](int r, int g, int b) {
        return r > 140 && g > 120 && (r - b) > 45 && (g - b) > 30 && r >= g - 40;
    };
    // Orange "2": in-world ~(174, 133, 98), UI orange ~(178, 108, 62). Kept for saturated orange
    // discs the yellow predicate misses; a pale orange disc fires as yellow instead, same outcome.
    const auto isOrange = [](int r, int g, int b) {
        return r > 150 && g > 70 && g < 195 && b < 130 && (r - g) > 30 && (r - b) > 60;
    };
    // Blue "3": measured in-world means ~(100-115, 134-153, 157-169).
    const auto isBlue = [](int r, int g, int b) {
        return b > 130 && (b - r) > 40 && (b - g) > 10;
    };
    // One pass counts each colour's pixels in the strip. A disc needs at least 4 pixels of its
    // colour, so a colour with fewer than 4 in the whole strip cannot have one, and its full check
    // (a mask, a labelling, the disc tests) is skipped: the answer is the same, at a fraction of
    // the cost, since most strips hold no pixel of most colours.
    constexpr uint8_t kGreenBit = 1;
    constexpr uint8_t kYellowBit = 2;
    constexpr uint8_t kOrangeBit = 4;
    constexpr uint8_t kBlueBit = 8;
    std::vector<uint8_t>& colours = detail::markerScratch().colours;
    colours.resize(static_cast<size_t>(stripW) * stripH);
    int greenCount = 0;
    int yellowCount = 0;
    int orangeCount = 0;
    int blueCount = 0;
    for (int y = 0; y < stripH; ++y) {
        const uint8_t* row = rgba + (static_cast<size_t>(stripTop + y) * side + stripLeft) * 4;
        uint8_t* out = colours.data() + static_cast<size_t>(y) * stripW;
        for (int x = 0; x < stripW; ++x) {
            const int r = row[x * 4];
            const int g = row[x * 4 + 1];
            const int b = row[x * 4 + 2];
            uint8_t bits = 0;
            if (isGreen(r, g, b)) {
                bits |= kGreenBit;
                ++greenCount;
            }
            if (isYellow(r, g, b)) {
                bits |= kYellowBit;
                ++yellowCount;
            }
            if (isOrange(r, g, b)) {
                bits |= kOrangeBit;
                ++orangeCount;
            }
            if (isBlue(r, g, b)) {
                bits |= kBlueBit;
                ++blueCount;
            }
            out[x] = bits;
        }
    }
    constexpr int kLeastDiscPixels = 4;
    // Green first, with the original v4 parameters — its outcome is unchanged.
    if (greenCount >= kLeastDiscPixels &&
        detail::checkMarkerColour(rgba, side, stripLeft, stripTop, stripW, stripH, headY, headH, colours.data(), kGreenBit,
                                  /*brightAbsolute=*/true, /*digitWidthMax=*/0.75f,
                                  /*digitHeightMax=*/1.0f, /*digitHeightExtra=*/0.0f,
                                  /*useGuards=*/false, /*minGap=*/0.0f)) {
        return true;
    }
    if (yellowCount >= kLeastDiscPixels &&
        detail::checkMarkerColour(rgba, side, stripLeft, stripTop, stripW, stripH, headY, headH, colours.data(), kYellowBit,
                                  /*brightAbsolute=*/false, /*digitWidthMax=*/1.0f,
                                  /*digitHeightMax=*/1.0f, /*digitHeightExtra=*/2.0f,
                                  /*useGuards=*/true, /*minGap=*/20.0f)) {
        return true;
    }
    if (orangeCount >= kLeastDiscPixels &&
        detail::checkMarkerColour(rgba, side, stripLeft, stripTop, stripW, stripH, headY, headH, colours.data(), kOrangeBit,
                                  /*brightAbsolute=*/false, /*digitWidthMax=*/1.0f,
                                  /*digitHeightMax=*/1.0f, /*digitHeightExtra=*/2.0f,
                                  /*useGuards=*/true, /*minGap=*/20.0f)) {
        return true;
    }
    if (blueCount >= kLeastDiscPixels &&
        detail::checkMarkerColour(rgba, side, stripLeft, stripTop, stripW, stripH, headY, headH, colours.data(), kBlueBit,
                                  /*brightAbsolute=*/false, /*digitWidthMax=*/1.0f,
                                  /*digitHeightMax=*/1.0f, /*digitHeightExtra=*/2.0f,
                                  /*useGuards=*/true, /*minGap=*/20.0f)) {
        return true;
    }
    return false;
}

}  // namespace aimbuddy

#endif  // AIMBUDDY_CORE_TEAMMATE_MARKER_H
