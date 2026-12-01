#ifndef AIMBUDDY_CORE_SCOPE_DETECT_H
#define AIMBUDDY_CORE_SCOPE_DETECT_H

#include <algorithm>
#include <cstdint>

namespace aimbuddy {

/// Tells from one captured region whether the player is looking through a scope.
///
/// A magnified scope leaves two signatures in the picture, and both are checked once a second,
/// not once a frame: a dark ring (vignette) where the scope's circle ends, and the scope's
/// reticle — long dark lines crossing the whole view through its centre. Either one says scoped.
///
/// Two things this does not do, on purpose. A red-dot sight has neither signature — only a
/// small dot — so it is not detected here; its gain step is the largest, and telling a red dot
/// from a red scene needs real scoped frames to tune against, which do not exist yet. And the
/// checks are relative, not absolute: a dark scene is dark everywhere, so corners are only read
/// against the centre and lines only against the rows beside them, and a uniformly dark picture
/// says nothing.
///
/// The numbers are set by reasoning, not measured on a real scope picture: a reticle line is
/// near-black against a lit scene, a vignette corner is near-black while the middle is lit, and
/// the game's own small hipfire crosshair only darkens a short stretch of the centre row, never
/// the whole row. If they misfire on real frames, the frame-dump debug hook writes exactly the
/// picture this reads, so they can be tuned against it.
///
/// `rgba` is tightly packed RGBA, `side` by `side` pixels — the detector's region, centred on
/// the crosshair, which is where the scope's reticle sits. A region too small to hold the blocks
/// this reads says nothing.
inline bool looksScoped(const uint8_t* rgba, int side) {
    if (rgba == nullptr || side < 32) {
        return false;
    }
    const auto luminance = [&](int x, int y) {
        const uint8_t* pixel = rgba + (static_cast<size_t>(y) * side + x) * 4;
        return (static_cast<int>(pixel[0]) + static_cast<int>(pixel[1]) + static_cast<int>(pixel[2])) / 3;
    };
    const auto blockMean = [&](int x0, int y0, int block) {
        long sum = 0;
        for (int y = y0; y < y0 + block; ++y) {
            for (int x = x0; x < x0 + block; ++x) {
                sum += luminance(x, y);
            }
        }
        return static_cast<int>(sum / (block * block));
    };

    // A vignette: every corner of the region near-black while the middle is lit. All four
    // corners must be dark — a horizon puts dark ground in the bottom corners of a normal
    // view — and the middle must be brighter by a clear margin, so a dark scene does not count.
    constexpr int kCornerDark = 64;    ///< A corner block this dark counts as the vignette.
    constexpr int kVignetteGap = 40;   ///< How much brighter the middle must be than the corners.
    const int corner = side / 8;
    const int cornerMeans[] = {blockMean(0, 0, corner), blockMean(side - corner, 0, corner),
                               blockMean(0, side - corner, corner), blockMean(side - corner, side - corner, corner)};
    const int centreBlock = side / 4;
    const int centreMean = blockMean((side - centreBlock) / 2, (side - centreBlock) / 2, centreBlock);
    const int brightestCorner = *std::max_element(cornerMeans, cornerMeans + 4);
    const int cornerMean = (cornerMeans[0] + cornerMeans[1] + cornerMeans[2] + cornerMeans[3]) / 4;
    const bool vignette = brightestCorner < kCornerDark && centreMean - cornerMean > kVignetteGap;

    // A reticle: the row through the middle darker than the rows beside it, and the same for
    // the column. The darkest row of a small band around the middle is read, so the line can
    // sit a couple of pixels off the exact middle; the whole row must be dark, so the game's
    // own small crosshair — a short dark stretch in the middle of the row — does not count.
    constexpr int kLineGap = 32;   ///< How much darker the line must be than the rows beside it.
    const auto rowMean = [&](int y) {
        long sum = 0;
        for (int x = 0; x < side; ++x) {
            sum += luminance(x, y);
        }
        return static_cast<int>(sum / side);
    };
    const auto columnMean = [&](int x) {
        long sum = 0;
        for (int y = 0; y < side; ++y) {
            sum += luminance(x, y);
        }
        return static_cast<int>(sum / side);
    };
    const int middle = side / 2;
    const int off = std::max(side / 16, 4);
    int darkestRow = rowMean(middle);
    int darkestColumn = columnMean(middle);
    for (int d = 1; d <= 3; ++d) {
        darkestRow = std::min(darkestRow, std::min(rowMean(middle - d), rowMean(middle + d)));
        darkestColumn = std::min(darkestColumn, std::min(columnMean(middle - d), columnMean(middle + d)));
    }
    const int rowReference = (rowMean(middle - off) + rowMean(middle + off)) / 2;
    const int columnReference = (columnMean(middle - off) + columnMean(middle + off)) / 2;
    const bool reticle = rowReference - darkestRow > kLineGap && columnReference - darkestColumn > kLineGap;

    return vignette || reticle;
}

}  // namespace aimbuddy

#endif  // AIMBUDDY_CORE_SCOPE_DETECT_H
