#ifndef AIMBUDDY_CORE_SCOPE_DETECT_H
#define AIMBUDDY_CORE_SCOPE_DETECT_H

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace aimbuddy {

/// Average four quadrant centres per cell. Work is bounded by probe size at any capture resolution.
inline void sampleScopeSquare(const uint8_t* rgba, int width, size_t stride, uint8_t* grey, int side) {
    if (!rgba || !grey || side < 1 || width < side || stride < static_cast<size_t>(width) * 4) return;
    const auto at = [=](int cell, int offset) { return (4 * cell + offset) * width / (4 * side); };
    for (int y = 0; y < side; ++y) {
        const auto* top = rgba + at(y, 1) * stride;
        const auto* bottom = rgba + at(y, 3) * stride;
        for (int x = 0; x < side; ++x) {
            const int left = at(x, 1) * 4;
            const int right = at(x, 3) * 4;
            int sum = 0;
            for (int c = 0; c < 3; ++c) {
                sum += top[left + c] + top[right + c] + bottom[left + c] + bottom[right + c];
            }
            grey[y * side + x] = static_cast<uint8_t>(sum / 12);
        }
    }
}

/// What the scope checks measured on one region: each check on its own, plus the numbers
/// behind them, so the checks can be tuned against real frames and tested separately.
/// `vignette || reticle` is what looksScoped() answers.
struct ScopeEvidence {
    bool vignette = false;       ///< Every corner dark while the middle is lit.
    bool reticle = false;        ///< The middle row and column darker than the rows beside them.
    int brightestCorner = 0;     ///< Brightest of the four corner block means (vignette).
    int centreMean = 0;          ///< Mean of the middle block (vignette).
    int cornerMean = 0;          ///< Mean of the four corner blocks (vignette).
    int darkestRow = 0;          ///< Darkest row mean near the middle (reticle).
    int rowReference = 0;        ///< Mean of the rows beside the middle band (reticle).
    int darkestColumn = 0;       ///< Darkest column mean near the middle (reticle).
    int columnReference = 0;     ///< Mean of the columns beside the middle band (reticle).
};

/// Runs both scope checks on one captured region and reports each on its own.
/// `rgba` is tightly packed RGBA, `side` by `side` pixels — the detector's region, centred on
/// the crosshair, which is where the scope's reticle sits. A region too small to hold the blocks
/// this reads says nothing.
inline ScopeEvidence analyseScope(const uint8_t* rgba, int side) {
    ScopeEvidence evidence;
    if (rgba == nullptr || side < 32) {
        return evidence;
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
    evidence.brightestCorner = brightestCorner;
    evidence.centreMean = centreMean;
    evidence.cornerMean = cornerMean;
    evidence.vignette = brightestCorner < kCornerDark && centreMean - cornerMean > kVignetteGap;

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
    evidence.darkestRow = darkestRow;
    evidence.rowReference = rowReference;
    evidence.darkestColumn = darkestColumn;
    evidence.columnReference = columnReference;
    evidence.reticle = rowReference - darkestRow > kLineGap && columnReference - darkestColumn > kLineGap;

    return evidence;
}

/// Tells from one captured region whether the player is looking through a scope.
///
/// A magnified scope leaves two signatures in the picture, and both are checked once a second,
/// not once a frame: a dark ring (vignette) where the scope's circle ends, and the scope's
/// reticle — long dark lines crossing the whole view through its centre. Either one says scoped.
///
/// Two things this does not do, on purpose. A red-dot sight has neither signature — only a
/// small dot — so it is not detected here; its gain step is the largest, and telling a red dot
/// from a red scene has no signal in this picture at all (38 red-dot ADS frames from the
/// measured set fire on neither this check nor the probe). And the checks are relative, not
/// absolute: a dark scene is dark everywhere, so corners are only read against the centre and
/// lines only against the rows beside them, and a uniformly dark picture says nothing.
///
/// Measured on 525 real scoped frames at the true region size (256 capture px of a 720 px
/// short edge), this fires 26.1% of the time — the vignette 2.5%, the reticle 23.6% — against
/// 0.3% false fires on hipfire: the region sits entirely inside the scope circle, so the ring
/// is never in it, and a thin reticle line barely moves a whole-row mean. The pipeline reads
/// the wider scope probe instead (analyseScopeProbe()), which finds 99.9% of the same scoped
/// frames for 0.02% false fires. This stays as the small-region check, tested, not as the
/// detector the pipeline uses.
///
/// `rgba` is tightly packed RGBA, `side` by `side` pixels — the detector's region, centred on
/// the crosshair, which is where the scope's reticle sits. A region too small to hold the blocks
/// this reads says nothing.
inline bool looksScoped(const uint8_t* rgba, int side) {
    const ScopeEvidence evidence = analyseScope(rgba, side);
    return evidence.vignette || evidence.reticle;
}

/// Builds the scope probe the circle check reads: the centre square of a captured frame
/// (side = the shorter edge, so it holds the whole scope circle), downscaled to `side` by
/// `side` greyscale by box-averaging, one byte a pixel.
///
/// `rgba` is the frame, `width` by `height` pixels, its rows `strideBytes` apart; `grey` takes
/// `side` * `side` bytes. A frame smaller than the probe, or a null pointer either way, writes
/// nothing. Pure pixels, no Android types, so the native tests can run it.
inline void makeScopeProbeGrey(const uint8_t* rgba, int width, int height, size_t strideBytes,
                               uint8_t* grey, int side) {
    if (rgba == nullptr || grey == nullptr || width <= 0 || height <= 0 || side <= 0 ||
        strideBytes < static_cast<size_t>(width) * 4) {
        return;
    }
    const int square = std::min(width, height);
    if (square < side) {
        return;
    }
    const int x0 = (width - square) / 2;
    const int y0 = (height - square) / 2;
    for (int ty = 0; ty < side; ++ty) {
        const int syA = y0 + ty * square / side;
        const int syB = y0 + (ty + 1) * square / side;
        for (int tx = 0; tx < side; ++tx) {
            const int sxA = x0 + tx * square / side;
            const int sxB = x0 + (tx + 1) * square / side;
            long sum = 0;
            long count = 0;
            for (int sy = syA; sy < syB; ++sy) {
                const uint8_t* row = rgba + static_cast<size_t>(sy) * strideBytes;
                for (int sx = sxA; sx < sxB; ++sx) {
                    const uint8_t* pixel = row + static_cast<size_t>(sx) * 4;
                    sum += (static_cast<int>(pixel[0]) + static_cast<int>(pixel[1]) +
                            static_cast<int>(pixel[2])) / 3;
                    ++count;
                }
            }
            grey[static_cast<size_t>(ty) * side + tx] =
                static_cast<uint8_t>(count > 0 ? sum / count : 0);
        }
    }
}

/// What the scope-circle check measured on one probe: the ring/interior brightness ratio
/// and the interior brightness behind it, so the check can be tuned against real frames.
struct ScopeProbeEvidence {
    bool scoped = false;     ///< Bright interior with a dark ring around it.
    float ringRatio = 0.0f;  ///< Darkest annulus mean over the interior mean.
    float interior = 0.0f;   ///< Mean brightness inside the circle (r < 0.50).
};

/// Runs the scope-circle check on one downscaled greyscale centre square — the picture the
/// capture hands over once a second for this, side by side pixels, one byte each.
///
/// This is the port of the Python scope-circle detector in the retrain scripts
/// (scope_circle.py), which scores 0.962 recall at 1.000 precision on 150 eye-checked frames: a radial brightness
/// profile from the centre, in bins 0.05 of the inscribed radius wide. A scoped view has a
/// bright interior (the game through the lens, r < 0.50) and a dark annulus (the scope tube)
/// at r = 0.55..0.95, much darker than the interior. The ratio ring/interior separates
/// cleanly: on 8,994 frames from 15 accepted scoped videos this port finds 814 of 815 scoped
/// frames for 2 false fires in 8,140 hipfire frames, with scoped ratios at a median of 0.20
/// (90th percentile 0.37) against 0.96 for hipfire (10th percentile 0.81), so the bar sits
/// at 0.55. A black frame (loading, intro) is never scoped: the interior must be above 35.
///
/// Why this exists beside looksScoped(): the detector's small region sits entirely inside the
/// scope circle at zoom, so it can never see the ring — on 525 real scoped frames at the true
/// region size the old vignette check fires 2.5% of the time and the reticle check 23.6%,
/// against 0.3% false fires on hipfire. The reticle's dark-pixel fraction is no better:
/// at the best separation it finds 35% of scoped frames for 2% false fires. The ring is the
/// signal that separates, and it needs the wider view.
///
/// A red-dot sight has no ring and no reticle lines, so it is not detected here either —
/// still explicitly unsupported, as before.
inline ScopeProbeEvidence analyseScopeProbe(const uint8_t* grey, int side) {
    ScopeProbeEvidence evidence;
    if (grey == nullptr || side < 32) {
        return evidence;
    }
    // Mean brightness per radial bin, bin width 0.05 of the inscribed radius. Bins past 19
    // (the square's corners, outside the inscribed circle) are not read.
    constexpr int kBins = 20;
    long sums[kBins] = {};
    long counts[kBins] = {};
    const float half = static_cast<float>(side) / 2.0f;
    const float centre = half;
    for (int y = 0; y < side; ++y) {
        const float dy = static_cast<float>(y) - centre + 0.5f;
        for (int x = 0; x < side; ++x) {
            const float dx = static_cast<float>(x) - centre + 0.5f;
            const float r = std::sqrt(dx * dx + dy * dy) / half;
            const int bin = static_cast<int>(r / 0.05f);
            if (bin < kBins) {
                sums[bin] += grey[static_cast<size_t>(y) * side + x];
                counts[bin] += 1;
            }
        }
    }
    float profile[kBins];
    for (int b = 0; b < kBins; ++b) {
        profile[b] = counts[b] > 0 ? static_cast<float>(sums[b]) / static_cast<float>(counts[b]) : 0.0f;
    }
    float interior = 0.0f;
    for (int b = 0; b < 10; ++b) {
        interior += profile[b];
    }
    interior /= 10.0f;
    float ring = profile[11];
    for (int b = 12; b < 19; ++b) {
        ring = std::min(ring, profile[b]);
    }
    evidence.interior = interior;
    evidence.ringRatio = ring / std::max(interior, 1e-6f);
    // A frame darker than this is black/loading, never scoped.
    constexpr float kMinInterior = 35.0f;
    // The ring mean below this share of the interior mean means scoped.
    constexpr float kRingRatio = 0.55f;
    evidence.scoped = interior > kMinInterior && evidence.ringRatio < kRingRatio;
    return evidence;
}

/// Tells from one downscaled greyscale centre square whether the player is looking through
/// a magnified scope: bright interior, dark ring. See analyseScopeProbe().
inline bool looksScopedProbe(const uint8_t* grey, int side) {
    return analyseScopeProbe(grey, side).scoped;
}

}  // namespace aimbuddy

#endif  // AIMBUDDY_CORE_SCOPE_DETECT_H
