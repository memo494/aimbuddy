#include "response_estimator.h"

#include <algorithm>
#include <cmath>

namespace aimbuddy {

namespace {

/// Measurements below this quality are not used.
constexpr float kMinQuality = 0.2f;

/// A slide measured over longer than this says too little about any one finger move.
constexpr int64_t kMaxIntervalNs = 150'000'000;

/// Two samples are compared with each other only when the second one starts no later than this after the first one ended.
constexpr int64_t kMaxGapNs = 40'000'000;

/// Finger travel (pixels) that must land in a sample's window for it to teach anything.
constexpr float kMinSampleTravel = 0.5f;

/// Share of the statistics kept with each informative sample: they fade over about a second.
constexpr double kKeep = 0.985;

/// Finger travel (squared, summed, in pixels per second squared) an axis needs before its gain is looked at at all.
constexpr double kMinAxisEnergy = 2.5e4;

/// The gain is pinned down to this share of itself (one standard error) when confidence is one half.
constexpr double kHalfConfidenceUncertainty = 0.2;

/// Measurements needed before the estimate can be fully trusted.
constexpr double kFullSampleCount = 4.0;

/// Gains outside this range are measurement mistakes.
constexpr float kMinGain = 0.05f;
constexpr float kMaxGain = 80.0f;

/// Least confidence at which a fit is taken to say anything about the gain.
constexpr double kMinConfidence = 0.3;

/// How far one sample's implied gain must be from the gain in use, as a factor, to count as
/// misfitting: below the ~2x step of scoping in, above ordinary noise and turn wobble.
constexpr double kStepRatio = 1.5;

/// How close one sample's implied gain must be to the gain in use, as a factor, for that axis
/// to count as fitting and so veto a misfit on the other axis: a noisy axis with barely enough
/// travel to speak can land inside the misfit threshold by chance, and its "fit" must not
/// overrule a clean misfit. Only a clear fit vetoes.
constexpr double kStepClearFitRatio = 1.25;

/// Informative samples in a row that must misfit in the same direction before a gain step is
/// declared. Three spans ~375 ms at the 8 detections/s of a real match, past the ~180 ms a
/// scope's reticle can bias the slides for.
constexpr int kStepSamples = 3;

/// Finger travel (pixels) a sample must carry along an axis for that axis's implied gain to say
/// anything: a ratio over a finger that barely moved is noise, not a step.
constexpr double kStepMinTravelPx = 2.0;

/// How confident the straight fit must be before a sample misfitting it counts towards a
/// step: a young fit's first estimate can be badly wrong, and the correct samples that follow
/// it then "misfit" it and declare a step that never happened. Four samples make a fit valid
/// (confidence 0.3) but not yet trustworthy; 0.7 is the level a fit that has seen enough clean
/// samples to pin the gain down reaches.
constexpr float kStepFitConfidence = 0.7f;

/// Samples the estimator must have rebuilt before the step detector arms: a young fit is
/// still finding its feet, and its first estimate can be badly wrong (it once read 2.04 for a
/// true gain of 0.75) — correct samples then "misfit" against it and declare a step that never
/// happened, throwing away the learning-in-progress. Four samples (one full estimate) is not
/// enough for the fit to be trusted; eight is. A step in a freshly switched state waits for
/// the extra four samples (~130 ms at the 33 ms camera-look spacing), which is cheap next to
/// a false reset.
constexpr int kStepArmSamples = 8;

/// Samples the estimator must have rebuilt since its last reset before the two fits disagreeing
/// counts against a step: just after a reset their delay is not yet pinned down, so they can
/// disagree for no reason at all.
constexpr int kStepVetoMinSamples = 8;

/// How much worse neighbouring delays must fit, in units of the variance of what the fit leaves
/// unexplained, for the delay to be believed. A fit that is worse by this much is unlikely to be so by chance.
constexpr double kDelayContrast = 9.0;

}  // namespace

void ResponseEstimator::setInvertY(bool invert) {
    if (invert != invertY_) {
        invertY_ = invert;
        straight_.y = Axis();   // what was learned about up and down had the opposite sign
        changes_.y = Axis();
    }
}

void ResponseEstimator::accumulate(Statistics& statistics, double slideX, double slideY, const FingerRates& fingerX, const FingerRates& fingerY, double weight) {
    const auto addTo = [&](Axis& axis, double slide, const FingerRates& finger) {
        for (int j = 0; j < kDelayCount; ++j) {
            axis.slideTimesFinger[j] = axis.slideTimesFinger[j] * kKeep + weight * slide * finger[j];
            axis.fingerSquared[j] = axis.fingerSquared[j] * kKeep + weight * finger[j] * finger[j];
        }
        axis.slideSquared = axis.slideSquared * kKeep + weight * slide * slide;
        axis.weight = axis.weight * kKeep + weight;
    };
    addTo(statistics.x, slideX, fingerX);
    addTo(statistics.y, slideY, fingerY);
}

void ResponseEstimator::addSample(const FingerLog& fingers, const SceneShift& shift) {
    const int64_t intervalNs = shift.toNs - shift.fromNs;
    if (intervalNs <= 0 || intervalNs > kMaxIntervalNs || shift.quality < kMinQuality ||
        !std::isfinite(shift.dx) || !std::isfinite(shift.dy)) {
        return;
    }

    // The finger travel that would reach this window for each delay being tried, as rates, together
    // with the slide's own rate.
    const double seconds = static_cast<double>(intervalNs) * 1e-9;
    Rates current;
    current.valid = true;
    current.toNs = shift.toNs;
    current.quality = shift.quality;
    current.slideX = static_cast<double>(shift.dx) / seconds;
    current.slideY = static_cast<double>(shift.dy) / seconds;
    float mostTravel = 0.0f;
    for (int j = 0; j < kDelayCount; ++j) {
        float travelX = 0.0f;
        float travelY = 0.0f;
        fingers.landedBetween(static_cast<float>(j) * kDelayStepS, shift.fromNs, shift.toNs, &travelX, &travelY);
        mostTravel = std::max(mostTravel, std::hypot(travelX, travelY));
        current.fingerX[j] = static_cast<double>(travelX) / seconds;
        current.fingerY[j] = static_cast<double>(travelY) / seconds;
    }

    const Rates before = previous_;
    previous_ = current;
    if (mostTravel < kMinSampleTravel) {
        return;   // a quiet moment: nothing to learn, and nothing to forget either
    }
    // Against the sample before it, when that one ended about when this one began.
    const bool follows = before.valid && shift.fromNs - before.toNs <= kMaxGapNs && shift.fromNs >= before.toNs - kMaxGapNs;
    noteSampleMisfit(current, before, follows, seconds);
    accumulate(straight_, current.slideX, current.slideY, current.fingerX, current.fingerY, shift.quality);
    ++samples_;

    if (!follows) {
        return;
    }
    FingerRates fingerChangeX;
    FingerRates fingerChangeY;
    for (int j = 0; j < kDelayCount; ++j) {
        fingerChangeX[j] = current.fingerX[j] - before.fingerX[j];
        fingerChangeY[j] = current.fingerY[j] - before.fingerY[j];
    }
    accumulate(changes_, current.slideX - before.slideX, current.slideY - before.slideY, fingerChangeX, fingerChangeY,
               static_cast<double>(shift.quality) * static_cast<double>(before.quality));
}

ResponseEstimator::Estimate ResponseEstimator::estimate() const {
    // The straight fit is the more exact one while the assist's finger is what turns the camera. Once the
    // player turns it too, the straight fit can still find a believable delay, near the right one, with a
    // gain that is far too low: that its delay stands out says nothing about its gain. What does give it away
    // is how well each fit pins its gain down, because the turning fills the straight fit's misfit. The fit
    // that is more confident is the one used; a tie goes to the straight one.
    const Estimate straight = fit(straight_);
    const Estimate changes = fit(changes_);
    if (changes.valid && (!straight.valid || changes.confidence > straight.confidence)) {
        return changes;
    }
    return straight;
}

ResponseEstimator::Estimate ResponseEstimator::fit(const Statistics& statistics) const {
    const Axis& axisX = statistics.x;
    const Axis& axisY = statistics.y;
    Estimate result;
    const auto mostEnergy = [](const Axis& axis) {
        return *std::max_element(axis.fingerSquared.begin(), axis.fingerSquared.end());
    };
    const bool useX = mostEnergy(axisX) >= kMinAxisEnergy;
    const bool useY = mostEnergy(axisY) >= kMinAxisEnergy;
    if (!useX && !useY) {
        return result;
    }

    // How badly a straight-line fit of slide against finger travel misses, for each delay. The
    // delay with the smallest miss is the one at which the finger's moves line up with the slides.
    const auto residualFor = [](const Axis& axis, int j) {
        if (axis.fingerSquared[j] < 1e-9) {
            return axis.slideSquared;
        }
        return axis.slideSquared - axis.slideTimesFinger[j] * axis.slideTimesFinger[j] / axis.fingerSquared[j];
    };
    std::array<double, kDelayCount> residual{};
    for (int j = 0; j < kDelayCount; ++j) {
        residual[j] = (useX ? residualFor(axisX, j) : 0.0) + (useY ? residualFor(axisY, j) : 0.0);
    }
    const int best = static_cast<int>(std::min_element(residual.begin(), residual.end()) - residual.begin());
    const double totalSlide = (useX ? axisX.slideSquared : 0.0) + (useY ? axisY.slideSquared : 0.0);
    if (totalSlide < 1e-9) {
        return result;
    }

    // Between tried delays: the lowest point of the parabola through the best fit and its neighbours.
    float delaySteps = static_cast<float>(best);
    if (best > 0 && best < kDelayCount - 1) {
        const double below = residual[best - 1];
        const double above = residual[best + 1];
        const double curvature = below - 2.0 * residual[best] + above;
        if (curvature > 1e-9) {
            delaySteps += static_cast<float>(std::clamp(0.5 * (below - above) / curvature, -0.5, 0.5));
        }
    }
    result.delayS = delaySteps * kDelayStepS;

    // A delay is only believed when fits at clearly different delays are worse than chance allows,
    // however much of the slide the player's own turning accounts for and no finger move explains.
    const int farBelow = std::max(best - 2, 0);
    const int farAbove = std::min(best + 2, kDelayCount - 1);
    const double neighbours = 0.5 * (residual[farBelow] + residual[farAbove]);
    const double usedSamples = (useX ? axisX.weight : 0.0) + (useY ? axisY.weight : 0.0);
    const double unexplainedVariance = std::max(residual[best], 0.0) / std::max(usedSamples - 2.0, 1.0);
    result.hasDelay = unexplainedVariance > 1e-12 ? (neighbours - residual[best]) / unexplainedVariance >= kDelayContrast
                                                  : neighbours - residual[best] > 1e-9;

    // How exactly each used axis pins down its gain: the standard error of a straight-line fit,
    // as a share of the gain. A few clean measurements pin it down well; many noisy ones may not.
    double uncertaintySum = 0.0;
    double usedWeight = 0.0;
    int usedAxes = 0;
    const auto addUncertainty = [&](const Axis& axis) {
        const double finger = axis.fingerSquared[best];
        if (finger < 1e-9 || axis.weight < 1.0) {
            return;
        }
        const double gain = std::fabs(axis.slideTimesFinger[best] / finger);
        const double misfit = std::max(residualFor(axis, best), 0.0);
        const double variance = misfit / std::max(axis.weight - 1.0, 1.0) / finger;
        uncertaintySum += std::sqrt(variance) / std::max(gain, 0.05);
        usedWeight += axis.weight;
        ++usedAxes;
    };
    if (useX) {
        addUncertainty(axisX);
    }
    if (useY) {
        addUncertainty(axisY);
    }
    if (usedAxes == 0) {
        return result;
    }
    // The confidence is how exactly the gain is pinned down, not how much of the slide the fit explains:
    // in a real match most of the slide is the player's own turning, which no finger move explains
    // and which averages out of the gain given enough moves.
    const double uncertainty = uncertaintySum / usedAxes;
    const double ratio = uncertainty / kHalfConfidenceUncertainty;
    const double pinnedDown = 1.0 / (1.0 + ratio * ratio);
    const double seen = std::min(1.0, (usedWeight / usedAxes) / kFullSampleCount);
    result.confidence = static_cast<float>(pinnedDown * seen);

    if (useX && axisX.fingerSquared[best] > 1e-9) {
        result.gainX = static_cast<float>(-axisX.slideTimesFinger[best] / axisX.fingerSquared[best]);
        result.hasGainX = result.gainX >= kMinGain && result.gainX <= kMaxGain;
    }
    if (useY && axisY.fingerSquared[best] > 1e-9) {
        const double slope = axisY.slideTimesFinger[best] / axisY.fingerSquared[best];
        result.gainY = static_cast<float>(invertY_ ? slope : -slope);
        result.hasGainY = result.gainY >= kMinGain && result.gainY <= kMaxGain;
    }
    result.valid = result.confidence >= kMinConfidence && (result.hasGainX || result.hasGainY);
    return result;
}

void ResponseEstimator::scale(Statistics& statistics, double factor) {
    const auto scaleAxis = [&](Axis& axis) {
        for (int j = 0; j < kDelayCount; ++j) {
            axis.slideTimesFinger[j] *= factor;
            axis.fingerSquared[j] *= factor;
        }
        axis.slideSquared *= factor;
        axis.weight *= factor;
    };
    scaleAxis(statistics.x);
    scaleAxis(statistics.y);
}

void ResponseEstimator::noteSampleMisfit(const Rates& sample, const Rates& before, bool follows, double seconds) {
    // Only a state that has learned can be contradicted: with fewer samples than the detector's
    // arming count, the fit is still finding its feet and any ratio against it is noise.
    if (samples_ < kStepArmSamples) {
        return;
    }
    const Estimate fitted = fit(straight_);
    if (!fitted.valid) {
        // The fit cannot judge this sample — conflicting data has just dropped its
        // confidence, which is what a step does to a young fit. That is absence of evidence,
        // not evidence against a step, so the run stands as it was, the way a silent sample
        // leaves it.
        return;
    }
    // RETUNE E7: a misfit only counts against a fit that can be trusted. A young fit's first
    // estimate can be badly wrong (it once read 2.04 for a true gain of 0.75), and the correct
    // samples that follow it then "misfit" it and declare a step that never happened — on the
    // first scope-in, where the estimator starts empty and there is no old statistic to
    // contradict, that false reset is pure cost. Below this confidence the fit is still
    // finding its feet, so the sample says nothing either way and the run stands as it was.
    if (fitted.confidence < kStepFitConfidence) {
        return;
    }
    const double logThreshold = std::log(kStepRatio);
    // A smooth turn of the player's own fills the straight fit's misfit but drops out of the
    // changes fit, while a gain step moves both fits together: the straight gain a turn reports
    // can be half the true one, and the changes fit still reads it right. So when the changes
    // fit has anything to say, the two fits must agree before a misfit counts — a sample that
    // misfits a straight fit the changes fit contradicts is a turn, not a step. Where the
    // changes fit has no data (samples further apart than the 40 ms it compares), it stays
    // silent and the straight fit decides on its own. This only applies once the estimator has
    // rebuilt past its first few samples: just after a reset the two fits are young, their
    // delay is not yet pinned down, and they can disagree for no reason at all — a veto there
    // would blind the detector exactly when a second step can land.
    const Estimate fittedChanges = fit(changes_);
    if (samples_ >= kStepVetoMinSamples && fittedChanges.valid) {
        const auto disagrees = [&](float straightGain, bool hasStraight, float changesGain, bool hasChanges) {
            return hasStraight && hasChanges && straightGain >= kMinGain && changesGain >= kMinGain &&
                   std::fabs(std::log(changesGain / straightGain)) > logThreshold;
        };
        if (disagrees(fitted.gainX, fitted.hasGainX, fittedChanges.gainX, fittedChanges.hasGainX) ||
            disagrees(fitted.gainY, fitted.hasGainY, fittedChanges.gainY, fittedChanges.hasGainY)) {
            misfitStreak_ = 0;
            return;
        }
    }
    // The delay the fit trusts: the sample's implied gain is read at that delay, where the
    // finger's moves line up with the slides.
    const int best = static_cast<int>(std::clamp(std::lround(fitted.delayS / kDelayStepS), 0L, static_cast<long>(kDelayCount) - 1));
    // Each axis on its own: the gain the sample implies, against the gain in use. An axis only
    // speaks when the finger moved far enough along it in this window for the ratio to mean
    // anything, and when the fit has a gain for it at all. A slide that went with the finger
    // instead of against it is the player's own turn in this sample, not the camera's answer,
    // so that axis stays silent. A sample counts as misfitting only when every axis that speaks
    // misfits, all in the same direction: a real step moves both axes together, while a turn
    // can confound one and leave the other fitting.
    int spoken = 0;            // agreed misfit direction of the axes that misfit, 0 when none misfit
    bool anyFits = false;      // an axis that speaks and fits the gain in use
    bool axesDisagree = false;
    const auto checkAxis = [&](double slideRate, double fingerRate, float fittedGain, bool hasGain, bool invert) {
        if (!hasGain || fittedGain < kMinGain) {
            return;
        }
        const double travelPx = std::fabs(fingerRate * seconds);
        if (travelPx < kStepMinTravelPx || std::fabs(fingerRate) < 1e-9) {
            return;
        }
        const double slope = slideRate / fingerRate;
        const double implied = invert ? slope : -slope;
        if (!(implied > 0.0)) {
            return;
        }
        const double logRatio = std::log(implied / static_cast<double>(fittedGain));
        if (std::fabs(logRatio) <= logThreshold) {
            // A clear fit on this axis vetoes a misfit on the other: a real step moves both
            // axes together. A fit that is only just inside the misfit threshold is as likely
            // to be noise on a short-travel axis, so it does not veto.
            if (std::fabs(logRatio) <= std::log(kStepClearFitRatio)) {
                anyFits = true;
            }
            return;
        }
        const int axisDirection = logRatio > 0.0 ? 1 : -1;
        if (spoken != 0 && spoken != axisDirection) {
            axesDisagree = true;
            return;
        }
        spoken = axisDirection;
    };
    checkAxis(sample.slideX, sample.fingerX[best], fitted.gainX, fitted.hasGainX, false);
    checkAxis(sample.slideY, sample.fingerY[best], fitted.gainY, fitted.hasGainY, invertY_);
    if (axesDisagree || anyFits) {
        // A sample that fits, or whose axes disagree, is evidence against a step: the run ends.
        misfitStreak_ = 0;
        return;
    }
    if (spoken == 0) {
        // No axis speaks: the sample says nothing, so the run stands as it was — a quiet
        // moment, or the finger turning around, is not a contradiction.
        return;
    }
    // The changes fit's word on this one sample, when the sample before it is close enough in
    // time to compare with: how the slide changed against how the finger travel changed drops
    // a smooth turn of the player's own out, where the straight fit keeps it in. A pair that
    // fits the changes gain contradicts a step outright, however the straight fit reads it;
    // a pair that misfits the changes gain the same way confirms it. When the pair does not
    // follow, or the finger barely changed between the two samples, the changes fit has
    // nothing to say about this sample and the straight fit decides on its own.
    if (follows && fittedChanges.valid) {
        const int bestChanges =
            static_cast<int>(std::clamp(std::lround(fittedChanges.delayS / kDelayStepS), 0L, static_cast<long>(kDelayCount) - 1));
        int changesSpoken = 0;
        bool changesFits = false;
        const auto checkChange = [&](double slideRate, double beforeSlideRate, double fingerRate, double beforeFingerRate,
                                     float fittedGain, bool hasGain, bool invert) {
            if (!hasGain || fittedGain < kMinGain) {
                return;
            }
            const double fingerChange = fingerRate - beforeFingerRate;
            const double travelPx = std::fabs(fingerChange * seconds);
            if (travelPx < kStepMinTravelPx || std::fabs(fingerChange) < 1e-9) {
                return;
            }
            const double slope = (slideRate - beforeSlideRate) / fingerChange;
            const double implied = invert ? slope : -slope;
            if (!(implied > 0.0)) {
                return;
            }
            const double logRatio = std::log(implied / static_cast<double>(fittedGain));
            if (std::fabs(logRatio) <= logThreshold) {
                // Only a clear fit contradicts: a pair whose implied gain merely lands inside
                // the misfit threshold may be noise on a small finger change.
                if (std::fabs(logRatio) <= std::log(kStepClearFitRatio)) {
                    changesFits = true;
                }
                return;
            }
            const int axisDirection = logRatio > 0.0 ? 1 : -1;
            if (changesSpoken != 0 && changesSpoken != axisDirection) {
                changesSpoken = 0;
                changesFits = true;   // the axes disagree: not a confirmation
                return;
            }
            changesSpoken = axisDirection;
        };
        checkChange(sample.slideX, before.slideX, sample.fingerX[bestChanges], before.fingerX[bestChanges], fittedChanges.gainX,
                    fittedChanges.hasGainX, false);
        checkChange(sample.slideY, before.slideY, sample.fingerY[bestChanges], before.fingerY[bestChanges], fittedChanges.gainY,
                    fittedChanges.hasGainY, invertY_);
        if (changesFits || (changesSpoken != 0 && changesSpoken != spoken)) {
            misfitStreak_ = 0;
            return;
        }
    }
    // Consecutive samples in the same direction add up; one the other way restarts the count.
    if (misfitStreak_ == 0 || (misfitStreak_ > 0) == (spoken > 0)) {
        misfitStreak_ += spoken;
    } else {
        misfitStreak_ = spoken;
    }
}

bool ResponseEstimator::stepSuspected() const {
    // RETUNE E2a: the both-directions finger rule is dropped. It was meant to keep a steady
    // turn from looking like a step, but the finger only moves both ways across a strafe
    // reversal (~500 ms), so a step had to wait for a reversal before it could be declared —
    // detection took ~350 ms at 8/s and sometimes never fired at all when noise broke the
    // streak first. The same-direction rule and the changes fit's vetoes are the turn guards
    // now; the follow bench (turn-heavy, no step) is the control that they hold.
    // RETUNE E3: the detector arms only once the fit has rebuilt past eight samples, so a
    // young fit's noisy first estimate cannot be "contradicted" by the correct samples
    // that follow it. (Arming at four was tried: it did not improve the untold settle — the
    // streak, not the arming, is the bottleneck — and it raised the told false fires.)
    // (E6, two misfits instead of three, was tried and reverted: it false-fired on the
    // turn-heavy follow bench (0.2 resets at 15/s) and nearly tripled the told false fires.)
    return samples_ >= kStepArmSamples && std::abs(misfitStreak_) >= kStepSamples;
}

void ResponseEstimator::forgetFast(double factor) {
    const double kept = std::clamp(factor, 0.0, 1.0);
    scale(straight_, kept);
    scale(changes_, kept);
    samples_ = 0;
    misfitStreak_ = 0;
}

void ResponseEstimator::reset() {
    straight_ = Statistics();
    changes_ = Statistics();
    previous_ = Rates();
    samples_ = 0;
    misfitStreak_ = 0;
}

}  // namespace aimbuddy
