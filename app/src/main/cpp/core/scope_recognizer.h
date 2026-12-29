#ifndef AIMBUDDY_CORE_SCOPE_RECOGNIZER_H
#define AIMBUDDY_CORE_SCOPE_RECOGNIZER_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace aimbuddy {

/// Small nearest-prototype classifier. A centred optic stays put as the player pans.
/// We keep a coarse contrast descriptor, without colour or full frames. Slot 0
/// means unknown and deliberately has no template.
class ScopeRecognizer {
public:
    static constexpr int kCount = 7;
    static constexpr int kSide = 64;
    using Signature = std::array<int8_t, 16 * 16>;
    using Library = std::array<Signature, kCount>;
    enum class Status { kEmpty, kLearning, kFailed, kSaved };

    void reset() {
        learning_ = failed_ = candidate_ = match_ = 0;
        previousNs_ = 0;
        previousRing_ = magnified_ = false;
    }
    void load(const Library& data) { reset(); library_ = data; }
    const Library& library() const { return library_; }

    bool magnified() const { return magnified_; }

    Status status(int slot) const {
        if (!valid(slot)) return Status::kEmpty;
        if (learning_ == slot) return Status::kLearning;
        if (failed_ == slot) return Status::kFailed;
        return library_[slot] == Signature{} ? Status::kEmpty : Status::kSaved;
    }
    void forget(int slot) {
        if (!valid(slot)) return;
        library_[slot] = {};
        reset();
    }
    void learn(int slot, int64_t nowNs) {
        if (!valid(slot)) return;
        reset();
        learning_ = slot;
        sampleAfterNs_ = nowNs + 3'000'000'000;
        samples_ = 0;
    }

    /// Use two consecutive confident decisions. A lost or ambiguous sight falls
    /// back to shared calibration, never the nearest sight at any cost.
    int observe(const uint8_t* grey, bool ring, int64_t nowNs, bool automatic) {
        // The ring also controls the capture area without automatic sight recognition.
        // Ignore a single dark doorway or a flash, and never combine frames across a stall.
        if (!grey || nowNs <= previousNs_ || nowNs - previousNs_ > 500'000'000) {
            candidate_ = match_ = 0;
            previousRing_ = magnified_ = false;
            if (!grey) return 0;
        }
        if (ring == previousRing_) magnified_ = ring;
        previousRing_ = ring;
        previousNs_ = nowNs;
        if (!automatic && !learning_) {
            candidate_ = match_ = 0;
            return 0;
        }
        if (learning_ && nowNs < sampleAfterNs_) return 0;
        const Signature sample = describe(grey, ring);
        if (learning_) {
            if (nowNs > sampleAfterNs_ + 2'000'000'000 || !compatible(learning_, ring) || sample == Signature{}) {
                failed_ = learning_;
                learning_ = 0;
                return 0;
            }
            examples_[samples_++] = sample;
            if (samples_ == kSamples) {
                Signature average{};
                for (size_t i = 0; i < average.size(); ++i) {
                    int sum = 0;
                    for (const auto& example : examples_) sum += example[i];
                    average[i] = static_cast<int8_t>(sum / kSamples);
                }
                // Ignore a brief muzzle flash or a moving target in up to two of the six samples.
                int consistent = 0;
                for (const auto& example : examples_) {
                    if (similarity(average, example) >= 0.75f) ++consistent;
                }
                if (consistent >= 4) library_[learning_] = average;
                else failed_ = learning_;
                learning_ = 0;
            }
            return 0;
        }
        float best = 0.0f, second = 0.0f;
        int slot = 0;
        for (int i = 1; i < kCount; ++i) {
            if (!compatible(i, ring)) continue;
            const float score = similarity(library_[i], sample);
            if (score > best) {
                second = best;
                best = score;
                slot = i;
            } else {
                second = std::max(second, score);
            }
        }
        if (best < (ring ? 0.60f : 0.78f) || best - second < 0.08f) slot = 0;
        if (candidate_ == slot) match_ = slot;
        else if (candidate_ != match_ && slot != match_) match_ = 0;   // two misses, even if they disagree
        candidate_ = slot;
        return match_;
    }

private:
    static constexpr int kSamples = 6;
    static bool valid(int slot) { return slot > 0 && slot < kCount; }
    static bool compatible(int slot, bool ring) { return (slot > 1) == ring; }

    static Signature darkHousing(const uint8_t* grey) {
        // Pool darkness in an annulus around the lens. The reticle, sky and bright
        // muzzle flashes contribute little, but the dark housing stays distinctive.
        Signature result{};
        int total = 0, count = 0;
        for (int y = 0; y < 16; ++y) {
            for (int x = 0; x < 16; ++x) {
                const int dx = 2 * x - 15, dy = 2 * y - 15;
                const int r2 = dx * dx + dy * dy;
                if (r2 < 9 || r2 > 368) {
                    result[y * 16 + x] = -1;
                    continue;
                }
                int sum = 0;
                for (int j = 0; j < 4; ++j) {
                    for (int i = 0; i < 4; ++i) {
                        sum += std::max(0, 60 - grey[(4 * y + j) * kSide + 4 * x + i]);
                    }
                }
                result[y * 16 + x] = static_cast<int8_t>(sum / 16);
                total += sum / 16;
                ++count;
            }
        }
        int energy = 0;
        for (auto& cell : result) {
            cell = static_cast<int8_t>(cell < 0 ? 0 : cell - total / count);
            energy += cell * cell;
        }
        return energy < 5000 ? Signature{} : result;
    }

    static Signature describe(const uint8_t* grey, bool ring) {
        if (ring) return darkHousing(grey);
        // Pool 4x4 cells then subtract the surrounding brightness. Edges tied
        // to the housing survive changes of scenery and overall exposure.
        std::array<int, 256> cells{};
        for (int y = 0; y < kSide; ++y) {
            for (int x = 0; x < kSide; ++x) cells[(y / 4) * 16 + x / 4] += grey[y * kSide + x];
        }
        Signature result{};
        int energy = 0;
        for (int y = 1; y < 15; ++y) {
            for (int x = 1; x < 15; ++x) {
                const int i = y * 16 + x;
                const int contrast = (4 * cells[i] - cells[i - 1] - cells[i + 1] - cells[i - 16] - cells[i + 16]) / 64;
                result[i] = static_cast<int8_t>(std::clamp(contrast, -100, 100));
                energy += result[i] * result[i];
            }
        }
        return energy < 5000 ? Signature{} : result;
    }

    static float similarity(const Signature& a, const Signature& b) {
        int ab = 0, aa = 0, bb = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            ab += a[i] * b[i];
            aa += a[i] * a[i];
            bb += b[i] * b[i];
        }
        return aa && bb ? ab / std::sqrt(static_cast<float>(aa) * bb) : 0.0f;
    }

    Library library_{};
    int learning_ = 0, failed_ = 0;
    int64_t sampleAfterNs_ = 0, previousNs_ = 0;
    std::array<Signature, kSamples> examples_{};
    int samples_ = 0;
    bool previousRing_ = false, magnified_ = false;
    int candidate_ = 0, match_ = 0;
};

}  // namespace aimbuddy
#endif
