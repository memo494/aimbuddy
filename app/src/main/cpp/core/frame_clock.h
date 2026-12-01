#ifndef AIMBUDDY_CORE_FRAME_CLOCK_H
#define AIMBUDDY_CORE_FRAME_CLOCK_H

#include <cstdint>

#if defined(__linux__)
#include <ctime>
#endif

namespace aimbuddy {

/**
 * Puts the timestamps of captured frames on the steady clock (CLOCK_MONOTONIC) the rest of the
 * pipeline uses.
 *
 * Which clock an ImageReader stamps its frames with depends on who fills it: a virtual display is
 * normally stamped on CLOCK_MONOTONIC, a camera may use CLOCK_BOOTTIME, which runs ahead of it by
 * the time the device has spent asleep. Instead of guessing for every frame, the clock is decided
 * once from frames that can only be read one way, then kept for the session. A frame that does not
 * fit takes the fallback time (when it arrived), as the capture always did.
 *
 * Not thread safe: used only on the capture thread.
 */
class FrameClock {
public:
    enum class Source { Unknown, Monotonic, Boottime };

    /// Both clocks read at one moment. CLOCK_MONOTONIC is read either side of CLOCK_BOOTTIME and
    /// the two averaged, so a thread switch between the reads cannot skew the offset.
    struct Now {
        int64_t monotonicNs = 0;
        int64_t boottimeNs = 0;
    };

    /// A frame older than this, or newer than now by more than the skew, is not believed.
    static constexpr int64_t kMaxFrameAgeNs = 500'000'000;
    static constexpr int64_t kMaxFutureSkewNs = 2'000'000;
    /// Below this the two clocks agree well enough to be read as one (no sleep since boot): stamps count as CLOCK_MONOTONIC.
    static constexpr int64_t kSameClockNs = 2'000'000;
    /// Frames, read only one way, needed in a row before a clock is chosen.
    static constexpr int kVotesToDecide = 5;
    /// Frames in a row that do not fit the chosen clock before it is decided again.
    static constexpr int kMissesToForget = 30;

    static Now readNow() {
        Now now;
#if defined(__linux__)
        timespec before{}, boot{}, after{};
        clock_gettime(CLOCK_MONOTONIC, &before);
        clock_gettime(CLOCK_BOOTTIME, &boot);
        clock_gettime(CLOCK_MONOTONIC, &after);
        const int64_t beforeNs = toNs(before);
        now.monotonicNs = beforeNs + (toNs(after) - beforeNs) / 2;
        now.boottimeNs = toNs(boot);
#endif
        return now;
    }

    /// Forgets the decided clock. Call when a capture session starts.
    void reset() {
        source_ = Source::Unknown;
        votesFor_ = Source::Unknown;
        votes_ = 0;
        misses_ = 0;
    }

    Source source() const { return source_; }

    /// The capture time of a frame stamped `rawNs`, on CLOCK_MONOTONIC, or `fallbackNs` when the stamp cannot be used.
    int64_t toMonotonic(int64_t rawNs, const Now& now, int64_t fallbackNs) {
        if (rawNs <= 0 || now.monotonicNs <= 0) {
            return fallbackNs;
        }
        const int64_t offsetNs = now.boottimeNs > 0 ? now.boottimeNs - now.monotonicNs : 0;
        const bool fitsMonotonic = plausibleAge(now.monotonicNs - rawNs);
        const bool fitsBoottime = offsetNs > kSameClockNs && plausibleAge(now.boottimeNs - rawNs);

        if (source_ != Source::Unknown) {
            const bool fits = source_ == Source::Monotonic ? fitsMonotonic : fitsBoottime;
            if (fits) {
                misses_ = 0;
                return source_ == Source::Monotonic ? rawNs : rawNs - offsetNs;
            }
            if (++misses_ >= kMissesToForget) {
                reset();
            }
            return fallbackNs;
        }

        // Not decided yet: only a frame that can be read one way counts towards a decision.
        Source reading = Source::Unknown;
        if (fitsMonotonic && !fitsBoottime) {
            reading = Source::Monotonic;
        } else if (fitsBoottime && !fitsMonotonic) {
            reading = Source::Boottime;
        }
        if (reading == Source::Unknown) {
            // Fits neither clock, or both (BOOTTIME only slightly ahead): not trusted either way.
            votes_ = 0;
            return fallbackNs;
        }
        votes_ = reading == votesFor_ ? votes_ + 1 : 1;
        votesFor_ = reading;
        if (votes_ >= kVotesToDecide) {
            source_ = reading;
            misses_ = 0;
        }
        return reading == Source::Monotonic ? rawNs : rawNs - offsetNs;
    }

private:
#if defined(__linux__)
    static int64_t toNs(const timespec& ts) { return static_cast<int64_t>(ts.tv_sec) * 1'000'000'000LL + ts.tv_nsec; }
#endif

    static bool plausibleAge(int64_t ageNs) { return ageNs >= -kMaxFutureSkewNs && ageNs <= kMaxFrameAgeNs; }

    Source source_ = Source::Unknown;
    Source votesFor_ = Source::Unknown;
    int votes_ = 0;
    int misses_ = 0;
};

}  // namespace aimbuddy

#endif  // AIMBUDDY_CORE_FRAME_CLOCK_H
