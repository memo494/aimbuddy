#include "core/frame_clock.h"
#include "test_harness.h"

using aimbuddy::FrameClock;

namespace {

constexpr int64_t kMs = 1'000'000;
constexpr int64_t kMonoStartNs = 100'000 * kMs;  // 100 s since boot, awake
constexpr int64_t kSleptNs = 60'000 * kMs;       // a minute asleep: BOOTTIME runs 60 s ahead

FrameClock::Now nowAt(int64_t monoNs, int64_t sleptNs = kSleptNs) {
    FrameClock::Now now;
    now.monotonicNs = monoNs;
    now.boottimeNs = monoNs + sleptNs;
    return now;
}

/// Feeds `frames` 60 Hz frames, each 20 ms old when it arrives, stamped on BOOTTIME or MONOTONIC.
/// Returns how many came out at their true CLOCK_MONOTONIC capture time.
int feed(FrameClock& clock, int frames, bool boottime, int64_t startNs = kMonoStartNs, int64_t sleptNs = kSleptNs) {
    int exact = 0;
    for (int i = 0; i < frames; ++i) {
        const int64_t arrivalNs = startNs + i * 16 * kMs;
        const int64_t captureNs = arrivalNs - 20 * kMs;
        const int64_t raw = boottime ? captureNs + sleptNs : captureNs;
        if (clock.toMonotonic(raw, nowAt(arrivalNs, sleptNs), arrivalNs) == captureNs) {
            ++exact;
        }
    }
    return exact;
}

}  // namespace

TEST(frame_clock_keeps_monotonic_stamps) {
    FrameClock clock;
    CHECK(feed(clock, 30, false) == 30);
    CHECK(clock.source() == FrameClock::Source::Monotonic);
}

TEST(frame_clock_moves_boottime_stamps_onto_monotonic) {
    FrameClock clock;
    CHECK(feed(clock, 30, true) == 30);
    CHECK(clock.source() == FrameClock::Source::Boottime);
}

TEST(frame_clock_reads_stamps_as_monotonic_when_the_clocks_agree) {
    // No sleep since boot: the two clocks are one, and every stamp is used as it is.
    FrameClock clock;
    CHECK(feed(clock, 30, false, kMonoStartNs, 0) == 30);
    CHECK(clock.source() == FrameClock::Source::Monotonic);
}

TEST(frame_clock_recovers_when_boottime_stamps_start_before_any_sleep) {
    // BOOTTIME stamps read as CLOCK_MONOTONIC while the clocks agree; after the phone sleeps they
    // stop fitting, and the clock is decided again instead of every frame falling back for good.
    FrameClock clock;
    feed(clock, 10, true, kMonoStartNs, 0);
    CHECK(clock.source() == FrameClock::Source::Monotonic);
    const int64_t laterNs = kMonoStartNs + 5'000 * kMs;
    feed(clock, FrameClock::kMissesToForget + FrameClock::kVotesToDecide, true, laterNs);
    CHECK(clock.source() == FrameClock::Source::Boottime);
    CHECK(feed(clock, 10, true, laterNs + 2'000 * kMs) == 10);
}

TEST(frame_clock_falls_back_on_stamps_from_another_clock_or_unit) {
    FrameClock clock;
    const FrameClock::Now now = nowAt(kMonoStartNs);
    const int64_t fallback = kMonoStartNs;
    CHECK(clock.toMonotonic(1'790'000'000'000'000'000LL, now, fallback) == fallback);  // wall clock
    CHECK(clock.toMonotonic(kMonoStartNs / kMs, now, fallback) == fallback);           // milliseconds
    CHECK(clock.toMonotonic(0, now, fallback) == fallback);
    CHECK(clock.toMonotonic(-500, now, fallback) == fallback);
    CHECK(clock.source() == FrameClock::Source::Unknown);
}

TEST(frame_clock_ambiguous_stamps_fall_back_until_decided) {
    // BOOTTIME only 100 ms ahead: a 20 ms old frame fits both clocks, so it is not trusted either way.
    FrameClock clock;
    const int64_t arrivalNs = kMonoStartNs;
    const int64_t raw = arrivalNs - 20 * kMs;
    CHECK(clock.toMonotonic(raw, nowAt(arrivalNs, 100 * kMs), arrivalNs) == arrivalNs);
    CHECK(clock.source() == FrameClock::Source::Unknown);
}

TEST(frame_clock_one_odd_frame_does_not_change_the_decision) {
    FrameClock clock;
    feed(clock, 10, false);
    const int64_t arrivalNs = kMonoStartNs + 10 * 16 * kMs;
    // One frame stamped a whole second ago does not fit: it takes its arrival time...
    CHECK(clock.toMonotonic(arrivalNs - 1'000 * kMs, nowAt(arrivalNs), arrivalNs) == arrivalNs);
    // ...and the clock stays decided.
    CHECK(clock.source() == FrameClock::Source::Monotonic);
    CHECK(feed(clock, 10, false, arrivalNs + 16 * kMs) == 10);
}

TEST(frame_clock_decides_again_after_the_source_changes) {
    FrameClock clock;
    feed(clock, 10, false);
    CHECK(clock.source() == FrameClock::Source::Monotonic);
    // The source switches to BOOTTIME stamps: after enough misses the clock is decided afresh.
    const int64_t laterNs = kMonoStartNs + 1'000 * kMs;
    feed(clock, FrameClock::kMissesToForget + FrameClock::kVotesToDecide, true, laterNs);
    CHECK(clock.source() == FrameClock::Source::Boottime);
    CHECK(feed(clock, 10, true, laterNs + 2'000 * kMs) == 10);
}

TEST(frame_clock_reset_forgets_the_decision) {
    FrameClock clock;
    feed(clock, 10, true);
    CHECK(clock.source() == FrameClock::Source::Boottime);
    clock.reset();
    CHECK(clock.source() == FrameClock::Source::Unknown);
}
