// Tests for the delay-compensated Kalman filter (core/delay_kalman.h).
//
// The first two tests are Claude's demo (demo.cpp) ported into the repo's
// test conventions: the same two scenarios, the same fixed seed, the same
// conditions (8 detections/s, each 124 ms old, ~4 px noise). They reproduce
// the demo's numbers from inside the repo, so the claims in the header are
// checked on every test run instead of living in a throwaway file.

#include <cmath>
#include <random>
#include <vector>

#include "core/delay_kalman.h"
#include "test_harness.h"

namespace {

constexpr double kTwoPi = 6.283185307179586;

// Truth for the demo's two scenarios: 0 is a zig-zag at 400 px/s that turns
// every 0.5 s, 1 is a smooth back-and-forth with a 3 s period (~630 px/s peak).
struct Truth {
    double x, y;
};

Truth truthAt(int scenario, double t) {
    if (scenario == 1) {
        return {640 + 300 * std::sin(kTwoPi * t / 3.0), 300 + 60 * std::sin(t)};
    }
    const double period = 0.5, speed = 400.0;
    const double k = std::floor(t / period);
    const double tau = t - k * period;
    const double dir = (static_cast<long>(k) % 2 == 0) ? 1.0 : -1.0;
    const double base = (static_cast<long>(k) % 2 == 0) ? 0.0 : speed * period;
    return {500 + base + dir * speed * tau, 300 + 60 * std::sin(t)};
}

/// Runs one demo scenario and returns the RMS error of the naive last
/// detection and of the filter, in pixels.
void runDemoScenario(int scenario, double* naiveRms, double* filterRms) {
    const double detRate = 8.0, age = 0.124, display = 0.030, dtDisp = 1.0 / 60.0;
    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 4.0);

    dk::Config cfg;
    cfg.displayLatency = display;
    cfg.framePeriod = 1.0 / detRate;
    dk::DelayKalman2D kf(cfg);

    struct Pending {
        double arrive;
        dk::Measurement m;
    };
    std::vector<Pending> pending;
    double nextCap = 0;
    double lastNaiveX = 0, lastNaiveY = 0;
    bool haveNaive = false;

    double seNaive = 0, seKf = 0;
    int n = 0;
    for (double now = 0; now < 20.0; now += dtDisp) {
        while (nextCap <= now) {
            Truth tr = truthAt(scenario, nextCap);
            pending.push_back({nextCap + age, {nextCap, tr.x + noise(rng), tr.y + noise(rng), 60}});
            nextCap += 1.0 / detRate;
        }
        for (auto it = pending.begin(); it != pending.end();) {
            if (it->arrive <= now) {
                kf.addMeasurement(it->m);
                lastNaiveX = it->m.x;
                lastNaiveY = it->m.y;
                haveNaive = true;
                it = pending.erase(it);
            } else {
                ++it;
            }
        }
        if (!haveNaive || now < 1.0) {
            continue;  // warm-up
        }
        // Error is measured where the target IS when the output reaches the screen.
        Truth tgt = truthAt(scenario, now + display);
        dk::Output o = kf.predict(now);
        seNaive += (lastNaiveX - tgt.x) * (lastNaiveX - tgt.x) + (lastNaiveY - tgt.y) * (lastNaiveY - tgt.y);
        seKf += (o.x - tgt.x) * (o.x - tgt.x) + (o.y - tgt.y) * (o.y - tgt.y);
        ++n;
    }
    *naiveRms = std::sqrt(seNaive / n);
    *filterRms = std::sqrt(seKf / n);
}

}  // namespace

TEST(delay_kalman_halves_smooth_motion_error_at_8_per_second_124_ms) {
    double naive = 0, filter = 0;
    runDemoScenario(1, &naive, &filter);
    std::printf("    smooth back-and-forth: naive %.1f px, delay Kalman %.1f px\n", naive, filter);
    // The demo's numbers, with room for compiler differences: 96.6 -> 48.6 px.
    CHECK(naive > 85.0);
    CHECK(filter < naive * 0.65);
    CHECK(filter < 60.0);
}

TEST(delay_kalman_zigzag_is_limited_by_measurement_rate_not_the_filter) {
    double naive = 0, filter = 0;
    runDemoScenario(0, &naive, &filter);
    std::printf("    zig-zag 400 px/s: naive %.1f px, delay Kalman %.1f px\n", naive, filter);
    // The demo's numbers: 75.0 -> 72.7 px. A sharp turn every 0.5 s gives only
    // ~4 measurements per direction at 8/s, so no predictor can do much better;
    // the filter must at least not do worse than the last detection.
    CHECK(naive > 65.0);
    CHECK(filter <= naive + 1.0);
}

TEST(delay_kalman_replays_out_of_order_measurements_to_the_same_state) {
    // The same four measurements, once in order and once with the last two
    // swapped on arrival: the rollback/replay must land in the same place.
    dk::DelayKalman2D inOrder, shuffled;
    const double xs[] = {500.0, 550.0, 600.0, 650.0};
    for (int i = 0; i < 4; ++i) {
        inOrder.addMeasurement({i * 0.125, xs[i], 300.0, 60.0});
    }
    shuffled.addMeasurement({0.0, xs[0], 300.0, 60.0});
    shuffled.addMeasurement({0.125, xs[1], 300.0, 60.0});
    shuffled.addMeasurement({0.375, xs[3], 300.0, 60.0});
    shuffled.addMeasurement({0.25, xs[2], 300.0, 60.0});
    const dk::Output a = inOrder.predict(0.5);
    const dk::Output b = shuffled.predict(0.5);
    CHECK(a.valid && b.valid);
    CHECK_NEAR(a.x, b.x, 0.5);
    CHECK_NEAR(a.y, b.y, 0.5);
    CHECK_NEAR(a.vx, b.vx, 5.0);
}

TEST(delay_kalman_resets_after_a_gap_without_detections) {
    dk::DelayKalman2D kf;
    for (int i = 0; i < 8; ++i) {
        kf.addMeasurement({i * 0.125, 500.0 + 400.0 * i * 0.125, 300.0, 60.0});
    }
    // 0.6 s later the target is somewhere else entirely: the filter must start
    // over at the new box instead of carrying the old speed across the gap.
    kf.addMeasurement({1.6, 900.0, 300.0, 60.0});
    const dk::Output o = kf.predict(1.6);
    CHECK(o.valid);
    CHECK_NEAR(o.x, 900.0, 5.0);
    CHECK(std::fabs(o.vx) < 50.0);
}

TEST(delay_kalman_ego_shift_moves_the_state_not_the_velocity) {
    dk::DelayKalman2D kf;
    for (int i = 0; i < 5; ++i) {
        kf.addMeasurement({i * 0.125, 500.0, 300.0, 60.0});
    }
    const dk::Output before = kf.predict(0.625);
    kf.applyEgoShift(10.0, -5.0);
    const dk::Output after = kf.predict(0.625);
    CHECK(before.valid && after.valid);
    CHECK_NEAR(after.x, before.x + 10.0, 0.5);
    CHECK_NEAR(after.y, before.y - 5.0, 0.5);
    CHECK_NEAR(after.vx, before.vx, 1.0);
    CHECK_NEAR(after.vy, before.vy, 1.0);
}

TEST(delay_kalman_shrinks_the_horizon_on_a_sharp_turn) {
    dk::Config cfg;
    cfg.framePeriod = 1.0 / 8.0;
    dk::DelayKalman2D kf(cfg);
    // Run right at 400 px/s, then reverse at once: the manoeuvre flag must
    // come on and the prediction horizon must shrink.
    for (int i = 0; i < 8; ++i) {
        kf.addMeasurement({i * 0.125, 500.0 + 400.0 * i * 0.125, 300.0, 60.0});
    }
    bool manoeuvreSeen = false;
    double horizonOnTurn = 0.0;
    for (int i = 0; i < 4; ++i) {
        const double t = 1.0 + i * 0.125;
        kf.addMeasurement({t, 900.0 - 400.0 * (t - 1.0), 300.0, 60.0});
        const dk::Output o = kf.predict(t);
        if (o.manoeuvre) {
            manoeuvreSeen = true;
            horizonOnTurn = o.horizon;
            break;
        }
    }
    CHECK(manoeuvreSeen);
    CHECK(horizonOnTurn > 0.0);
    CHECK(horizonOnTurn < 0.2);  // capped 0.2 s, shrunk x0.65 on a manoeuvre
}
