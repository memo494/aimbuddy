// delay_kalman.h — Delay-compensated constant-velocity Kalman tracker (2D).
//
// Written by Claude for delay-compensated visual tracking, based on the
// delay-compensated Kalman design (update at capture time, rollback/replay,
// horizon from measured latency). Verified in AimBuddy against its demo
// (demo.cpp): at 8 detections/s with 124 ms frame age, smooth motion RMS
// 96.6 px (last detection) -> 48.6 px (this filter); zigzag 400 px/s turning
// every 0.5 s: 75.0 -> 72.7 px. The turn case barely improves because at
// 8 detections/s only ~4 measurements arrive per direction: a measurement-rate
// limit, not a filter limit.
//
// AimBuddy keeps the filter as written (namespace dk) and wires it in as the
// aim-side predictor: one instance per track in the Tracker, fed with matched
// detections at their capture time, ego-motion applied through applyEgoShift.
// The tracker's own IMM (ManeuveringFilter) is untouched and still does
// association, gating and the velocity the feed-forward trusts.
//
// For camera-based tracking (e.g. keeping a dot on a person's head) where each
// detection arrives late: the frame was captured at t_capture, but the neural
// net only finishes ~100+ ms later. The filter is updated AT THE CAPTURE TIME,
// late / out-of-order detections are handled by rolling back and replaying,
// and the output is predicted forward to "now + display latency".
//
// Features:
//   1. Update at capture timestamp (retrodiction / rollback + replay).
//   2. Prediction horizon H = (now - last capture) + displayLatency + frame/2, capped.
//   3. Per-axis CV model, white-noise-acceleration Q, size-scaled R.
//   4. NIS-gated adaptive Q (inflate on manoeuvre, decay back) + robust R inflation
//      for outliers.
//   5. Manoeuvre handling: shrink horizon and damp velocity on turns/stops.
//   6. Optional ego-motion (camera shift) subtraction per measurement.
//
// Header-only, C++17, no dependencies.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>

namespace dk {

struct Config {
    double accelNoise      = 1000.0;  // px/s^2 — base process noise (sigma_a)
    double measNoiseBase   = 4.0;     // px — measurement sigma floor
    double measNoiseFrac   = 0.03;    // extra sigma as fraction of box size
    double displayLatency  = 0.030;   // s — measured capture-to-screen latency of YOUR output
    double framePeriod     = 1.0 / 30.0;
    double maxHorizon      = 0.200;   // s — cap on forward prediction
    double leadMax         = 0.8;     // fraction of full lead applied (0..1)
    double nisWindow       = 6;       // measurements averaged for adaptive Q
    double nisHigh         = 3.0;     // avg NIS per axis above this => manoeuvre
    double qBoostMax       = 25.0;    // max Q multiplier
    double qDecay          = 0.7;     // per-update decay of Q multiplier toward 1
    double outlierNis      = 9.0;     // single-shot NIS above this => inflate R
    double turnHorizonMul  = 0.65;    // horizon shrink during manoeuvre
    double turnVelDamp     = 0.85;    // velocity damping applied once on manoeuvre onset
    double replayWindow    = 0.400;   // s — how far back late detections are accepted
    double resetAfter      = 0.500;   // s without detections => reset on next one
};

// One axis: state [p, v], covariance P (2x2 symmetric).
struct Axis {
    double p = 0, v = 0;
    double P00 = 1e4, P01 = 0, P11 = 1e6;

    void predict(double dt, double q /* sigma_a^2 */) {
        if (dt <= 0) return;
        p += v * dt;
        const double dt2 = dt * dt, dt3 = dt2 * dt;
        // P = F P F^T + Q
        const double a00 = P00 + 2 * dt * P01 + dt2 * P11;
        const double a01 = P01 + dt * P11;
        const double a11 = P11;
        // Continuous white-noise acceleration: Q = q * [dt^3/3, dt^2/2; dt^2/2, dt]
        P00 = a00 + q * dt3 / 3.0;
        P01 = a01 + q * dt2 / 2.0;
        P11 = a11 + q * dt;
    }

    // Returns NIS (normalised innovation squared) for this axis.
    double update(double z, double r /* variance */) {
        const double y = z - p;
        const double S = P00 + r;
        const double K0 = P00 / S, K1 = P01 / S;
        p += K0 * y;
        v += K1 * y;
        // Joseph-free form is fine for this 2x2 with r > 0
        const double n00 = (1 - K0) * P00;
        const double n01 = (1 - K0) * P01;
        const double n11 = P11 - K1 * P01;
        P00 = n00; P01 = n01; P11 = n11;
        return y * y / S;
    }

    double nisOf(double z, double r) const {
        const double y = z - p;
        return y * y / (P00 + r);
    }
};

struct Measurement {
    double t;      // capture time, s
    double x, y;   // centre, px (already in the CURRENT camera frame if egoShift used)
    double size;   // box size, px (e.g. sqrt(w*h)) — scales measurement noise
};

struct Output {
    double x = 0, y = 0;     // predicted position at now + latency
    double vx = 0, vy = 0;   // velocity estimate, px/s
    double horizon = 0;      // s, horizon actually used
    double leadX = 0, leadY = 0;  // displacement the velocity lead adds to the filter's
                             // position (x - the filter's position). AimBuddy adds this lead
                             // to the tracker's own position instead of using x/y, so the
                             // centre stays anchored on the tracker's smoother position.
    bool manoeuvre = false;
    bool valid = false;
};

class DelayKalman2D {
public:
    explicit DelayKalman2D(Config c = {}) : cfg_(c) {}

    void reset() { initialised_ = false; hist_.clear(); }

    // Timing knobs the caller may update while the filter runs; they change
    // only the prediction horizon, never the filter state. The tracker sets
    // the frame period from the measured gap between results (it varies with
    // the phone: 60/s when cool, ~8/s at 124 ms frame age) and the display
    // latency from its tuning. The display latency is the time from the aim
    // being computed to the camera move being visible, beyond the learned
    // camera delay the aim already adds: it must be measured on the phone,
    // the 30 ms default is the value the demo was verified with, not a
    // measurement.
    void setFramePeriod(double framePeriod) { cfg_.framePeriod = framePeriod; }
    void setDisplayLatency(double displayLatency) { cfg_.displayLatency = displayLatency; }

    // Subtract camera motion: call when you know the whole image shifted by
    // (dx, dy) px at time t (e.g. phase correlation between frames). The shift
    // is applied to the filter state so it is not read as target velocity.
    void applyEgoShift(double dx, double dy) {
        if (!initialised_) return;
        base_.x.p += dx; base_.y.p += dy;
        cur_.x.p  += dx; cur_.y.p  += dy;
        for (auto& m : hist_) { m.x += dx; m.y += dy; }
    }

    // Feed a detection. It may arrive late and even out of order.
    void addMeasurement(const Measurement& m) {
        if (!initialised_ || m.t - curT_ > cfg_.resetAfter) {
            init(m);
            return;
        }
        if (m.t < curT_ - cfg_.replayWindow) return;  // too old, drop

        if (m.t >= curT_) {
            // In order: normal step.
            step(cur_, curT_, m, /*live=*/true);
            curT_ = m.t;
            hist_.push_back(m);
        } else {
            // Out of order: insert sorted and replay from base snapshot.
            auto it = std::upper_bound(hist_.begin(), hist_.end(), m.t,
                                       [](double t, const Measurement& a) { return t < a.t; });
            hist_.insert(it, m);
            cur_ = base_;
            double t = baseT_;
            for (const auto& h : hist_) { step(cur_, t, h, /*live=*/false); t = h.t; }
            curT_ = t;
        }
        trimHistory();
    }

    // Prediction for display at wall-clock time `now` (same clock as capture t).
    Output predict(double now) const {
        Output o;
        if (!initialised_) return o;
        double H = (now - curT_) + cfg_.displayLatency + 0.5 * cfg_.framePeriod;
        if (cur_.manoeuvre) H *= cfg_.turnHorizonMul;
        H = std::clamp(H, 0.0, cfg_.maxHorizon);

        // Lead fades in only when speed is clearly above its own uncertainty.
        const double fx = leadGain(cur_.x), fy = leadGain(cur_.y);
        o.leadX = fx * cur_.x.v * H;
        o.leadY = fy * cur_.y.v * H;
        o.x = cur_.x.p + o.leadX;
        o.y = cur_.y.p + o.leadY;
        o.vx = cur_.x.v; o.vy = cur_.y.v;
        o.horizon = H;
        o.manoeuvre = cur_.manoeuvre;
        o.valid = true;
        return o;
    }

    double lastCaptureTime() const { return curT_; }

private:
    struct State {
        Axis x, y;
        double qMul = 1.0;
        double nisAvg = 1.0;
        bool manoeuvre = false;
    };

    double leadGain(const Axis& a) const {
        const double sigV = std::sqrt(std::max(a.P11, 1e-9));
        const double snr = std::fabs(a.v) / sigV;           // speed / its own sigma
        // 0 below 0.2 sigma, ramps to leadMax by 0.8 sigma. A partial lead (<1)
        // overshoots less when the target turns or stops.
        return std::clamp((snr - 0.2) / 0.6, 0.0, cfg_.leadMax);
    }

    void init(const Measurement& m) {
        State s;
        const double r = measVar(m);
        s.x.p = m.x; s.y.p = m.y;
        s.x.P00 = s.y.P00 = r;
        s.x.P11 = s.y.P11 = 800.0 * 800.0;  // unknown velocity
        cur_ = base_ = s;
        curT_ = baseT_ = m.t;
        hist_.clear();
        initialised_ = true;
    }

    double measVar(const Measurement& m) const {
        const double sig = cfg_.measNoiseBase + cfg_.measNoiseFrac * std::max(0.0, m.size);
        return sig * sig;
    }

    void step(State& s, double tPrev, const Measurement& m, bool /*live*/) const {
        const double dt = m.t - tPrev;
        const double q = cfg_.accelNoise * cfg_.accelNoise * s.qMul;
        s.x.predict(dt, q);
        s.y.predict(dt, q);

        double r = measVar(m);
        // Robust: one wild box is trusted less, not thrown away.
        const double nis1 = 0.5 * (s.x.nisOf(m.x, r) + s.y.nisOf(m.y, r));
        if (nis1 > cfg_.outlierNis) r *= nis1 / cfg_.outlierNis;

        const double vxBefore = s.x.v, vyBefore = s.y.v;
        const double nis = 0.5 * (s.x.update(m.x, r) + s.y.update(m.y, r));

        // Adaptive Q from running NIS average.
        const double a = 1.0 / std::max(1.0, cfg_.nisWindow);
        s.nisAvg = (1 - a) * s.nisAvg + a * nis;
        const bool signFlip = (vxBefore * s.x.v < 0 && std::fabs(vxBefore) > 50) ||
                              (vyBefore * s.y.v < 0 && std::fabs(vyBefore) > 50);
        const bool man = s.nisAvg > cfg_.nisHigh || signFlip;
        if (man) {
            s.qMul = std::min(cfg_.qBoostMax, s.qMul * 2.0);
            if (!s.manoeuvre) { s.x.v *= cfg_.turnVelDamp; s.y.v *= cfg_.turnVelDamp; }
        } else {
            s.qMul = 1.0 + (s.qMul - 1.0) * cfg_.qDecay;
        }
        s.manoeuvre = man;
    }

    void trimHistory() {
        // Move base snapshot forward past measurements older than the replay window.
        while (!hist_.empty() && hist_.front().t < curT_ - cfg_.replayWindow) {
            step(base_, baseT_, hist_.front(), false);
            baseT_ = hist_.front().t;
            hist_.pop_front();
        }
    }

    Config cfg_;
    bool initialised_ = false;
    State base_, cur_;
    double baseT_ = 0, curT_ = 0;
    std::deque<Measurement> hist_;
};

}  // namespace dk
