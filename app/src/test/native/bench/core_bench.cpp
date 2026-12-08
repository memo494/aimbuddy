// Benchmarks of the pure C++ core on the development machine. Three kinds:
//  - what each step of a frame costs (colour finder, output decoding, camera look, tracker, aim step, touch merger,
//    overlay fingerprint);
//  - how the aim controller copes with a camera it was not told about, in the simulated game the tests use;
//  - how closely the aim follows targets that strafe, run and stop, on phones that detect 60, 30 and 15 times a second;
//  - how the aim copes with targets that go behind cover, show only in part, or are seen in some frames only.
//  - how quickly the trigger bot fires once the aim is on a target, and how cleanly it lets go when the target is lost.
//  - how the aim copes with a target glued to the player's own place (self-exclusion), while a second target crosses above it.
//  - how the aim copes when the GPU slows under the game and the backend gate has to be re-timed (gate).
// Build and run: sh app/src/test/native/bench/run.sh [runs], or with "camera", "follow", "cover", "trigger", "self", "scope" or "gate" for one simulation only.
// The timings are for this machine's processor, not a phone's, and the simulation is not a real game.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <string>
#include <vector>

#include "core/colour_blobs.h"
#include "core/detection_decoder.h"
#include "core/fingerprint.h"
#include "core/gate_policy.h"
#include "core/global_motion.h"
#include "core/self_zone.h"
#include "core/touch_mux.h"
#include "core/tracker.h"
#include "simulated_game.h"

using namespace aimbuddy;

namespace {

/// Calls done in one timed run of a step that takes about a microsecond, so that the clock's resolution does not show.
constexpr int kBatch = 1000;

/// Milliseconds on the steady clock.
double nowMs() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/// Prints the median and the 95th percentile of a step's time, in microseconds.
void report(const char* name, std::vector<double>& samplesUs) {
    std::sort(samplesUs.begin(), samplesUs.end());
    std::printf("| %-48s | %10.3f | %10.3f | %5zu |\n", name, samplesUs[samplesUs.size() / 2], samplesUs[samplesUs.size() * 95 / 100],
                samplesUs.size());
}

/// Times `body` for `runs` runs after ten that are thrown away. A run does `callsPerRun` calls of the step,
/// and the times printed are for one call.
void measure(const char* name, int runs, int callsPerRun, const std::function<void()>& body) {
    for (int i = 0; i < 10; ++i) {
        body();
    }
    std::vector<double> samplesUs;
    for (int i = 0; i < runs; ++i) {
        const double start = nowMs();
        body();
        samplesUs.push_back((nowMs() - start) * 1000.0 / callsPerRun);
    }
    report(name, samplesUs);
}

/// Dull scenery with noise, specks of the vivid colour, and three people outlined in it, side by side.
std::vector<uint8_t> makeColourScene(int side) {
    testing::Random random(7);
    std::vector<uint8_t> rgba(static_cast<size_t>(side) * side * 4);
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            uint8_t* pixel = &rgba[(static_cast<size_t>(y) * side + x) * 4];
            const int base = 60 + static_cast<int>(random.uniform() * 90.0);
            pixel[0] = static_cast<uint8_t>(base + static_cast<int>(random.uniform() * 30.0));
            pixel[1] = static_cast<uint8_t>(base + static_cast<int>(random.uniform() * 20.0));
            pixel[2] = static_cast<uint8_t>(base - static_cast<int>(random.uniform() * 25.0));
            pixel[3] = 255;
        }
    }
    for (int i = 0; i < side * side / 400; ++i) {
        const int x = static_cast<int>(random.uniform() * side);
        const int y = static_cast<int>(random.uniform() * side);
        uint8_t* pixel = &rgba[(static_cast<size_t>(y) * side + x) * 4];
        pixel[0] = 30;
        pixel[1] = 230;
        pixel[2] = 40;
    }
    const int width = side / 8;
    const int height = side / 3;
    const int top = side / 3;
    for (int person = 0; person < 3; ++person) {
        const int left = side / 10 + person * (side * 3 / 10);
        for (int y = top; y < top + height; ++y) {
            for (int x = left; x < left + width; ++x) {
                const bool onOutline = x < left + 2 || x >= left + width - 2 || y < top + 2 || y >= top + height - 2;
                if (!onOutline) {
                    continue;
                }
                uint8_t* pixel = &rgba[(static_cast<size_t>(y) * side + x) * 4];
                pixel[0] = 25;
                pixel[1] = 235;
                pixel[2] = 35;
            }
        }
    }
    return rgba;
}

/// A textured picture shifted by (dx, dy) pixels, for the camera look to compare.
std::vector<uint8_t> makeTexture(int side, int dx, int dy) {
    std::vector<uint8_t> rgba(static_cast<size_t>(side) * side * 4);
    for (int y = 0; y < side; ++y) {
        for (int x = 0; x < side; ++x) {
            const uint32_t hash = static_cast<uint32_t>((((x + dx) / 6) * 73856093) ^ (((y + dy) / 6) * 19349663));
            const uint8_t value = static_cast<uint8_t>(40 + (hash >> 7) % 180);
            uint8_t* pixel = &rgba[(static_cast<size_t>(y) * side + x) * 4];
            pixel[0] = value;
            pixel[1] = static_cast<uint8_t>(value / 2 + (hash >> 3) % 60);
            pixel[2] = static_cast<uint8_t>(255 - value);
            pixel[3] = 255;
        }
    }
    return rgba;
}

/// What a 256 px model with three classes (body, head, own character) hands the decoder: 1344 anchors, channels first,
/// background everywhere except a dozen strong anchors round each of six players and round the own character.
std::vector<float> makeDetectorOutput() {
    constexpr int kAnchors = 1344;
    constexpr int kClasses = 3;
    std::vector<float> tensor(static_cast<size_t>(4 + kClasses) * kAnchors);
    testing::Random random(11);
    auto at = [&](int row, int anchor) -> float& { return tensor[static_cast<size_t>(row) * kAnchors + anchor]; };
    for (int anchor = 0; anchor < kAnchors; ++anchor) {
        at(0, anchor) = static_cast<float>(random.uniform() * 256.0);
        at(1, anchor) = static_cast<float>(random.uniform() * 256.0);
        at(2, anchor) = static_cast<float>(8.0 + random.uniform() * 40.0);
        at(3, anchor) = static_cast<float>(16.0 + random.uniform() * 80.0);
        for (int cls = 0; cls < kClasses; ++cls) {
            at(4 + cls, anchor) = static_cast<float>(random.uniform() * 0.05);
        }
    }
    for (int person = 0; person < 7; ++person) {
        const bool own = person == 6;   // low in the middle, where a third-person game draws the player
        const float cx = own ? 128.0f : 24.0f + 34.0f * static_cast<float>(person);
        const float cy = own ? 210.0f : 110.0f;
        for (int k = 0; k < 12; ++k) {
            const int anchor = 100 + 150 * person + k;
            at(0, anchor) = cx + static_cast<float>(random.gaussian(0.5));
            at(1, anchor) = cy + static_cast<float>(random.gaussian(0.5));
            at(2, anchor) = (own ? 60.0f : 20.0f) + static_cast<float>(random.gaussian(0.5));
            at(3, anchor) = (own ? 90.0f : 50.0f) + static_cast<float>(random.gaussian(0.5));
            at(4 + (own ? 2 : 0), anchor) = 0.55f + 0.03f * static_cast<float>(k);
        }
    }
    return tensor;
}

/// Decoding a model's output into boxes, at the default confidence's lowest score, for a 256 px model with three classes.
void benchDecoder(int runs) {
    const std::vector<float> tensor = makeDetectorOutput();
    DecodeSpec spec;
    spec.layout = OutputLayout::kChannelsFirst;
    spec.classCount = 3;
    DecodeParams params;
    params.minScore = TrackerConfig::forConfidence(0.5f).lowScore;
    params.modelSize = 256;
    const ModelProfile profile = ModelProfile::parseRoles("body,head,ignore", 3);
    ModelBox boxes[kMaxDetections];
    int count = 0;
    measure("detector output decoding, 256 px, 3 classes", runs, 100, [&] {
        for (int i = 0; i < 100; ++i) {
            count = decodeDetections(tensor.data(), 7, 1344, spec, params, profile, boxes, kMaxDetections);
        }
    });
    if (count != 6) {
        std::printf("  (the decoder kept %d boxes, not the 6 players)\n", count);
    }
}

/// The colour finder on a square picture with three outlined people in it.
void benchColourFinder(int runs) {
    for (const int side : {256, 320, 448}) {
        const std::vector<uint8_t> scene = makeColourScene(side);
        ColourBlobFinder finder;
        ColourRange range;
        range.hueDegrees = 123.0f;
        range.minSaturation = 0.6f;
        range.minValue = 0.5f;
        BlobFilter filter;
        filter.minHeightPx = 30;
        ColourBlob blobs[ColourBlobFinder::kMaxBlobs];
        int found = 0;
        char name[96];
        std::snprintf(name, sizeof(name), "colour finder, %d px square (3 people)", side);
        measure(name, runs, 1, [&] { found = finder.find(scene.data(), side, side * 4, range, filter, blobs, ColourBlobFinder::kMaxBlobs); });
        if (found != 3) {
            std::printf("  (the finder found %d patches at %d px, not 3)\n", found, side);
        }
    }
}

/// One camera look: two pictures reduced, compared by phase correlation and polished.
void benchCameraLook(int runs) {
    for (const int side : {256, 448}) {
        GlobalMotionEstimator estimator;
        std::vector<std::vector<uint8_t>> frames;
        for (int i = 0; i < 8; ++i) {
            frames.push_back(makeTexture(side, i * 3, i * 2));
        }
        const MovingBox enemy{side * 0.4f, side * 0.3f, side * 0.6f, side * 0.7f};
        char name[96];
        std::snprintf(name, sizeof(name), "camera look, %d px square (1 enemy left out)", side);
        int next = 0;
        measure(name, runs, 1, [&] { estimator.push(frames[next++ % 8].data(), side, side * 4, &enemy, 1); });
    }
}

/// Six detections that drift a little from one batch to the next.
std::vector<std::vector<Detection>> makeDetectionBatches() {
    std::vector<std::vector<Detection>> batches;
    for (int batch = 0; batch < 16; ++batch) {
        std::vector<Detection> detections;
        for (int i = 0; i < 6; ++i) {
            Detection detection;
            detection.x = 200.0f + i * 90.0f + batch * 2.0f;
            detection.y = 300.0f + (i % 3) * 40.0f;
            detection.width = 60.0f;
            detection.height = 150.0f;
            detection.score = 0.8f;
            detections.push_back(detection);
        }
        batches.push_back(detections);
    }
    return batches;
}

/// The tracker taking a batch of six detections, and handing out a snapshot of its targets.
void benchTracker(int runs) {
    Tracker tracker;
    const std::vector<std::vector<Detection>> batches = makeDetectionBatches();
    const ScanRegion region{0.0f, 0.0f, 2400.0f, 1080.0f};
    int64_t captureNs = 1'000'000'000;
    int next = 0;
    measure("tracker update, 6 detections", runs, kBatch, [&] {
        for (int i = 0; i < kBatch; ++i) {
            captureNs += 16'000'000;
            const std::vector<Detection>& batch = batches[next++ % 16];
            tracker.update(batch.data(), static_cast<int>(batch.size()), captureNs, &region, captureNs + 10'000'000);
        }
    });
    TrackView views[kMaxTracks];
    measure("tracker snapshot, 6 targets", runs, kBatch, [&] {
        for (int i = 0; i < kBatch; ++i) {
            tracker.snapshot(captureNs, views, kMaxTracks);
        }
    });
}

/// One step of the aim controller, with three targets near the crosshair and the finger on its way to one of them.
void benchAimStep(int runs) {
    CameraMotion motion;
    motion.setPrior({1.5f, 1.5f, 0.05f, false}, true);
    // The targets are held for far longer than the run lasts, so that no tracker update is needed between steps.
    TrackerConfig holdLong;
    holdLong.holdNs = 1'000'000'000'000;
    holdLong.coastNs = 2'000'000'000'000;
    holdLong.maxExtrapolateNs = 1'000'000'000'000;
    Tracker tracker(holdLong);
    tracker.setEgoMotion(&motion);
    int64_t nowNs = 1'000'000'000;
    for (int update = 0; update < 6; ++update) {
        Detection detections[3];
        for (int i = 0; i < 3; ++i) {
            detections[i].x = 1100.0f + i * 160.0f;
            detections[i].y = 420.0f + i * 20.0f;
            detections[i].width = 60.0f;
            detections[i].height = 180.0f;
            detections[i].score = 0.8f;
        }
        nowNs += 33'000'000;
        tracker.update(detections, 3, nowNs, nullptr, nowNs);
    }
    AimController controller(simulation::baseSettings(), &motion);
    controller.setCrosshair(1200.0f, 540.0f);
    const ModelProfile profile = ModelProfile::defaultsFor(1);
    const PlayerInput player;
    measure("aim controller step, 3 targets", runs, kBatch, [&] {
        for (int i = 0; i < kBatch; ++i) {
            nowNs += 8'000'000;
            controller.step(nowNs, tracker, profile, player);
        }
    });
}

/// Records and counts what the touch merger writes, so the work cannot be left out.
class CountingSink : public touch::EventSink {
public:
    void emit(uint16_t type, uint16_t code, int32_t value) override { checksum_ += static_cast<int64_t>(type) + code + value; }

    int64_t checksum() const { return checksum_; }

private:
    int64_t checksum_ = 0;
};

/// The merger passing on one report of a real finger moving while the assist's finger is down too.
void benchTouchMerger(int runs) {
    using namespace touch::evdev;
    touch::TouchDeviceInfo info;
    info.slotCount = 10;
    info.axis(kAbsMtPositionX) = {true, 0, 8639};
    info.axis(kAbsMtPositionY) = {true, 0, 19199};
    info.axis(kAbsMtTrackingId) = {true, 0, 65535};
    CountingSink sink;
    touch::TouchMux mux(info, &sink);
    mux.onRealEvent(kEvAbs, kAbsMtTrackingId, 1);
    mux.onRealEvent(kEvAbs, kAbsMtPositionX, 4000);
    mux.onRealEvent(kEvAbs, kAbsMtPositionY, 9000);
    mux.onRealEvent(kEvSyn, kSynReport, 0);
    mux.aimDown(6000, 8000);
    measure("touch merger, one report (2 axes + SYN_REPORT)", runs, kBatch, [&] {
        for (int i = 0; i < kBatch; ++i) {
            mux.aimMove(6000 + i % 50, 8000 + i % 30);
            mux.onRealEvent(kEvAbs, kAbsMtPositionX, 4000 + i % 40);
            mux.onRealEvent(kEvAbs, kAbsMtPositionY, 9000 + i % 40);
            mux.onRealEvent(kEvSyn, kSynReport, 0);
        }
    });
    if (sink.checksum() == 0) {
        std::printf("  (the merger wrote nothing)\n");
    }
}

/// The overlay's check whether a frame looks like the last one drawn: the fingerprint of 60 kB of draw data.
void benchFingerprint(int runs) {
    std::vector<uint8_t> drawData(60 * 1024);
    for (size_t i = 0; i < drawData.size(); ++i) {
        drawData[i] = static_cast<uint8_t>(i * 31u);
    }
    uint64_t fingerprint = kFingerprintStart;
    measure("overlay fingerprint, 60 kB of draw data", runs, 1, [&] {
        fingerprint = mixIntoFingerprint(kFingerprintStart, drawData.data(), drawData.size());
    });
    if (fingerprint == 0) {
        std::printf("  (the fingerprint was zero)\n");
    }
}

/// Seeds each simulated case is run with. One seed's detector noise can make a run settle a tenth of a second early or
/// late, which is as large as most changes worth measuring, so the figures printed are over all of them.
constexpr uint32_t kSeeds[] = {1, 2, 3, 4, 5};

/// What the runs of one simulated camera ended with over all seeds: the average settling time of the runs that settled
/// and how many did, the largest overshoot, and the average of what the controller learned of the camera.
struct CameraRow {
    float settleSeconds = -1.0f;
    int settled = 0;
    float maxOvershoot = 0.0f;
    float learnedGain = 0.0f;
    float learnedDelayS = 0.0f;
};

/// Runs the simulated game for four seconds with a still target (startX, startY) pixels from the crosshair, once per
/// seed. The controller is told 1.5 px of slide per finger px and 50 ms of delay, and with `learn` it may measure better.
CameraRow runCameraRow(float trueGain, float trueDelayS, float startX, float startY, bool learn) {
    simulation::SimulatedGame::Belief belief;
    belief.learn = learn;
    CameraRow row;
    float settleTotal = 0.0f;
    for (const uint32_t seed : kSeeds) {
        simulation::SimulatedGame game({trueGain, trueDelayS}, simulation::baseSettings(), simulation::stationary(startX, startY), seed, belief);
        const simulation::Outcome outcome = simulation::measure(game, 4.0f, startX);
        if (outcome.settleSeconds >= 0.0f) {
            settleTotal += outcome.settleSeconds;
            ++row.settled;
        }
        row.maxOvershoot = std::max(row.maxOvershoot, outcome.maxOvershoot);
        row.learnedGain += game.camera().response().gainX;
        row.learnedDelayS += game.camera().response().delayS;
    }
    const float seeds = static_cast<float>(std::size(kSeeds));
    if (row.settled > 0) {
        row.settleSeconds = settleTotal / static_cast<float>(row.settled);
    }
    row.learnedGain /= seeds;
    row.learnedDelayS /= seeds;
    return row;
}

/// The average settling time as text, with how many runs settled when some never did, or "never" when none did.
void describeSettling(const CameraRow& row, char* text, size_t size) {
    const int seeds = static_cast<int>(std::size(kSeeds));
    if (row.settled == 0) {
        std::snprintf(text, size, "never");
    } else if (row.settled < seeds) {
        std::snprintf(text, size, "%.2f s, %d of %d", row.settleSeconds, row.settled, seeds);
    } else {
        std::snprintf(text, size, "%.2f s", row.settleSeconds);
    }
}

/// Prints one row of the table of simulated cameras.
void printCameraRow(float trueGain, float trueDelayS, float startX, float startY) {
    const CameraRow learning = runCameraRow(trueGain, trueDelayS, startX, startY, true);
    const CameraRow fixed = runCameraRow(trueGain, trueDelayS, startX, startY, false);
    char learningSettle[24];
    char fixedSettle[24];
    describeSettling(learning, learningSettle, sizeof(learningSettle));
    describeSettling(fixed, fixedSettle, sizeof(fixedSettle));
    std::printf("| %4.1f | %3.0f ms | %7s | %4.0f px | %5.2f | %4.0f ms | %7s | %4.0f px |\n", trueGain, trueDelayS * 1000.0f,
                learningSettle, learning.maxOvershoot, learning.learnedGain, learning.learnedDelayS * 1000.0f, fixedSettle,
                fixed.maxOvershoot);
}

/// The aim controller against simulated games whose camera differs from what it was told.
void benchUnknownCamera() {
    std::printf("\n| true gain | true delay | settles, learning | overshoot | learned gain | learned delay | settles, guess kept | overshoot |\n");
    std::printf("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    for (const float gain : {0.4f, 0.6f, 1.5f, 2.5f, 4.0f, 6.0f, 8.0f, 12.0f}) {
        printCameraRow(gain, 0.05f, 280.0f, 120.0f);
    }
    for (const float delayS : {0.015f, 0.03f, 0.08f, 0.11f, 0.15f}) {
        printCameraRow(4.0f, delayS, -260.0f, 90.0f);
    }
}

/// A head this far from the crosshair still counts as under it: about the radius of the head of the simulated 180 px figure.
constexpr float kHeadRadiusPx = 12.0f;

/// Moving targets are judged from this far into a run, once the aim has had time to reach them, to the end of the run.
constexpr float kFollowFromS = 1.5f;
constexpr float kFollowRunS = 8.0f;

/// A target that runs at `speedPxS` and turns back every `legSeconds`: a player strafing left and right.
simulation::SimulatedGame::Path strafingLegs(float speedPxS, float legSeconds) {
    return [=](float t, float* x, float* y) {
        const float period = 2.0f * legSeconds;
        const float phase = std::fmod(t, period);
        const float travelled = phase < legSeconds ? phase * speedPxS : (period - phase) * speedPxS;
        *x = 1200.0f - 0.5f * speedPxS * legSeconds + travelled;
        *y = 540.0f;
    };
}

/// A target that runs at `speedPxS` for `legSeconds`, stands for as long, and runs on.
simulation::SimulatedGame::Path stopAndGo(float speedPxS, float legSeconds) {
    return [=](float t, float* x, float* y) {
        const float period = 2.0f * legSeconds;
        const float laps = std::floor(t / period);
        const float phase = t - laps * period;
        *x = 1150.0f + speedPxS * (laps * legSeconds + std::min(phase, legSeconds));
        *y = 540.0f;
    };
}

/// A target running one way at `speedPxS`.
simulation::SimulatedGame::Path running(float speedPxS) {
    return [=](float t, float* x, float* y) {
        *x = 1150.0f + speedPxS * t;
        *y = 540.0f;
    };
}

/// How closely the aim stayed on a moving target: the RMS distance from the head to the crosshair, and the share of the time it was under it.
struct FollowScore {
    double rmsPx = 0.0;
    double onHeadShare = 0.0;
    double resets = 0.0;   ///< Gain-step resets declared in the run: with no gain step at all, any is a false positive.
};

/// Runs one moving-target case with each seed and averages what the aim did.
/// With `delayKalman` off, the tracker's delay filter is switched off, so the case runs with
/// the old linear projection: the before half of a before/after pair for the slow phone.
FollowScore runFollowCase(const simulation::SimulatedGame::Truth& truth, const simulation::SimulatedGame::Path& path,
                          bool delayKalman = true) {
    FollowScore total;
    for (const uint32_t seed : kSeeds) {
        simulation::SimulatedGame game(truth, simulation::baseSettings(), path, seed);
        if (!delayKalman) {
            TrackerConfig config;
            config.delayKalmanEnabled = false;
            game.setTrackerConfig(config);
        }
        double squares = 0.0;
        int samples = 0;
        int onHead = 0;
        game.run(kFollowRunS, [&](float t, float errorX, float errorY) {
            if (t < kFollowFromS) {
                return;
            }
            const double distanceSq = static_cast<double>(errorX) * errorX + static_cast<double>(errorY) * errorY;
            squares += distanceSq;
            ++samples;
            onHead += distanceSq <= kHeadRadiusPx * kHeadRadiusPx ? 1 : 0;
        });
        total.rmsPx += std::sqrt(squares / samples);
        total.onHeadShare += static_cast<double>(onHead) / samples;
        total.resets += static_cast<double>(game.camera().gainStepResets());
    }
    const double seeds = static_cast<double>(std::size(kSeeds));
    total.rmsPx /= seeds;
    total.onHeadShare /= seeds;
    total.resets /= seeds;
    return total;
}

/// A phone that detects `perSecond` times a second, each result ready `latencyMs` after its frame, with the camera looked at 30 times a second.
simulation::SimulatedGame::Truth phoneDetecting(int periodMs, int latencyMs, float noisePx) {
    simulation::SimulatedGame::Truth truth;
    truth.detectionPeriodMs = periodMs;
    truth.detectionLatencyMs = latencyMs;
    truth.noisePx = noisePx;
    truth.dropoutRate = 0.10f;
    truth.cameraPeriodMs = 33;
    return truth;
}

/// The aim controller following targets that move, on phones that detect at four rates.
/// The 8/s column is the phone in a real match when it is hot: the detector manages 8 results
/// a second, each 124 ms old. It is the regime the delay-compensated prediction is for — the
/// look ahead (age + camera delay) runs past the linear projection's 150 ms cap there.
void benchMovingTargets() {
    struct Phone {
        const char* name;
        simulation::SimulatedGame::Truth truth;
        bool delayKalman = true;   ///< False runs the same phone with the delay filter off: the before half.
    };
    const Phone phones[] = {
        {"60/s, 20 ms", phoneDetecting(16, 20, 2.0f)},
        {"30/s, 40 ms", phoneDetecting(33, 40, 2.5f)},
        {"15/s, 70 ms", phoneDetecting(66, 70, 3.0f)},
        {"8/s, 124 ms", phoneDetecting(124, 124, 3.0f)},
        {"8/s, 124 ms (linear)", phoneDetecting(124, 124, 3.0f), false},
    };
    struct Motion {
        const char* name;
        simulation::SimulatedGame::Path path;
    };
    const Motion motions[] = {
        {"still, 160 px off", simulation::stationary(150.0f, -50.0f)},
        {"strafe 0.5 Hz, 150 px", simulation::strafingPath(0.5f, 150.0f)},
        {"strafe 1 Hz, 100 px", simulation::strafingPath(1.0f, 100.0f)},
        {"strafe 400 px/s, turns every 0.5 s", strafingLegs(400.0f, 0.5f)},
        {"run 300 px/s", running(300.0f)},
        {"run 400 px/s, stop 0.6 s", stopAndGo(400.0f, 0.6f)},
    };
    std::printf("\n| target | detections | RMS error | head under the crosshair | step resets |\n");
    std::printf("| --- | --- | ---: | ---: | ---: |\n");
    for (const Motion& motion : motions) {
        for (const Phone& phone : phones) {
            const FollowScore score = runFollowCase(phone.truth, motion.path, phone.delayKalman);
            std::printf("| %-36s | %-20s | %6.1f px | %5.1f%% | %5.1f |\n", motion.name, phone.name, score.rmsPx,
                        100.0 * score.onHeadShare, score.resets);
        }
    }
}

/// A target strafing left and right above the self zone, so it is never in it: its head is at
/// y 400, its body centre at y 472 — 0.44 of the 1080 px screen, above the zone's top of 0.52.
simulation::SimulatedGame::Path crossingAboveZone() {
    return [](float t, float* x, float* y) {
        *x = 1200.0f + 350.0f * std::sin(6.283185f * 0.25f * t);
        *y = 400.0f;
    };
}

/// How the aim did with the player's own character on screen: the share of the time the lock
/// was on the player, and the share it was on the real target crossing above the zone.
struct SelfScore {
    double selfLockShare = 0.0;
    double targetLockShare = 0.0;
};

/// Runs one case of a target crossing above the zone while the player's own character stands
/// glued to the low centre of the screen, with the zone filter off (before) or on (after).
SelfScore runSelfCase(bool filterOn, const simulation::SimulatedGame::Truth& phoneTruth) {
    SelfScore total;
    for (const uint32_t seed : kSeeds) {
        simulation::SimulatedGame::Truth truth = phoneTruth;
        simulation::FalseBox self;
        self.fixedToScreen = true;
        self.x = 1200.0f;   // the player's own character, low centre of the screen
        self.y = 648.0f;
        self.width = 120.0f;
        self.height = 260.0f;
        self.clipBottom = true;   // its body runs off the bottom of the scanned region
        self.presence = 1.0f;
        truth.falseBoxes = {self};
        if (filterOn) {
            // The pipeline's own-character filter, as run() applies it, for a model with no
            // ignore class (the simulated game's one-body profile) on its 2400x1080 screen.
            truth.filterDetections = [](std::vector<Detection>* detections) {
                const ModelProfile profile = ModelProfile::defaultsFor(1);
                int kept = 0;
                for (size_t i = 0; i < detections->size(); ++i) {
                    const Detection& d = (*detections)[i];
                    if (!isOwnCharacter(d, profile.roleOf(d.classId), 2400.0f, 1080.0f)) {
                        (*detections)[kept++] = d;
                    }
                }
                detections->resize(kept);
            };
        }
        simulation::SimulatedGame game(truth, simulation::baseSettings(), crossingAboveZone(), seed);
        int samples = 0;
        int selfLocked = 0;
        int targetLocked = 0;
        game.run(kFollowRunS, [&](float t, float, float) {
            if (t < kFollowFromS) {
                return;
            }
            ++samples;
            const int64_t nowNs = simulation::SimulatedGame::clockAt(t);
            TrackView views[kMaxTracks];
            const int count = game.tracker().snapshot(nowNs, views, kMaxTracks);
            const int locked = game.controller().lockedTrackId();
            for (int i = 0; i < count; ++i) {
                if (views[i].id != locked) {
                    continue;
                }
                // Near the self place and the self's size (120x260): the crossing target's box
                // is 60x180, and once the aim has centred on it its centre sits 36 px from the
                // self place — near in position, but not in size.
                if (std::hypot(views[i].centerX - 1200.0f, views[i].centerY - 648.0f) <= 100.0f &&
                    views[i].height >= 220.0f) {
                    ++selfLocked;
                } else {
                    ++targetLocked;
                }
            }
        });
        total.selfLockShare += static_cast<double>(selfLocked) / samples;
        total.targetLockShare += static_cast<double>(targetLocked) / samples;
    }
    const double seeds = static_cast<double>(std::size(kSeeds));
    total.selfLockShare /= seeds;
    total.targetLockShare /= seeds;
    return total;
}

/// The aim with the player's own character on screen, on phones that detect at three rates:
/// without the zone filter the lock sits on the player, with it the player is never locked
/// and the crossing target is.
void benchSelf() {
    struct Phone {
        const char* name;
        simulation::SimulatedGame::Truth truth;
    };
    const Phone phones[] = {
        {"60/s, 20 ms", phoneDetecting(16, 20, 2.0f)},
        {"30/s, 40 ms", phoneDetecting(33, 40, 2.5f)},
        {"15/s, 70 ms", phoneDetecting(66, 70, 3.0f)},
    };
    std::printf("\n| filter | detections | lock on the player | lock on the target |\\n");
    std::printf("| --- | --- | ---: | ---: |\\n");
    for (const bool filterOn : {false, true}) {
        for (const Phone& phone : phones) {
            const SelfScore score = runSelfCase(filterOn, phone.truth);
            std::printf("| %-6s | %-11s | %5.1f%% | %5.1f%% |\\n", filterOn ? "on" : "off", phone.name,
                        100.0 * score.selfLockShare, 100.0 * score.targetLockShare);
        }
    }
}

/// Hidden for `hiddenS` out of every `periodS` from `firstS` on: a target running past pillars, or ducking behind a wall.
std::function<bool(float)> hiddenEvery(float periodS, float hiddenS, float firstS) {
    return [=](float t) { return t < firstS || std::fmod(t - firstS, periodS) >= hiddenS; };
}

/// How the aim did on a target that goes out of sight now and then: the RMS distance and the share of the time under the
/// crosshair while it is in view, how long after each return the head was under the crosshair again, and the share of
/// returns after which it never was before the target went out of sight again.
struct CoverScore {
    double rmsPx = 0.0;
    double onHeadShare = 0.0;
    double backOnHeadS = 0.0;
    double neverBackShare = 0.0;
};

/// Runs one case of a target that goes out of sight, with each seed, and averages what the aim did.
CoverScore runCoverCase(simulation::SimulatedGame::Truth truth, const simulation::SimulatedGame::Path& path,
                        const std::function<bool(float)>& visible) {
    truth.visibleAt = visible;
    CoverScore total;
    double backSum = 0.0;
    int returns = 0;
    int neverBack = 0;
    for (const uint32_t seed : kSeeds) {
        simulation::SimulatedGame game(truth, simulation::baseSettings(), path, seed);
        double squares = 0.0;
        int samples = 0;
        int onHead = 0;
        bool wasVisible = true;
        float returnedAt = -1.0f;   // when the target last came back into view, while the head has not been reached since
        game.run(kFollowRunS, [&](float t, float errorX, float errorY) {
            const bool inView = visible(t);
            if (inView && !wasVisible && t >= kFollowFromS) {
                returnedAt = t;
                ++returns;
            }
            if (!inView && wasVisible && returnedAt >= 0.0f) {
                ++neverBack;   // out of sight again before the aim got back to it
                returnedAt = -1.0f;
            }
            wasVisible = inView;
            if (!inView || t < kFollowFromS) {
                return;
            }
            const double distanceSq = static_cast<double>(errorX) * errorX + static_cast<double>(errorY) * errorY;
            const bool head = distanceSq <= kHeadRadiusPx * kHeadRadiusPx;
            squares += distanceSq;
            ++samples;
            onHead += head ? 1 : 0;
            if (head && returnedAt >= 0.0f) {
                backSum += t - returnedAt;
                returnedAt = -1.0f;
            }
        });
        total.rmsPx += std::sqrt(squares / std::max(samples, 1));
        total.onHeadShare += static_cast<double>(onHead) / std::max(samples, 1);
    }
    const double seeds = static_cast<double>(std::size(kSeeds));
    total.rmsPx /= seeds;
    total.onHeadShare /= seeds;
    const int reached = returns - neverBack;
    total.backOnHeadS = reached > 0 ? backSum / reached : -1.0;
    total.neverBackShare = returns > 0 ? static_cast<double>(neverBack) / returns : 0.0;
    return total;
}

/// The aim controller on targets that go behind cover, show only in part, or are seen in some frames only.
void benchCover() {
    struct Phone {
        const char* name;
        simulation::SimulatedGame::Truth truth;
    };
    const Phone phones[] = {
        {"60/s, 20 ms", phoneDetecting(16, 20, 2.0f)},
        {"30/s, 40 ms", phoneDetecting(33, 40, 2.5f)},
        {"15/s, 70 ms", phoneDetecting(66, 70, 3.0f)},
    };
    struct Case {
        const char* name;
        simulation::SimulatedGame::Path path;
        std::function<bool(float)> visible;
        std::function<float(float)> shownShare;   // empty: the whole body shows while in view
        float dropoutRate;
    };
    const auto always = [](float) { return true; };
    const Case cases[] = {
        {"run 300 px/s, hidden 0.3 s every 1.2 s", running(300.0f), hiddenEvery(1.2f, 0.3f, 1.0f), {}, 0.10f},
        {"run 300 px/s, hidden 0.6 s every 1.6 s", running(300.0f), hiddenEvery(1.6f, 0.6f, 1.0f), {}, 0.10f},
        {"strafe 400 px/s, hidden 0.25 s every 1 s", strafingLegs(400.0f, 0.5f), hiddenEvery(1.0f, 0.25f, 1.0f), {}, 0.10f},
        {"still, peeks 0.4 s out of every 1 s", simulation::stationary(150.0f, -50.0f), hiddenEvery(1.0f, 0.6f, 1.0f), {}, 0.10f},
        {"run 300 px/s, stops behind cover", stopAndGo(300.0f, 0.8f), hiddenEvery(1.6f, 0.5f, 0.7f), {}, 0.10f},
        {"stands, starts running behind cover", stopAndGo(300.0f, 0.8f), hiddenEvery(1.6f, 0.5f, 1.5f), {}, 0.10f},
        {"run 300 px/s, legs hidden half the time", running(300.0f), always,
         [](float t) { return std::fmod(t, 1.6f) < 0.8f ? 0.5f : 1.0f; }, 0.10f},
        {"run 300 px/s, seen in 60% of frames", running(300.0f), always, {}, 0.40f},
    };
    std::printf("\n| target | detections | RMS error in view | head under the crosshair | back on the head after a return | returns never caught |\n");
    std::printf("| --- | --- | ---: | ---: | ---: | ---: |\n");
    for (const Case& c : cases) {
        for (const Phone& phone : phones) {
            simulation::SimulatedGame::Truth truth = phone.truth;
            truth.shownShareAt = c.shownShare;
            truth.dropoutRate = c.dropoutRate;
            const CoverScore score = runCoverCase(truth, c.path, c.visible);
            char back[24];
            if (score.backOnHeadS < 0.0) {
                std::snprintf(back, sizeof(back), "-");
            } else {
                std::snprintf(back, sizeof(back), "%.2f s", score.backOnHeadS);
            }
            std::printf("| %-42s | %-11s | %6.1f px | %5.1f%% | %8s | %5.1f%% |\n", c.name, phone.name, score.rmsPx,
                        100.0 * score.onHeadShare, back, 100.0 * score.neverBackShare);
        }
    }
}

/// How the trigger bot did on a target: how long after the aim first stayed on it the fire finger
/// went down, how many of the stays in the fire zone actually fired, how much of the firing
/// happened while the aim was not on any target, and how long after the aim last left a target
/// the fire finger lifted.
struct TriggerScore {
    double timeToFireMs = -1.0;
    double fireRate = 0.0;   ///< Share of stays in the fire zone lasting the hold time that fired.
    double falseFireShare = 0.0;
    double releaseMs = -1.0;
};

/// Runs one trigger case with each seed and averages what the fire finger did. An episode is a
/// stay in the fire zone (the crosshair inside the locked target's upper half): the fire rate
/// says how many of the stays that lasted the hold time actually fired, which is the number the
/// old point test could not see — a strafe the aim never holds within a couple of pixels of the
/// head centre still spends whole stays on the chest.
TriggerScore runTriggerCase(const simulation::SimulatedGame::Truth& truth, const simulation::SimulatedGame::Path& path) {
    TriggerScore total;
    double fireDelaySum = 0.0;
    int fireDelays = 0;
    double falseFire = 0.0;
    double releaseSum = 0.0;
    int releases = 0;
    double episodes = 0.0;
    double firedEpisodes = 0.0;
    constexpr float kFireZoneHoldS = 0.05f;   // the trigger's hold time: a stay this long is due a fire
    for (const uint32_t seed : kSeeds) {
        simulation::AimSettings settings = simulation::baseSettings();
        settings.triggerEnabled = true;
        settings.triggerMode = 0;   // hold: the decision to fire is the same in every mode
        settings.triggerHoldMs = 50.0f;
        settings.triggerReleaseMs = 100.0f;
        settings.triggerMaxHoldMs = 2000.0f;
        settings.triggerCooldownMs = 500.0f;
        simulation::SimulatedGame game(truth, settings, path, seed);
        bool wasInZone = false;
        bool wasFiring = false;
        float zoneStartS = -1.0f;   // when the crosshair last came into the fire zone from outside it
        bool zoneFired = false;     // whether the fire finger went down during this stay in the zone
        float lastInZoneS = -1.0f;
        double caseFalseFire = 0.0;
        int caseFiring = 0;
        game.run(kFollowRunS, [&](float t, float errorX, float errorY) {
            const AimTelemetry& telemetry = game.controller().telemetry();
            const bool inZone = telemetry.inFireZone;
            const bool firing = telemetry.firing;
            if (inZone) {
                lastInZoneS = t;
                if (!wasInZone) {
                    zoneStartS = t;   // the crosshair came into the fire zone from outside it
                    // The finger may already be down from the previous stay (release grace):
                    // this stay is being fired at from the start.
                    zoneFired = firing;
                }
            } else if (zoneStartS >= 0.0f) {
                // The stay ended: it counts when it lasted the hold time, and as fired when the
                // fire finger went down during it.
                if (t - zoneStartS >= kFireZoneHoldS) {
                    ++episodes;
                    firedEpisodes += zoneFired ? 1.0 : 0.0;
                }
                zoneStartS = -1.0f;
            }
            if (firing) {
                ++caseFiring;
                // Firing while the crosshair is not in the fire zone, past the release grace:
                // firing at nothing.
                if (!inZone && lastInZoneS >= 0.0f && t - lastInZoneS > 0.15f) {
                    ++caseFalseFire;
                }
            }
            if (firing && !wasFiring && zoneStartS >= 0.0f) {
                zoneFired = true;   // the fire finger went down during this stay in the zone
                if (t - zoneStartS <= 0.15f) {
                    // Only a fire the hold itself let through counts for the delay: a fire
                    // long after the stay began is the aim settling, not the hold being measured.
                    fireDelaySum += (t - zoneStartS) * 1000.0;
                    ++fireDelays;
                }
            }
            // The fire lifted after the crosshair left the fire zone: how long after it was last in it.
            // A lift while the crosshair only just left it is the hold running its course, not the target
            // being lost, so only lifts after a real gap count.
            if (!firing && wasFiring && !inZone && lastInZoneS >= 0.0f && t - lastInZoneS >= 0.05f) {
                releaseSum += (t - lastInZoneS) * 1000.0;
                ++releases;
            }
            wasInZone = inZone;
            wasFiring = firing;
            (void)errorX;
            (void)errorY;
        });
        // A stay still open at the end of the run counts the same way.
        if (zoneStartS >= 0.0f && kFollowRunS - zoneStartS >= kFireZoneHoldS) {
            ++episodes;
            firedEpisodes += zoneFired ? 1.0 : 0.0;
        }
        falseFire += caseFiring > 0 ? caseFalseFire / caseFiring : 0.0;
    }
    const double seeds = static_cast<double>(std::size(kSeeds));
    total.timeToFireMs = fireDelays > 0 ? fireDelaySum / fireDelays : -1.0;
    total.fireRate = episodes > 0 ? firedEpisodes / episodes : 0.0;
    total.falseFireShare = seeds > 0 ? falseFire / seeds : 0.0;
    total.releaseMs = releases > 0 ? releaseSum / releases : -1.0;
    return total;
}

/// The trigger bot on targets it must fire at, and on one that goes out of sight.
void benchTrigger() {
    struct Phone {
        const char* name;
        simulation::SimulatedGame::Truth truth;
    };
    const Phone phones[] = {
        {"60/s, 20 ms", phoneDetecting(16, 20, 2.0f)},
        {"30/s, 40 ms", phoneDetecting(33, 40, 2.5f)},
        {"15/s, 70 ms", phoneDetecting(66, 70, 3.0f)},
    };
    struct Case {
        const char* name;
        simulation::SimulatedGame::Path path;
        std::function<bool(float)> visible;
    };
    const auto always = [](float) { return true; };
    const Case cases[] = {
        {"still, 160 px off", simulation::stationary(150.0f, -50.0f), always},
        {"strafe 400 px/s, turns every 0.5 s", strafingLegs(400.0f, 0.5f), always},
        {"run 300 px/s, hidden 0.6 s every 1.6 s", running(300.0f), hiddenEvery(1.6f, 0.6f, 1.0f)},
    };
    std::printf("\n| target | detections | time to fire | fire rate | firing at nothing | fire lifts after losing the target |\n");
    std::printf("| --- | --- | ---: | ---: | ---: | ---: |\n");
    for (const Case& c : cases) {
        for (const Phone& phone : phones) {
            simulation::SimulatedGame::Truth truth = phone.truth;
            truth.visibleAt = c.visible;
            const TriggerScore score = runTriggerCase(truth, c.path);
            char fire[24];
            char release[24];
            std::snprintf(fire, sizeof(fire), score.timeToFireMs >= 0.0 ? "%.0f ms" : "-", score.timeToFireMs);
            std::snprintf(release, sizeof(release), score.releaseMs >= 0.0 ? "%.0f ms" : "-", score.releaseMs);
            std::printf("| %-42s | %-11s | %10s | %8.0f%% | %10.1f%% | %13s |\n", c.name, phone.name, fire,
                        100.0 * score.fireRate, 100.0 * score.falseFireShare, release);
        }
    }
}

/// A target strafing left and right, turning every 0.5 s, at 400 px/s hipfire and 1600 px/s
/// while scoped (the 4x zoom): the speed steps when the player scopes in at 2 s and again at
/// 7 s, and back when scoping out at 5 s. Position is the integral of that speed, so it stays
/// continuous across the steps — and unlike a runner the target keeps coming back past the
/// crosshair, so a wrong gain costs aim error and lock losses instead of losing the target for
/// good once it drifts past the field of view.
simulation::SimulatedGame::Path scopedStrafe() {
    return [](float t, float* x, float* y) {
        float pos = 0.0f;
        float legStart = 0.0f;
        int leg = 0;
        while (legStart < t) {
            const float legEnd = std::min(legStart + 0.5f, t);
            const float mid = legStart + (legEnd - legStart) * 0.5f;
            const bool scoped = (mid >= 2.0f && mid < 5.0f) || mid >= 7.0f;
            const float speed = (scoped ? 1600.0f : 400.0f) * (leg % 2 == 0 ? 1.0f : -1.0f);
            pos += speed * (legEnd - legStart);
            legStart = legEnd;
            ++leg;
        }
        *x = 1200.0f + pos;
        *y = 540.0f;
    };
}

/// A target strafing up and down, turning every 0.5 s, at 200 px/s hipfire and 800 px/s while
/// scoped: the vertical twin of scopedStrafe, for the per-step Y cap, which is the tight one
/// (6 px a step hipfire). Scoped, the finger must move 800 / 0.75 = 1067 px/s to keep up —
/// 8.5 px a step, past the hipfire cap and inside the doubled scoped one.
simulation::SimulatedGame::Path scopedVerticalStrafe() {
    return [](float t, float* x, float* y) {
        float pos = 0.0f;
        float legStart = 0.0f;
        int leg = 0;
        while (legStart < t) {
            const float legEnd = std::min(legStart + 0.5f, t);
            const float mid = legStart + (legEnd - legStart) * 0.5f;
            const bool scoped = (mid >= 2.0f && mid < 5.0f) || mid >= 7.0f;
            const float speed = (scoped ? 800.0f : 200.0f) * (leg % 2 == 0 ? 1.0f : -1.0f);
            pos += speed * (legEnd - legStart);
            legStart = legEnd;
            ++leg;
        }
        *x = 1200.0f;
        *y = 540.0f + pos;
    };
}

/// One variant of the scoped scenario: which way the target moves, and whether the view climbs
/// (recoil) while scoped.
struct ScopedVariant {
    const char* name;
    simulation::SimulatedGame::Path path;
    float recoilPxS = 0.0f;   ///< Recoil control set on the assist (0 = off).
    float climbPxS = 0.0f;    ///< How fast the view climbs while scoped (0 = still).
};

/// Whether the player is scoped at a time in seconds, in the scoped scenario: in at 2 s and
/// again at 7 s, out at 5 s.
bool scopedAt(float t) {
    return (t >= 2.0f && t < 5.0f) || t >= 7.0f;
}

/// How the aim did in the scoped scenario: the RMS error in the 2 s after each scope-in, how
/// long after each scope-in the gain in use settled on the scoped value (0.75), how many locks
/// were lost in the 2 s after the second scope-in, how far the finger travelled in them, and the
/// lowest camera confidence there (the travel-cap floor's job is to keep the finger moving when
/// the confidence dips after the step). The RMS in the first half-second after each scope-in is
/// reported on its own: most of the error is there, and the 2 s windows dilute it. The step
/// resets are reported too, so a gain-step declaration during a scope-in is visible.
struct ScopedScore {
    double rmsFirstS = 0.0;
    double rmsSecondS = 0.0;
    double settleS = -1.0;
    double lockLosses = 0.0;
    double travelSecondS = 0.0;
    double minConfidenceSecondS = 0.0;
    double settleFirstS = -1.0;
    double rmsFirstHalfS = 0.0;
    double rmsSecondHalfS = 0.0;
    double resets = 0.0;
};

/// Runs one scoped case with each seed and averages what the aim did. With `told` the assist is
/// told when the player scopes in and out, so it can switch to the gain it learned while scoped;
/// without it the assist never hears about the scope and re-learns the gain blind, as before.
/// `variant` picks the target's motion and the recoil climb (both 0 for the plain horizontal case).
ScopedScore runScopedCase(const simulation::SimulatedGame::Truth& phoneTruth, bool told, const ScopedVariant& variant) {
    ScopedScore total;
    double settleSum = 0.0;
    int settled = 0;
    double settleFirstSum = 0.0;
    int settledFirst = 0;
    for (const uint32_t seed : kSeeds) {
        simulation::SimulatedGame::Truth truth = phoneTruth;
        truth.gainAt = [](float t) { return scopedAt(t) ? 0.75f : 1.5f; };
        truth.zoomAt = [](float t) { return scopedAt(t) ? 4.0f : 1.0f; };
        if (told) {
            truth.scopedAt = scopedAt;
        }
        if (variant.climbPxS > 0.0f) {
            // Sustained fire while scoped: the view climbs steadily, so the target slides down
            // the screen and only a downward drag on the finger (the recoil control) holds it.
            const float climb = variant.climbPxS;
            truth.playerTurn = [climb](float t, float* speedX, float* speedY) {
                *speedX = 0.0f;
                *speedY = scopedAt(t) ? climb : 0.0f;
            };
        }
        simulation::AimSettings settings = simulation::baseSettings();
        settings.recoilControlPxS = variant.recoilPxS;
        simulation::SimulatedGame game(truth, settings, variant.path, seed);
        double firstSquares = 0.0;
        double secondSquares = 0.0;
        int firstSamples = 0;
        int secondSamples = 0;
        double firstHalfSquares = 0.0;
        double secondHalfSquares = 0.0;
        int firstHalfSamples = 0;
        int secondHalfSamples = 0;
        std::vector<float> firstGains;   // the gain in use each millisecond of the 2 s after the first scope-in
        firstGains.reserve(2000);
        std::vector<float> secondGains;   // the gain in use each millisecond of the 2 s after the second scope-in
        secondGains.reserve(2000);
        uint64_t lostAt7 = 0;
        uint64_t lostAt9 = 0;
        bool readAt7 = false;
        bool readAt9 = false;
        double travelAt7 = -1.0;          // finger travel (camera px) at the window's edges
        double travelAt9 = -1.0;
        float minConfidence = 1.0f;       // lowest camera confidence inside the window
        game.run(10.0f, [&](float t, float errorX, float errorY) {
            const double distanceSq = static_cast<double>(errorX) * errorX + static_cast<double>(errorY) * errorY;
            if (t >= 2.0f && t < 4.0f) {
                firstSquares += distanceSq;
                ++firstSamples;
                firstGains.push_back(game.camera().response().gainX);
                if (t < 2.5f) {
                    firstHalfSquares += distanceSq;
                    ++firstHalfSamples;
                }
            }
            if (t >= 7.0f && t < 9.0f) {
                secondSquares += distanceSq;
                ++secondSamples;
                secondGains.push_back(game.camera().response().gainX);
                minConfidence = std::min(minConfidence, game.camera().confidence());
                if (travelAt7 < 0.0) {
                    travelAt7 = game.cameraTravelByAssistPx();
                }
                if (t < 7.5f) {
                    secondHalfSquares += distanceSq;
                    ++secondHalfSamples;
                }
                if (!readAt7) {
                    lostAt7 = game.tracker().lockLost();
                    readAt7 = true;
                }
            }
            if (t >= 9.0f && !readAt9) {
                lostAt9 = game.tracker().lockLost();
                readAt9 = true;
            }
            if (t >= 9.0f && travelAt9 < 0.0) {
                travelAt9 = game.cameraTravelByAssistPx();
            }
        });
        total.rmsFirstS += std::sqrt(firstSquares / std::max(firstSamples, 1));
        total.rmsSecondS += std::sqrt(secondSquares / std::max(secondSamples, 1));
        total.rmsFirstHalfS += std::sqrt(firstHalfSquares / std::max(firstHalfSamples, 1));
        total.rmsSecondHalfS += std::sqrt(secondHalfSquares / std::max(secondHalfSamples, 1));
        total.lockLosses += static_cast<double>(lostAt9 - lostAt7);
        total.travelSecondS += travelAt9 - travelAt7;
        total.minConfidenceSecondS += minConfidence;
        total.resets += static_cast<double>(game.camera().gainStepResets());
        // The first instant after a scope-in from which the gain in use stays within 10% of the
        // true scoped gain (0.75) to the end of the window.
        const auto settleFrom = [](const std::vector<float>& gains, float fromS) {
            float settle = -1.0f;
            float lastBad = -1.0f;
            for (size_t i = 0; i < gains.size(); ++i) {
                if (std::fabs(gains[i] - 0.75f) >= 0.075f) {
                    lastBad = fromS + static_cast<float>(i) * 0.001f;
                }
            }
            if (lastBad < 0.0f) {
                settle = 0.0f;   // on the scoped gain before the window even started
            } else if (lastBad < fromS + 2.0f) {
                settle = lastBad + 0.001f - fromS;
            }
            return settle;
        };
        const float settleFirst = settleFrom(firstGains, 2.0f);
        if (settleFirst >= 0.0f) {
            settleFirstSum += settleFirst;
            ++settledFirst;
        }
        const float settle = settleFrom(secondGains, 7.0f);
        if (settle >= 0.0f) {
            settleSum += settle;
            ++settled;
        }
    }
    const double seeds = static_cast<double>(std::size(kSeeds));
    total.rmsFirstS /= seeds;
    total.rmsSecondS /= seeds;
    total.rmsFirstHalfS /= seeds;
    total.rmsSecondHalfS /= seeds;
    total.lockLosses /= seeds;
    total.travelSecondS /= seeds;
    total.minConfidenceSecondS /= seeds;
    total.resets /= seeds;
    total.settleFirstS = settledFirst > 0 ? settleFirstSum / settledFirst : -1.0;
    total.settleS = settled > 0 ? settleSum / settled : -1.0;
    return total;
}

/// The aim on a target the player scopes in on twice: the first scope-in is learned from scratch
/// either way, so the two rows should match there; the second is where the per-state gain shows —
/// told, the aim switches to the scoped gain it learned the first time, and untold it re-learns
/// blind all over again.
void benchScoped() {
    struct Phone {
        const char* name;
        simulation::SimulatedGame::Truth truth;
    };
    const Phone phones[] = {
        {"60/s, 20 ms", phoneDetecting(16, 20, 2.0f)},
        {"30/s, 40 ms", phoneDetecting(33, 40, 2.5f)},
        {"15/s, 70 ms", phoneDetecting(66, 70, 3.0f)},
        {"8/s, 124 ms", phoneDetecting(125, 124, 3.5f)},
    };
    std::printf("\n| told about the scope | detections | RMS after 1st scope-in | RMS 0.5 s after 1st | gain settles after 1st | RMS after 2nd scope-in | RMS 0.5 s after 2nd | gain settles after 2nd | locks lost after 2nd | travel after 2nd | min confidence after 2nd | step resets |\n");
    std::printf("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    const ScopedVariant horizontal{"strafe, horizontal", scopedStrafe()};
    for (const bool told : {false, true}) {
        for (const Phone& phone : phones) {
            const ScopedScore score = runScopedCase(phone.truth, told, horizontal);
            char settle[24];
            char settleFirst[24];
            if (score.settleS < 0.0) {
                std::snprintf(settle, sizeof(settle), "never");
            } else {
                std::snprintf(settle, sizeof(settle), "%.2f s", score.settleS);
            }
            if (score.settleFirstS < 0.0) {
                std::snprintf(settleFirst, sizeof(settleFirst), "never");
            } else {
                std::snprintf(settleFirst, sizeof(settleFirst), "%.2f s", score.settleFirstS);
            }
            std::printf("| %-20s | %-11s | %6.1f px | %6.1f px | %11s | %6.1f px | %6.1f px | %11s | %5.1f | %8.0f px | %5.2f | %5.1f |\n",
                        told ? "yes (per-state gain)" : "no (as before)", phone.name, score.rmsFirstS, score.rmsFirstHalfS,
                        settleFirst, score.rmsSecondS, score.rmsSecondHalfS, settle, score.lockLosses, score.travelSecondS,
                        score.minConfidenceSecondS, score.resets);
        }
    }

    // The same scope-ins, told, for the two cases the per-step Y cap and the recoil drag decide:
    // a target strafing up and down (the Y cap is the tight one), and a still target while the
    // view climbs 800 px/s under sustained fire (recoil control 400 px/s, doubled while scoped).
    std::printf("\n| case | detections | RMS after 1st scope-in | RMS after 2nd scope-in | locks lost after 2nd |\n");
    std::printf("| --- | --- | ---: | ---: | ---: |\n");
    const ScopedVariant variants[] = {
        {"strafe, vertical", scopedVerticalStrafe()},
        {"still, climb 800 px/s", simulation::stationary(0.0f, 0.0f), 400.0f, 800.0f},
    };
    for (const ScopedVariant& variant : variants) {
        for (const Phone& phone : phones) {
            const ScopedScore score = runScopedCase(phone.truth, true, variant);
            std::printf("| %-22s | %-11s | %6.1f px | %6.1f px | %5.1f |\n", variant.name, phone.name, score.rmsFirstS,
                        score.rmsSecondS, score.lockLosses);
        }
    }
}

/// How the aim did after a gain step at a known time: how long the gain in use took to settle
/// on the new value, and how many step resets the detector declared getting there.
struct StepScore {
    double settleS = -1.0;
    double resets = 0.0;
};

/// Runs one gain-step case with each seed: the true gain steps from `fromGain` to `toGain` at
/// `stepS`, the assist is never told anything about it, and the settle is the first instant
/// after the step from which the gain in use stays within 10% of `toGain` to the end of a 2 s
/// window. `scopedAt` is empty for a step with no scoping at all; when given, the assist is
/// told the player is scoped whenever it says so.
StepScore runStepCase(const simulation::SimulatedGame::Truth& phoneTruth, const simulation::SimulatedGame::Path& path,
                      float stepS, float fromGain, float toGain, const std::function<bool(float)>& scopedAt,
                      const std::function<float(float)>& zoomAt) {
    StepScore total;
    double settleSum = 0.0;
    int settled = 0;
    for (const uint32_t seed : kSeeds) {
        simulation::SimulatedGame::Truth truth = phoneTruth;
        truth.gainAt = [=](float t) { return t < stepS ? fromGain : toGain; };
        if (scopedAt) {
            truth.scopedAt = scopedAt;
        }
        if (zoomAt) {
            truth.zoomAt = zoomAt;
        }
        simulation::SimulatedGame game(truth, simulation::baseSettings(), path, seed);
        std::vector<float> gains;   // the gain in use each millisecond of the 2 s after the step
        gains.reserve(2000);
        game.run(stepS + 2.0f, [&](float t, float, float) {
            if (t >= stepS) {
                gains.push_back(game.camera().response().gainX);
            }
        });
        total.resets += static_cast<double>(game.camera().gainStepResets());
        float lastBad = -1.0f;
        for (size_t i = 0; i < gains.size(); ++i) {
            if (std::fabs(gains[i] - toGain) >= 0.1f * toGain) {
                lastBad = stepS + static_cast<float>(i) * 0.001f;
            }
        }
        if (lastBad < 0.0f) {
            settleSum += 0.0;
            ++settled;
        } else if (lastBad < stepS + 2.0f) {
            settleSum += lastBad + 0.001f - stepS;
            ++settled;
        }
    }
    const double seeds = static_cast<double>(std::size(kSeeds));
    total.settleS = settled > 0 ? settleSum / settled : -1.0;
    total.resets /= seeds;
    return total;
}

/// A gain step the picture detector can never see, judged two ways: the gain steps 1.5 to 0.75
/// with no scoping at all (a sensitivity change mid-fight), and the same step while the player
/// is scoped throughout but the scoped state learned the hipfire gain first (a stored scoped
/// gain that was wrong). In both, the step detector is the only thing that can notice.
void benchGainStepCases() {
    struct Phone {
        const char* name;
        simulation::SimulatedGame::Truth truth;
    };
    const Phone phones[] = {
        {"60/s, 20 ms", phoneDetecting(16, 20, 2.0f)},
        {"30/s, 40 ms", phoneDetecting(33, 40, 2.5f)},
        {"15/s, 70 ms", phoneDetecting(66, 70, 3.0f)},
        {"8/s, 124 ms", phoneDetecting(125, 124, 3.5f)},
    };
    const auto alwaysScoped = [](float) { return true; };
    const auto zoom4 = [](float) { return 4.0f; };
    std::printf("\n| gain step, no scoping | detections | gain settles | step resets |\n");
    std::printf("| --- | --- | ---: | ---: |\n");
    for (const Phone& phone : phones) {
        const StepScore score = runStepCase(phone.truth, strafingLegs(400.0f, 0.5f), 2.0f, 1.5f, 0.75f, {}, {});
        char settle[24];
        if (score.settleS < 0.0) {
            std::snprintf(settle, sizeof(settle), "never");
        } else {
            std::snprintf(settle, sizeof(settle), "%.2f s", score.settleS);
        }
        std::printf("| %-20s | %-11s | %10s | %5.1f |\n", "1.5 to 0.75 at 2 s", phone.name, settle, score.resets);
    }
    std::printf("\n| gain step, scoped throughout | detections | gain settles | step resets |\n");
    std::printf("| --- | --- | ---: | ---: |\n");
    for (const Phone& phone : phones) {
        const StepScore score = runStepCase(phone.truth, strafingLegs(1600.0f, 0.5f), 2.0f, 1.5f, 0.75f, alwaysScoped, zoom4);
        char settle[24];
        if (score.settleS < 0.0) {
            std::snprintf(settle, sizeof(settle), "never");
        } else {
            std::snprintf(settle, sizeof(settle), "%.2f s", score.settleS);
        }
        std::printf("| %-20s | %-11s | %10s | %5.1f |\n", "1.5 to 0.75 at 2 s", phone.name, settle, score.resets);
    }
}

/// The load crossover the gate re-timing is for: the game saturates the GPU while the CPU stays
/// put, and the aim has to notice and switch backends -- without losing a lock to do it.
///
/// The driver is the pipeline's re-timing half, fed with simulated time: it smooths the
/// inference time the way recordStats() does (weight 0.05, fed every 100 ms), asks the real
/// GatePolicy when to re-time, and, while a re-time runs, hides the target from the detector
/// (the pipeline thread is busy timing the challenger and detects nothing). The latency the
/// game sees comes from here: the GPU is fast until the game saturates it at 2 s, the CPU is
/// steady throughout, and the detector's period is its latency (a serial detector).
struct GateDriver {
    /// GPU latency before the crossover (ms), and after it; CPU latency throughout (ms).
    static constexpr float kGpuBeforeMs = 100.0f;
    static constexpr float kGpuAfterMs = 200.0f;
    static constexpr float kCpuMs = 120.0f;
    /// When the game saturates the GPU (s), and the lull the switch waits for (s).
    static constexpr float kCrossoverS = 2.0f;
    static constexpr float kLullFromS = 12.0f;
    static constexpr float kLullToS = 18.0f;
    /// No detections while a re-time runs: the challenger-only half of the ~3 s a full
    /// re-timing costs.
    static constexpr int64_t kBlackoutNs = 1'500'000'000LL;

    GatePolicy policy;       ///< The real re-timing policy, driven by simulated time.
    bool usePolicy = true;   ///< False: never re-time (the no-re-gating row).
    bool useGpu = true;      ///< Which backend the simulated phone is on.
    bool waitForLull = true; ///< False: re-time as soon as the trigger fires, even locked (the contrast row).
    bool retiming = false;
    int64_t blackoutUntilNs = 0;   ///< No detections until then, while a re-time is running.
    float emaMs = kGpuBeforeMs;    ///< Smoothed inference time, as recordStats() keeps it.
    int64_t lastFeedNs = 0;
    float switchAtS = -1.0f;       ///< When the backend flipped, if it did.
    int switches = 0;

    float latencyAt(float t) const {
        return useGpu ? (t < kCrossoverS ? kGpuBeforeMs : kGpuAfterMs) : kCpuMs;
    }

    bool visibleAt(float t) const {
        if (t >= kLullFromS && t < kLullToS) {
            return false;
        }
        if (retiming && simulation::SimulatedGame::clockAt(t) < blackoutUntilNs) {
            return false;
        }
        return true;
    }

    /// Called from the run's sample callback, every millisecond; does its work every 100 ms.
    void update(simulation::SimulatedGame& game, float t) {
        const int64_t nowNs = simulation::SimulatedGame::clockAt(t);
        if (nowNs - lastFeedNs < 100 * simulation::kMs) {
            return;
        }
        lastFeedNs = nowNs;
        emaMs = emaMs + (latencyAt(t) - emaMs) * 0.05f;
        if (retiming) {
            if (nowNs >= blackoutUntilNs) {
                retiming = false;
                // The challenger here is always the CPU, steady at 120 ms, against the
                // incumbent's live latency. (A second re-time never starts in this 30 s
                // run: the cooldown is 60 s.)
                if (policy.recordRetimeResult(kCpuMs, emaMs, nowNs)) {
                    useGpu = false;
                    switchAtS = t;
                    ++switches;
                }
            }
            return;
        }
        if (!usePolicy) {
            return;
        }
        // Locked: a confirmed or coasting track is being followed.
        TrackView views[kMaxTracks];
        const int count = game.tracker().snapshot(nowNs, views, kMaxTracks, true);
        bool locked = false;
        for (int i = 0; i < count; ++i) {
            if (views[i].phase == TrackPhase::kTracked || views[i].phase == TrackPhase::kCoasting) {
                locked = true;
                break;
            }
        }
        // The frame age is the inference time plus ~15 ms for the copy, the wait and the
        // compositor -- the split the Pipeline line shows. It is the same number the
        // pipeline's recordStats() smooths, so the trigger sees what the phone would.
        if (policy.shouldRetime(emaMs, emaMs + 15.0f, waitForLull && locked, false, nowNs)) {
            policy.noteRetime(nowNs);
            retiming = true;
            blackoutUntilNs = nowNs + kBlackoutNs;
        }
    }
};

/// How the aim did in the gate scenario: the RMS error and the share of the time the head was
/// under the crosshair while the GPU was slow (2-12 s) and after the target came back (18-30 s),
/// how many locks were lost over the whole run, and when the backend flipped, if it did.
struct GateScore {
    double rmsBefore = 0.0;
    double rmsAfter = 0.0;
    double onHeadBefore = 0.0;
    double onHeadAfter = 0.0;
    double lockLosses = 0.0;
    double switchAtS = -1.0;
    double switches = 0.0;
};

/// Runs one gate case with each seed and averages what the aim did. The target strafes at
/// 400 px/s, the GPU slows from 100 ms to 200 ms at 2 s, and the target is out of view from
/// 12 s to 18 s -- the lull the switch waits for.
GateScore runGateCase(bool usePolicy, bool waitForLull, bool startOnCpu) {
    GateScore total;
    double switchSum = 0.0;
    int switched = 0;
    for (const uint32_t seed : kSeeds) {
        GateDriver driver;
        driver.usePolicy = usePolicy;
        driver.waitForLull = waitForLull;
        if (startOnCpu) {
            driver.useGpu = false;
            driver.emaMs = GateDriver::kCpuMs;
        }
        simulation::SimulatedGame::Truth truth;
        truth.detectionPeriodMs = 100;   // the starting rate, ~10/s on the GPU
        truth.detectionLatencyMs = 100;
        truth.noisePx = 3.5f;
        truth.dropoutRate = 0.10f;
        truth.cameraPeriodMs = 33;
        truth.detectionLatencyAt = [&](float t) { return static_cast<int>(driver.latencyAt(t)); };
        truth.detectionPeriodAt = [&](float t) { return static_cast<int>(driver.latencyAt(t)); };
        truth.visibleAt = [&](float t) { return driver.visibleAt(t); };
        simulation::SimulatedGame game(truth, simulation::baseSettings(), strafingLegs(400.0f, 0.5f), seed);
        double beforeSquares = 0.0;
        double afterSquares = 0.0;
        int beforeSamples = 0;
        int afterSamples = 0;
        int beforeOnHead = 0;
        int afterOnHead = 0;
        const uint64_t lostBefore = game.tracker().lockLost();
        game.run(30.0f, [&](float t, float errorX, float errorY) {
            driver.update(game, t);
            const double distanceSq = static_cast<double>(errorX) * errorX + static_cast<double>(errorY) * errorY;
            if (t >= 2.0f && t < 12.0f) {
                beforeSquares += distanceSq;
                ++beforeSamples;
                beforeOnHead += distanceSq <= kHeadRadiusPx * kHeadRadiusPx ? 1 : 0;
            }
            if (t >= 18.0f) {
                afterSquares += distanceSq;
                ++afterSamples;
                afterOnHead += distanceSq <= kHeadRadiusPx * kHeadRadiusPx ? 1 : 0;
            }
        });
        total.rmsBefore += std::sqrt(beforeSquares / std::max(beforeSamples, 1));
        total.rmsAfter += std::sqrt(afterSquares / std::max(afterSamples, 1));
        total.onHeadBefore += 100.0 * beforeOnHead / std::max(beforeSamples, 1);
        total.onHeadAfter += 100.0 * afterOnHead / std::max(afterSamples, 1);
        total.lockLosses += static_cast<double>(game.tracker().lockLost() - lostBefore);
        total.switches += driver.switches;
        if (driver.switchAtS >= 0.0f) {
            switchSum += driver.switchAtS;
            ++switched;
        }
    }
    const double seeds = static_cast<double>(std::size(kSeeds));
    total.rmsBefore /= seeds;
    total.rmsAfter /= seeds;
    total.onHeadBefore /= seeds;
    total.onHeadAfter /= seeds;
    total.lockLosses /= seeds;
    total.switches /= seeds;
    total.switchAtS = switched > 0 ? switchSum / switched : -1.0;
    return total;
}

/// The aim when the GPU slows under the game: four rows. (a) no re-gating, the GPU stays slow
/// to the end; (b) the gate re-times and switches to the CPU in the lull, so the aim after the
/// target returns should match the always-CPU row; (b2) the same, but re-timing as soon as the
/// trigger fires, mid-fight -- the contrast row, showing the lock the lull guard saves;
/// (c) the CPU throughout, the control. The lull costs one lock in every row.
void benchGate() {
    std::printf("\n| re-gating | RMS 2-12 s (GPU slow) | head 2-12 s | RMS 18-30 s (after) | head 18-30 s | locks lost | switched at |\n");
    std::printf("| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    const struct Row {
        const char* name;
        bool usePolicy;
        bool waitForLull;
        bool startOnCpu;
    } rows[] = {
        {"(a) no re-gating", false, true, false},
        {"(b) re-gate, wait for lull", true, true, false},
        {"(b2) re-gate, no lull guard", true, false, false},
        {"(c) CPU throughout", false, true, true},
    };
    for (const Row& row : rows) {
        const GateScore score = runGateCase(row.usePolicy, row.waitForLull, row.startOnCpu);
        char switched[24];
        if (score.switchAtS < 0.0) {
            std::snprintf(switched, sizeof(switched), "never");
        } else {
            std::snprintf(switched, sizeof(switched), "%.1f s", score.switchAtS);
        }
        std::printf("| %-27s | %6.1f px | %5.1f%% | %6.1f px | %5.1f%% | %5.1f | %9s |\n", row.name,
                    score.rmsBefore, score.onHeadBefore, score.rmsAfter, score.onHeadAfter,
                    score.lockLosses, switched);
    }
}

}  // namespace

/// Runs the step timings, then the simulated cameras, the moving targets and the targets behind cover. With "camera",
/// "follow", "cover", "trigger", "self", "scope" or "gate" only that simulation runs.
int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "camera") {
        benchUnknownCamera();
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "follow") {
        benchMovingTargets();
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "cover") {
        benchCover();
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "trigger") {
        benchTrigger();
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "self") {
        benchSelf();
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "scope") {
        benchScoped();
        benchGainStepCases();
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "gate") {
        benchGate();
        return 0;
    }
    const int runs = argc > 1 ? std::atoi(argv[1]) : 200;
    std::printf("| step | median (us) | 95th percentile (us) | runs |\n| --- | ---: | ---: | ---: |\n");
    benchColourFinder(runs);
    benchDecoder(runs);
    benchCameraLook(runs);
    benchTracker(runs);
    benchAimStep(runs);
    benchTouchMerger(runs);
    benchFingerprint(runs);
    benchUnknownCamera();
    benchMovingTargets();
    benchCover();
    benchTrigger();
    benchSelf();
    benchScoped();
    benchGate();
    return 0;
}
