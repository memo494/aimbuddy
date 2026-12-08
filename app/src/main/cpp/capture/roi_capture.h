#ifndef AIMBUDDY_CAPTURE_ROI_CAPTURE_H
#define AIMBUDDY_CAPTURE_ROI_CAPTURE_H

#include <android/hardware_buffer.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <vector>

#include "../core/frame_clock.h"
#include "../core/frame_mailbox.h"
#include "../core/geometry.h"

namespace aimbuddy {

/// The centre region of one captured frame, copied out of the capture buffer.
struct RoiFrame {
    std::vector<uint8_t> rgba;  ///< Tightly packed RGBA, side * side * 4 bytes.
    RoiRect roi;                ///< Where the region sits in the capture image.
    CaptureGeometry geometry;   ///< Grid sizes in effect when the frame was taken.
    int64_t captureTimeNs = 0;  ///< When the frame was on screen (steady clock).
};

/// The centre square of one captured frame, downscaled to greyscale for the scope-circle
/// check: the scope's dark ring is wider than the detector's small region, so the check
/// reads this instead, once a second. `grey` is `side` by `side` bytes, one a pixel.
struct ScopeProbe {
    std::vector<uint8_t> grey;  ///< The downscaled centre square, side * side bytes.
    int side = 0;               ///< Side of the square, in pixels.
    int64_t captureTimeNs = 0;  ///< When the frame was on screen (steady clock).
};

/// The side of the scope probe, in pixels: small enough to copy once a second without
/// noticing, large enough that the scope's ring still spans dozens of pixels.
constexpr int kScopeProbeSide = 192;

/// How often a scope probe is taken, in nanoseconds: the scope check runs once a second,
/// not once a frame.
constexpr int64_t kScopeProbeIntervalNs = 1'000'000'000;

/**
 * Copies the detector's region out of each captured frame and publishes it.
 *
 * The capture buffer belongs to the ImageReader and is recycled the moment the Kotlin
 * callback returns, so the pixels are copied synchronously instead of being queued by
 * reference. Only the region the detector needs is touched, a few hundred kilobytes
 * per frame instead of the whole screen. Once a second it also copies the centre square
 * downscaled to greyscale (see ScopeProbe): the scope-circle check reads that, because
 * the detector's region sits entirely inside the scope circle and can never see its ring.
 */
class RoiCapture {
public:
    /// Called on the capture thread with every frame, once it is filled in and published: the detector is already at work on it. It must only read the frame.
    using FrameObserver = std::function<void(const RoiFrame&)>;

    /// Called on the capture thread with each scope probe, once a second at most, with the
    /// probe filled in. It must only read the probe: the buffer is reused for the next one.
    using ScopeProbeObserver = std::function<void(const ScopeProbe&)>;

    /// Sets the grid sizes. Call before frames arrive (capture stopped).
    void configure(const CaptureGeometry& geometry);

    /// Sets who is told about every frame. Call before frames arrive (capture stopped).
    void setFrameObserver(FrameObserver observer) { observer_ = std::move(observer); }

    /// Sets who is told about each scope probe. Call before frames arrive (capture stopped).
    void setScopeProbeObserver(ScopeProbeObserver observer) { probeObserver_ = std::move(observer); }

    /// Updates only the screen grid, for when the overlay surface changes size.
    void setScreenSize(int width, int height);

    /// Sets the detection-zone radius in screen pixels; takes effect on the next frame.
    void setZoneRadius(float screenPx) { zoneRadius_.store(screenPx, std::memory_order_relaxed); }

    /// Says whether the player is looking through a scope; widens the region the detector looks at
    /// (see computeRoi). Takes effect on the next frame. Set from the scope probe in the pipeline.
    void setScoped(bool scoped) { scoped_.store(scoped, std::memory_order_relaxed); }

    /// Sets the width and height of the network input, which sets the smallest useful region.
    void setModelSize(int pixels) { modelSize_.store(pixels, std::memory_order_relaxed); }

    /// The region currently being copied, in capture pixels.
    RoiRect currentRoi() const;

    /// The grid sizes currently in effect.
    CaptureGeometry geometry() const;

    /// Copies the region out of `buffer` and publishes it. Returns false if the frame was skipped.
    bool ingest(AHardwareBuffer* buffer, int64_t imageTimestampNs);

    /// How long the last region copy took, in milliseconds. The copy is the only work the
    /// capture thread does per frame, so this is the capture stage's own cost in the frame's age.
    float lastCopyMs() const { return lastCopyMs_.load(std::memory_order_relaxed); }

    /// The frame clock the capture decided on (CLOCK_MONOTONIC or CLOCK_BOOTTIME), or Unknown
    /// before the first frames decide it. Read from the pipeline thread for the session log.
    FrameClock::Source frameClockSource() const {
        return static_cast<FrameClock::Source>(decidedClockSource_.load(std::memory_order_relaxed));
    }

    LatestMailbox<RoiFrame>& mailbox() { return mailbox_; }
    const LatestMailbox<RoiFrame>& mailbox() const { return mailbox_; }

private:
    mutable std::mutex geometryMutex_;
    CaptureGeometry geometry_;
    std::atomic<float> zoneRadius_{200.0f};
    std::atomic<bool> scoped_{false};
    std::atomic<int> modelSize_{256};
    LatestMailbox<RoiFrame> mailbox_;
    FrameObserver observer_;
    ScopeProbeObserver probeObserver_;
    ScopeProbe probe_;                ///< Reused for each probe; the observer must only read it.
    int64_t lastProbeNs_ = 0;         ///< When the last scope probe was taken (capture thread only).
    std::atomic<float> lastCopyMs_{0.0f};  ///< How long the last region copy took, milliseconds.
    bool loggedBadFormat_ = false;
    FrameClock frameClock_;                 ///< Puts frame timestamps on the steady clock; capture thread only.
    bool loggedFrameClock_ = false;         ///< The first frame's raw stamp and both clocks were logged.
    FrameClock::Source loggedSource_ = FrameClock::Source::Unknown;
    std::atomic<int> decidedClockSource_{static_cast<int>(FrameClock::Source::Unknown)};  ///< Decided clock, mirrored for the pipeline thread.
};

}  // namespace aimbuddy

#endif  // AIMBUDDY_CAPTURE_ROI_CAPTURE_H
