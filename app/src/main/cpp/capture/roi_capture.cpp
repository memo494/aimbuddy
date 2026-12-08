#include "roi_capture.h"

#include <algorithm>
#include <chrono>
#include <cstring>

#include "../core/scope_detect.h"
#include "../utils/logger.h"

namespace aimbuddy {

namespace {

const char* sourceName(FrameClock::Source source) {
    switch (source) {
        case FrameClock::Source::Monotonic: return "CLOCK_MONOTONIC";
        case FrameClock::Source::Boottime: return "CLOCK_BOOTTIME";
        default: return "undecided";
    }
}

int64_t steadyNowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

}  // namespace

void RoiCapture::configure(const CaptureGeometry& geometry) {
    std::lock_guard<std::mutex> lock(geometryMutex_);
    geometry_ = geometry;
    // A new session may come from a different source; its clock is decided afresh.
    frameClock_.reset();
    loggedFrameClock_ = false;
    loggedSource_ = FrameClock::Source::Unknown;
    decidedClockSource_.store(static_cast<int>(FrameClock::Source::Unknown), std::memory_order_relaxed);
}

void RoiCapture::setScreenSize(int width, int height) {
    std::lock_guard<std::mutex> lock(geometryMutex_);
    geometry_.screenWidth = width;
    geometry_.screenHeight = height;
}

CaptureGeometry RoiCapture::geometry() const {
    std::lock_guard<std::mutex> lock(geometryMutex_);
    return geometry_;
}

RoiRect RoiCapture::currentRoi() const {
    return computeRoi(geometry(), zoneRadius_.load(std::memory_order_relaxed),
                      modelSize_.load(std::memory_order_relaxed), scoped_.load(std::memory_order_relaxed));
}

bool RoiCapture::ingest(AHardwareBuffer* buffer, int64_t imageTimestampNs) {
    // Read before the lock and the copy, so a frame whose stamp cannot be used gets the time it arrived.
    const FrameClock::Now arrival = FrameClock::readNow();
    const int64_t arrivalNs = arrival.monotonicNs > 0 ? arrival.monotonicNs : steadyNowNs();

    AHardwareBuffer_Desc desc;
    AHardwareBuffer_describe(buffer, &desc);
    if (desc.format != AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM) {
        if (!loggedBadFormat_) {
            LOGE("Unsupported capture buffer format %u", desc.format);
            loggedBadFormat_ = true;
        }
        return false;
    }

    // The buffer is the source of truth for the capture size; the screen size comes from configure().
    CaptureGeometry geometry = this->geometry();
    geometry.captureWidth = static_cast<int>(desc.width);
    geometry.captureHeight = static_cast<int>(desc.height);
    const RoiRect roi = computeRoi(geometry, zoneRadius_.load(std::memory_order_relaxed),
                                   modelSize_.load(std::memory_order_relaxed),
                                   scoped_.load(std::memory_order_relaxed));
    if (roi.side <= 0) {
        return false;
    }

    ARect lockRect;
    lockRect.left = roi.x;
    lockRect.top = roi.y;
    lockRect.right = roi.x + roi.side;
    lockRect.bottom = roi.y + roi.side;
    void* pixels = nullptr;
    if (AHardwareBuffer_lock(buffer, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, &lockRect, &pixels) != 0 ||
        pixels == nullptr) {
        LOGE("Failed to lock capture buffer");
        return false;
    }

    RoiFrame& frame = mailbox_.beginWrite();
    const size_t sideBytes = static_cast<size_t>(roi.side) * 4;
    frame.rgba.resize(sideBytes * static_cast<size_t>(roi.side));
    const size_t strideBytes = static_cast<size_t>(desc.stride) * 4;
    const uint8_t* source = static_cast<const uint8_t*>(pixels) +
                            static_cast<size_t>(roi.y) * strideBytes + static_cast<size_t>(roi.x) * 4;
    uint8_t* target = frame.rgba.data();
    const int64_t copyStartNs = steadyNowNs();
    for (int row = 0; row < roi.side; ++row) {
        std::memcpy(target + row * sideBytes, source + row * strideBytes, sideBytes);
    }
    lastCopyMs_.store(static_cast<float>(steadyNowNs() - copyStartNs) * 1e-6f,
                      std::memory_order_relaxed);
    AHardwareBuffer_unlock(buffer, nullptr);

    if (!loggedFrameClock_) {
        LOGI("Frame clock: raw stamp %lld, CLOCK_MONOTONIC %lld, CLOCK_BOOTTIME %lld (ns)",
             static_cast<long long>(imageTimestampNs), static_cast<long long>(arrival.monotonicNs),
             static_cast<long long>(arrival.boottimeNs));
        loggedFrameClock_ = true;
    }
    // Out-of-order frames are not clamped here: the pipeline already skips a frame stamped no later than the last.
    const int64_t captureNs = frameClock_.toMonotonic(imageTimestampNs, arrival, arrivalNs);
    if (frameClock_.source() != loggedSource_) {
        LOGI("Frame timestamps are on %s", sourceName(frameClock_.source()));
        loggedSource_ = frameClock_.source();
        decidedClockSource_.store(static_cast<int>(loggedSource_), std::memory_order_relaxed);
    }
    frame.roi = roi;
    frame.geometry = geometry;
    frame.captureTimeNs = captureNs;
    mailbox_.publish();
    // The detector starts on the frame now, and what the observer does with it (the camera look, which can take
    // several milliseconds) runs alongside, not in front. The slot is not written again before this thread asks for
    // the next frame, so the observer can read it while the detector does.
    if (observer_) {
        observer_(frame);
    }

    // Once a second, the centre square downscaled to greyscale, for the scope-circle check.
    // The buffer is locked a second time, only on those frames; a failed lock skips the probe
    // and leaves the frame itself alone. The lock returns the buffer's origin (as the region
    // copy above relies on), so the square's own offset is added here too.
    const int64_t probeTimeNs = frame.captureTimeNs;
    if (probeObserver_ != nullptr && probeTimeNs - lastProbeNs_ >= kScopeProbeIntervalNs) {
        lastProbeNs_ = probeTimeNs;
        const int square = std::min(static_cast<int>(desc.width), static_cast<int>(desc.height));
        if (square >= kScopeProbeSide) {
            ARect probeRect;
            probeRect.left = (static_cast<int>(desc.width) - square) / 2;
            probeRect.top = (static_cast<int>(desc.height) - square) / 2;
            probeRect.right = probeRect.left + square;
            probeRect.bottom = probeRect.top + square;
            void* probePixels = nullptr;
            if (AHardwareBuffer_lock(buffer, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, &probeRect,
                                     &probePixels) == 0 &&
                probePixels != nullptr) {
                probe_.grey.resize(static_cast<size_t>(kScopeProbeSide) * kScopeProbeSide);
                const size_t strideBytes = static_cast<size_t>(desc.stride) * 4;
                const uint8_t* squareOrigin =
                    static_cast<const uint8_t*>(probePixels) +
                    static_cast<size_t>(probeRect.top) * strideBytes +
                    static_cast<size_t>(probeRect.left) * 4;
                makeScopeProbeGrey(squareOrigin, square, square, strideBytes, probe_.grey.data(),
                                   kScopeProbeSide);
                AHardwareBuffer_unlock(buffer, nullptr);
                probe_.side = kScopeProbeSide;
                probe_.captureTimeNs = probeTimeNs;
                probeObserver_(probe_);
            }
        }
    }
    return true;
}

}  // namespace aimbuddy
