#ifndef AIMBUDDY_CORE_RESPONSE_WINDOW_H
#define AIMBUDDY_CORE_RESPONSE_WINDOW_H

#include <algorithm>
#include <cstddef>
#include <cstdio>

#include "camera_response.h"

namespace aimbuddy {

/**
 * The camera response the aim planned with over one log interval: the lowest, highest and latest
 * gains, and the latest delay and confidence.
 *
 * The session log gets one line every five seconds, but a look through a scope often lasts a second
 * or two. A single reading at the end of the interval would mostly miss it; the range does not: a
 * scope that makes the camera answer the finger much harder shows as a wide gap between the lowest
 * and the highest gain, and the aim overshooting and swinging through a scope can then be told
 * apart from a response that never changed.
 *
 * Fed from one thread (the pipeline's), read from the same one. No allocation.
 */
class ResponseWindow {
public:
    /// Notes the response in use now and how far it is trusted (0 to 1).
    void add(const CameraResponse& response, float confidence) {
        if (samples_ == 0) {
            minGainX_ = maxGainX_ = response.gainX;
            minGainY_ = maxGainY_ = response.gainY;
        } else {
            minGainX_ = std::min(minGainX_, response.gainX);
            maxGainX_ = std::max(maxGainX_, response.gainX);
            minGainY_ = std::min(minGainY_, response.gainY);
            maxGainY_ = std::max(maxGainY_, response.gainY);
        }
        last_ = response;
        lastConfidence_ = confidence;
        ++samples_;
    }

    /// Starts the next interval.
    void clear() { samples_ = 0; }

    /// How many responses were noted since the last clear().
    int samples() const { return samples_; }

    /**
     * Writes the interval as one line, for example
     * "Camera: gain x 1.52 (1.40 to 3.10), y 1.48 (1.45 to 2.90), delay 52 ms, confidence 0.80".
     * Returns false and writes nothing when nothing was noted.
     */
    bool format(char* out, size_t size) const {
        if (samples_ == 0 || out == nullptr || size == 0) {
            return false;
        }
        std::snprintf(out, size, "Camera: gain x %.2f (%.2f to %.2f), y %.2f (%.2f to %.2f), delay %.0f ms, confidence %.2f",
                      last_.gainX, minGainX_, maxGainX_, last_.gainY, minGainY_, maxGainY_,
                      last_.delayS * 1000.0f, lastConfidence_);
        return true;
    }

private:
    int samples_ = 0;
    float minGainX_ = 0.0f;
    float maxGainX_ = 0.0f;
    float minGainY_ = 0.0f;
    float maxGainY_ = 0.0f;
    CameraResponse last_;
    float lastConfidence_ = 0.0f;
};

}  // namespace aimbuddy

#endif  // AIMBUDDY_CORE_RESPONSE_WINDOW_H
