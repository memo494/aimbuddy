#include <cstring>
#include <string>

#include "core/response_window.h"
#include "test_harness.h"

using aimbuddy::CameraResponse;
using aimbuddy::ResponseWindow;

namespace {

CameraResponse responseOf(float gainX, float gainY, float delayS) {
    CameraResponse response;
    response.gainX = gainX;
    response.gainY = gainY;
    response.delayS = delayS;
    return response;
}

}  // namespace

TEST(response_window_writes_nothing_before_a_response_is_noted) {
    ResponseWindow window;
    char line[160] = "untouched";
    CHECK(!window.format(line, sizeof(line)));
    CHECK(std::strcmp(line, "untouched") == 0);
    CHECK(window.samples() == 0);
}

// A look through a scope lasts a second or two of a five-second interval: the range must keep it
// even when the interval ends back at the unscoped response.
TEST(response_window_keeps_a_short_scope_jump_that_the_latest_reading_misses) {
    ResponseWindow window;
    for (int i = 0; i < 100; ++i) window.add(responseOf(1.50f, 1.40f, 0.050f), 0.8f);
    for (int i = 0; i < 60; ++i) window.add(responseOf(3.10f, 2.90f, 0.060f), 0.6f);
    for (int i = 0; i < 140; ++i) window.add(responseOf(1.52f, 1.48f, 0.052f), 0.8f);
    char line[160];
    CHECK(window.format(line, sizeof(line)));
    CHECK(std::string(line) ==
          "Camera: gain x 1.52 (1.50 to 3.10), y 1.48 (1.40 to 2.90), delay 52 ms, confidence 0.80");
    CHECK(window.samples() == 300);
}

TEST(response_window_starts_over_after_clear) {
    ResponseWindow window;
    window.add(responseOf(4.00f, 4.00f, 0.100f), 0.5f);
    window.clear();
    char line[160];
    CHECK(!window.format(line, sizeof(line)));
    window.add(responseOf(1.20f, 1.10f, 0.040f), 0.9f);
    CHECK(window.format(line, sizeof(line)));
    CHECK(std::string(line) ==
          "Camera: gain x 1.20 (1.20 to 1.20), y 1.10 (1.10 to 1.10), delay 40 ms, confidence 0.90");
}
