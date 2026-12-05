#include "core/scope_button.h"

#include "test_harness.h"

using aimbuddy::ScopeButton;

TEST(in_tap_mode_each_press_opens_or_closes_the_scope) {
    ScopeButton button;
    CHECK(!button.update(ScopeButton::kTap, false, 5, true));   // the first report is only the starting count
    CHECK(button.update(ScopeButton::kTap, true, 6, true));     // pressed: scoped
    CHECK(button.update(ScopeButton::kTap, false, 6, true));    // lifted: still scoped
    CHECK(!button.update(ScopeButton::kTap, false, 7, false));  // pressed again (even a stale report counts)
    CHECK(!button.update(ScopeButton::kTap, false, 9, true));   // two quick presses between reports: open and closed
}

TEST(in_tap_mode_the_count_wraps_and_a_large_jump_is_not_trusted) {
    ScopeButton button;
    button.update(ScopeButton::kTap, false, 65535, true);
    CHECK(button.update(ScopeButton::kTap, false, 0, true));     // wrapped by one press
    CHECK(button.update(ScopeButton::kTap, false, 1000, true));  // a restarted helper: unchanged
    button.forgetCount();
    CHECK(button.update(ScopeButton::kTap, false, 3, true));     // new start, still as it was
    CHECK(!button.update(ScopeButton::kTap, false, 4, true));
}

TEST(in_hold_mode_the_scope_is_open_only_while_held_and_reported) {
    ScopeButton button;
    CHECK(button.update(ScopeButton::kHold, true, 1, true));
    CHECK(!button.update(ScopeButton::kHold, true, 1, false));   // the helper went quiet
    CHECK(!button.update(ScopeButton::kHold, false, 1, true));
    button.update(ScopeButton::kHold, true, 2, true);
    button.reset();
    CHECK(!button.scoped());
}
