#include "aim_loop.h"

#include <sys/resource.h>
#include <time.h>

#include <algorithm>
#include <cstdarg>
#include <cstdio>

#include "../core/display_bounds.h"
#include "../utils/logger.h"

namespace aimbuddy {

namespace {

/// How often the controller steps while the assist is working: 125 times a second.
constexpr int64_t kActivePeriodNs = 8'000'000;

/// How often the loop looks around while the assist is off: just often enough to notice the switch.
constexpr int64_t kIdlePeriodNs = 20'000'000;

/// How often the player's wishes are read.
constexpr int64_t kConfigRefreshNs = 100'000'000;

/// How often what was learned about the camera is passed on to be kept.
constexpr int64_t kLearnedReportNs = 5'000'000'000;

/// Wait before asking the helper again to take the touchscreen over.
constexpr int64_t kEngageRetryNs = 500'000'000;
constexpr int64_t kEngageRetryAfterRefusalNs = 2'000'000'000;

/// Longest silence towards the helper while it holds the touchscreen, and while it only waits.
constexpr int64_t kHeartbeatNs = 100'000'000;
constexpr int64_t kIdleHeartbeatNs = 1'000'000'000;

/// Time the system is given to settle on its touchscreen, after the helper takes it over and
/// after the screen turns, before the assist's finger goes down. A touch that begins sooner can be
/// lost without a trace, and a finger that went down before the screen turned is lost with it.
constexpr int64_t kSettleNs = 700'000'000;

/// Priority of the loop thread; a late step is a late correction. The system may refuse a value this low.
constexpr int kThreadNice = -8;

/// How much steering (0 to 1) the log calls the player steering; it calls them stopped well below that.
constexpr float kLoggedSteering = 0.5f;

/// How near the fire button's centre a finger must land to count as pressing it, as a share of the display's
/// height. PUBG Mobile's fire button is about a seventh of the height across at its default size; this allows
/// for a thumb landing off its middle and for a slightly larger button.
constexpr float kFireZoneShareOfHeight = 0.09f;

/// The player's fire button counts as held only while the helper keeps saying so: it reports every tick
/// while a finger is down, so an older report means it went quiet.
constexpr int64_t kFireReportMaxAgeNs = 250'000'000;

/// The same for the scope button, which is smaller than the fire button and sits among others (jump,
/// crouch), so a finger must land nearer its middle.
constexpr float kScopeZoneShareOfHeight = 0.065f;

/// A lift of the fire finger is sent this many more times, this far apart (see AimLoop::liftFire).
constexpr int kFireUpRepeats = 3;
constexpr int64_t kFireUpRepeatGapNs = 40'000'000;
/// A fire hold at least this long is written to the session log, so a stuck finger shows there.
constexpr float kLongFireHoldS = 1.5f;

#ifdef AIMBUDDY_DEBUG_HOOKS
/// Rows reserved for a trace: two minutes of steps.
constexpr size_t kTraceReserve = 15000;
#endif

int64_t steadyNowNs() {
    timespec now{};
    clock_gettime(CLOCK_MONOTONIC, &now);
    return static_cast<int64_t>(now.tv_sec) * 1'000'000'000LL + now.tv_nsec;
}

}  // namespace

AimLoop::AimLoop(Tracker* tracker, const ModelProfile* profile, touch::TouchLink* link, CameraMotion* motion)
    : tracker_(tracker), profile_(profile), link_(link), motion_(motion), controller_(AimSettings(), motion) {}

void AimLoop::setDisplay(int width, int height, int rotation) {
    displayChangedNs_.store(steadyNowNs(), std::memory_order_release);
    std::lock_guard<std::mutex> lock(displayMutex_);
    display_.width = width;
    display_.height = height;
    display_.rotation = rotation;
    ++display_.version;
}

AimLoop::Display AimLoop::currentDisplay() const {
    std::lock_guard<std::mutex> lock(displayMutex_);
    return display_;
}

void AimLoop::start() {
    if (running_.exchange(true, std::memory_order_acq_rel)) {
        return;
    }
    thread_ = std::thread([this] { run(); });
}

void AimLoop::stop() {
    if (!running_.exchange(false, std::memory_order_acq_rel) && !thread_.joinable()) {
        return;
    }
    if (thread_.joinable()) {
        thread_.join();
    }
}

AimLoop::Stats AimLoop::stats() const {
    Stats stats;
    stats.helperConnected = link_->isConnected();
    stats.helperState = link_->state();
    stats.helperReason = link_->reason();
    stats.fingerDown = fingerDown_.load(std::memory_order_relaxed);
    stats.firing = fireDown_.load(std::memory_order_relaxed);
    stats.lockedTrack = lockedTrack_.load(std::memory_order_relaxed);
    return stats;
}

void AimLoop::run() {
    LOGI("Aim loop started");
    setpriority(PRIO_PROCESS, 0, kThreadNice);
    // The tracker numbers its targets from 1 again in a new run, so a box given up on in the last run would match a
    // target of this one by its number.
    controller_.forgetScene();

    // Start from what an earlier run measured, so the first move is already close to right.
    if (source_) {
        const AimLoopConfig first = source_();
        motion_->setPrior(first.cameraGuess, first.learnCamera);
        if (first.learnCamera && first.hasLearned) {
            motion_->seed(first.learned, first.learnedConfidence);
        }
        if (first.learnCamera && first.hasLearnedScoped) {
            motion_->seedScoped(first.learnedScoped, first.learnedScopedConfidence);
        }
    }

    int64_t nextNs = steadyNowNs();
    while (running_.load(std::memory_order_acquire)) {
        const int64_t nowNs = steadyNowNs();
        refreshConfig(nowNs);
        link_->pollReports();

        const bool active = config_.enabled && link_->isConnected();
        if (active) {
            syncDisplayWithHelper();
            stepWhileActive(nowNs);
        } else {
            standDown(nowNs);
        }

        // Sleep to the next step on an absolute clock so the rate does not drift; after a long
        // stall start afresh rather than trying to catch up with a burst of steps.
        nextNs += active ? kActivePeriodNs : kIdlePeriodNs;
        const int64_t afterNs = steadyNowNs();
        if (nextNs < afterNs) {
            nextNs = afterNs;
        }
        const timespec wake{static_cast<time_t>(nextNs / 1'000'000'000LL), static_cast<long>(nextNs % 1'000'000'000LL)};
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &wake, nullptr);
    }

    // Leaving: whatever the settings say, the finger comes off and the touchscreen goes back.
    config_.enabled = false;
    standDown(steadyNowNs());
    LOGI("Aim loop stopped");
}

void AimLoop::refreshConfig(int64_t nowNs) {
    if (!source_ || nowNs - lastConfigNs_ < kConfigRefreshNs) {
        return;
    }
    lastConfigNs_ = nowNs;
    config_ = source_();
    controller_.setSettings(config_.aim);
    motion_->setPrior(config_.cameraGuess, config_.learnCamera);
    reportLearned(nowNs);
}

/// Passes recoil rates the controller learned on to be kept, at most once every few seconds: a spray
/// can move them every second, and each keep writes the settings file.
void AimLoop::reportLearnedRecoil(int64_t nowNs) {
    float hipfire = 0.0f;
    float scoped = 0.0f;
    if (controller_.takeLearnedRecoil(&hipfire, &scoped)) {
        pendingRecoil_ = true;
        pendingRecoilHipfire_ = hipfire;
        pendingRecoilScoped_ = scoped;
    }
    if (pendingRecoil_ && recoilSink_ && nowNs - lastRecoilReportNs_ >= kLearnedReportNs) {
        lastRecoilReportNs_ = nowNs;
        pendingRecoil_ = false;
        note("Recoil learned: hipfire %.0f px/s, scoped %.0f px/s", pendingRecoilHipfire_, pendingRecoilScoped_);
        recoilSink_(pendingRecoilHipfire_, pendingRecoilScoped_);
    }
}

void AimLoop::reportLearned(int64_t nowNs) {
    if (!learnedSink_ || !motion_->hasLearned() || nowNs - lastLearnedReportNs_ < kLearnedReportNs) {
        return;
    }
    lastLearnedReportNs_ = nowNs;
    const CameraMotion::LearnedResponses learned = motion_->learnedResponses();
    learnedSink_(learned.hipfire, learned.hipfireConfidence, learned.scoped, learned.scopedConfidence);
}

void AimLoop::syncDisplayWithHelper() {
    const Display display = currentDisplay();
    const uint32_t session = link_->session();
    if (display.width <= 0 || display.height <= 0) {
        return;
    }
    const float fireX = config_.aim.fireX;
    const float fireY = config_.aim.fireY;
    const bool fireMoved = fireX != configuredFireX_ || fireY != configuredFireY_;
    const float scopeX = config_.scopeButtonSet ? config_.scopeX : -1.0f;
    const float scopeY = config_.scopeButtonSet ? config_.scopeY : -1.0f;
    const bool scopeMoved = scopeX != configuredScopeX_ || scopeY != configuredScopeY_;
    if (session == configuredSession_ && display.version == configuredDisplayVersion_ && !fireMoved && !scopeMoved) {
        return;
    }
    if (session == configuredSession_ && display.version == configuredDisplayVersion_) {
        // Only a button moved (the player placed it in the editor): tell the helper that alone.
        if (fireMoved) {
            link_->setFireZone(fireX, fireY, kFireZoneShareOfHeight * static_cast<float>(display.height));
            configuredFireX_ = fireX;
            configuredFireY_ = fireY;
        }
        if (scopeMoved) {
            sendScopeZone(display);
        }
        return;
    }
    link_->configure(display.width, display.height, display.rotation);
    // Where the fire button is, so the helper can say when the player holds it (recoil control pulls
    // only then). The same place the trigger bot presses, which the player sets in the fire editor.
    link_->setFireZone(fireX, fireY, kFireZoneShareOfHeight * static_cast<float>(display.height));
    configuredFireX_ = fireX;
    configuredFireY_ = fireY;
    sendScopeZone(display);
    // A new helper counts the scope presses from zero again.
    scopeButton_.forgetCount();
    controller_.setCrosshair(static_cast<float>(display.width) * 0.5f, static_cast<float>(display.height) * 0.5f);
    if (display.version != configuredDisplayVersion_) {
        controller_.forgetScene();   // the screen turned: the places of the boxes given up on are not the same places now
    }
    configuredSession_ = session;
    configuredDisplayVersion_ = display.version;
}

void AimLoop::sendScopeZone(const Display& display) {
    const float radius = config_.scopeButtonSet ? kScopeZoneShareOfHeight * static_cast<float>(display.height) : 0.0f;
    link_->setScopeZone(config_.scopeX, config_.scopeY, radius);
    configuredScopeX_ = config_.scopeButtonSet ? config_.scopeX : -1.0f;
    configuredScopeY_ = config_.scopeButtonSet ? config_.scopeY : -1.0f;
    // A moved or forgotten button starts unscoped: the player's next press decides.
    scopeButton_.reset();
}

/// Whether the player is looking through a scope, from their presses on the scope button. The
/// button is an override, not the source: the picture probe in the pipeline still decides too,
/// so a placed button that is never tapped no longer leaves the player on the hipfire gain
/// through a scope. The button only adds scoped — for the sights the picture never recognises
/// (red dots and holo sights) — and never takes it away from the probe. Without a placed button
/// the picture is the only source. The log line says the scoped state in use, which the probe
/// may already have set.
void AimLoop::readScope(const touch::TouchLink::PlayerReport& report, int64_t nowNs) {
    if (!config_.scopeButtonSet) {
        if (scopeFromButton_) {
            scopeFromButton_ = false;
            motion_->setScopedByButton(false);
            note("Scope: read from the picture again (no scope button)");
        }
        return;
    }
    if (!scopeFromButton_) {
        scopeFromButton_ = true;
        motion_->setScopedByButton(false);
        loggedScoped_ = motion_->isScoped();
        note("Scope: the scope button is an override (%s mode) — the picture still decides too",
             config_.scopeMode == ScopeButton::kHold ? "hold" : "tap");
    }
    if (report.atNs <= 0) {
        return;   // the helper has not said anything yet
    }
    const bool fresh = nowNs - report.atNs < kFireReportMaxAgeNs;
    const bool scoped = scopeButton_.update(config_.scopeMode, report.activity.scopeHeld, report.activity.scopePresses, fresh);
    motion_->setScopedByButton(scoped);
    const bool combined = motion_->isScoped();
    if (combined != loggedScoped_) {
        loggedScoped_ = combined;
        note("Scope: %s", combined ? "on" : "off");
    }
}

/// A line for the session log the player exports, and for logcat.
void AimLoop::note(const char* format, ...) {
    char line[192];
    va_list args;
    va_start(args, format);
    std::vsnprintf(line, sizeof(line), format, args);
    va_end(args);
    LOGI("%s", line);
    if (sessionNote_) {
        sessionNote_(line);
    }
}

void AimLoop::keepHeartbeat(int64_t nowNs, int64_t maxSilenceNs) {
    if (nowNs - link_->lastSendNs() >= maxSilenceNs) {
        link_->ping();
    }
}

/// What the player's own hands are doing, as far as the touch helper has said.
PlayerInput AimLoop::readPlayer(int64_t nowNs) {
    const touch::TouchLink::PlayerReport report = link_->playerReport();
    const Display display = currentDisplay();
    PlayerInput player;
    player.steering = lookWatch_.update(nowNs, report.activity, report.atNs, config_.aim.anchorX,
                                        static_cast<float>(display.width), static_cast<float>(display.height));
    // A report the helper has not renewed for a moment is not believed: a held fire button would
    // otherwise keep recoil control pulling after the helper went quiet.
    player.firing = report.activity.fireHeld && report.atNs > 0 && nowNs - report.atNs < kFireReportMaxAgeNs;
    readScope(report, nowNs);
    // The log says when the player starts and stops steering (with some slack, so it does not flicker).
    if (player.steering > kLoggedSteering && !loggedSteering_) {
        LOGI("The player is steering the camera");
        loggedSteering_ = true;
    } else if (player.steering < kLoggedSteering * 0.2f && loggedSteering_) {
        LOGI("The player stopped steering the camera");
        loggedSteering_ = false;
    }
    return player;
}

void AimLoop::sendOutput(const AimOutput& output) {
    const Display display = currentDisplay();
    float x = output.x;
    float y = output.y;
    if (!clampDisplayPoint(&x, &y, display.width, display.height)) {
        // A bad target or response estimate must not become a real input event. Release the touch
        // and clear the controller's pursuit and filter state before another touch can begin.
        if (output.action != AimAction::kNone) {
            LOGW("Rejected invalid touch output; releasing the assist finger");
            link_->aimUp();
            controller_.release();
            (void)controller_.step(steadyNowNs(), *tracker_, *profile_, PlayerInput());
        }
        // The step above lifts the fire finger in the controller, but its output is discarded,
        // so lift it here too: a fire finger left down would keep firing.
        if (fireDown_.load(std::memory_order_relaxed)) {
            liftFire(steadyNowNs());
        }
        return;
    }
    switch (output.action) {
        case AimAction::kTouchDown:
            link_->aimDown(x, y);
            break;
        case AimAction::kTouchMove:
            link_->aimMove(x, y);
            break;
        case AimAction::kTouchUp:
            link_->aimUp();
            break;
        case AimAction::kNone:
            break;
    }
    switch (output.trigger) {
        case TriggerAction::kFireDown: {
            float fireX = output.fireX;
            float fireY = output.fireY;
            if (clampDisplayPoint(&fireX, &fireY, display.width, display.height)) {
                link_->fireDown(fireX, fireY);
                fireDown_.store(true, std::memory_order_relaxed);
                fireDownSinceNs_ = steadyNowNs();
                fireUpRepeats_ = 0;
            } else {
                LOGW("Rejected invalid fire output; releasing the fire finger");
                liftFire(steadyNowNs());
            }
            break;
        }
        case TriggerAction::kFireUp:
            liftFire(steadyNowNs());
            break;
        case TriggerAction::kNone:
            break;
    }
}

void AimLoop::stepWhileActive(int64_t nowNs) {
    wasActive_ = true;
    const touch::protocol::State state = link_->state();
    if (state == touch::protocol::State::kMerging) {
        if (!wasMerging_) {
            mergingSinceNs_ = nowNs;
        }
        wasMerging_ = true;
        const int64_t displayChangedNs = displayChangedNs_.load(std::memory_order_acquire);
        if (displayChangedNs != handledDisplayChangeNs_) {
            handledDisplayChangeNs_ = displayChangedNs;
            controller_.release();   // a finger that went down before the screen turned may have been lost with it
            sendOutput(controller_.step(nowNs, *tracker_, *profile_, PlayerInput()));
        }
        if (nowNs - std::max(mergingSinceNs_, displayChangedNs) < kSettleNs) {
            keepHeartbeat(nowNs, kHeartbeatNs);
            return;
        }
        const PlayerInput input = readPlayer(nowNs);
        const AimOutput output = controller_.step(nowNs, *tracker_, *profile_, input);
        sendOutput(output);
        logDecision(output, input);
        repeatFireUp(nowNs);
        reportLearnedRecoil(nowNs);
#ifdef AIMBUDDY_DEBUG_HOOKS
        recordTrace(nowNs);
#endif
        keepHeartbeat(nowNs, kHeartbeatNs);
    } else {
        if (wasMerging_) {
            // The helper gave the screen back (heartbeat, volume keys, ...): the finger is gone with it.
            forgetFinger(nowNs);
            wasMerging_ = false;
        }
        if (state == touch::protocol::State::kReleased) {
            const bool refused = link_->reason() == touch::protocol::Reason::kGrabFailed;
            if (nowNs - lastEngageNs_ >= (refused ? kEngageRetryAfterRefusalNs : kEngageRetryNs)) {
                link_->engage();
                lastEngageNs_ = nowNs;
            }
        }
        keepHeartbeat(nowNs, state == touch::protocol::State::kWaitingForFingers ? kHeartbeatNs : kIdleHeartbeatNs);
    }
    logChanges(state);
    fingerDown_.store(controller_.isTouching(), std::memory_order_relaxed);
    lockedTrack_.store(controller_.lockedTrackId(), std::memory_order_relaxed);
}

/**
 * Puts one carried-out step on the session log's record of decisions. The logger keeps a line
 * only when the decision changes something (target, action, scope, fire finger), so the record
 * reads as the story of a lock rather than one line per control step.
 */
void AimLoop::logDecision(const AimOutput& output, const PlayerInput& input) {
    const AimTelemetry& seen = controller_.telemetry();
    AimDecision decision;
    decision.targetId = seen.targetId;
    decision.errorX = seen.errorX;
    decision.errorY = seen.errorY;
    decision.scoped = motion_->isScoped();
    decision.steering = input.steering;
    decision.playerFiring = input.firing;
    decision.action = output.action;
    decision.fingerX = seen.fingerX;
    decision.fingerY = seen.fingerY;
    decision.trigger = output.trigger;
    char line[192];
    if (decisionLog_.record(decision, line, sizeof(line))) {
        note("%s", line);
    }
}

/** Writes a log line when the helper changes state or the assist finger goes down or up. */
void AimLoop::logChanges(touch::protocol::State state) {
    if (state != loggedState_) {
        LOGI("Touch helper state %d -> %d (reason %d)", static_cast<int>(loggedState_), static_cast<int>(state),
             static_cast<int>(link_->reason()));
        loggedState_ = state;
    }
    const int deadFingers = controller_.telemetry().deadFingers;
    if (deadFingers != loggedDeadFingers_) {
        LOGW("The game is not answering the assist finger (%d times; it moved %.0f px and the scene slid %.0f px): lifting it to try again",
             deadFingers, controller_.telemetry().deadFingerPx, controller_.telemetry().deadSlidePx);
        loggedDeadFingers_ = deadFingers;
    }
    const bool touching = controller_.isTouching();
    if (touching != loggedTouching_) {
        LOGI("Assist finger %s (target %d)", touching ? "down" : "up", controller_.lockedTrackId());
        loggedTouching_ = touching;
    }
}

void AimLoop::forgetFinger(int64_t nowNs) {
    lookWatch_.reset();
    controller_.release();
    (void)controller_.step(nowNs, *tracker_, *profile_, PlayerInput());   // the lift has nowhere to go; this clears the state
    // The step above lifts the fire finger in the controller, but its output is discarded, so lift it here too.
    if (fireDown_.load(std::memory_order_relaxed)) {
        liftFire(nowNs);
    }
}

/// Lifts the trigger bot's fire finger. The link drops a request it cannot send at once, and a lost
/// lift would leave the finger on the fire button: the game keeps firing, and the fire button, which
/// also turns the camera, stays held by a finger that never moves — the screen seems to freeze. So
/// the lift is sent again a few times over the next moments (a lift of a finger already up does
/// nothing on the helper's side), and until it has gone out at least once.
void AimLoop::liftFire(int64_t nowNs) {
    const bool sent = link_->fireUp();
    if (fireDown_.load(std::memory_order_relaxed) && fireDownSinceNs_ > 0) {
        const float heldS = static_cast<float>(nowNs - fireDownSinceNs_) * 1e-9f;
        if (heldS >= kLongFireHoldS) {
            note("Fire finger: held %.1f s", heldS);
        }
    }
    fireDown_.store(false, std::memory_order_relaxed);
    fireDownSinceNs_ = 0;
    fireUpRepeats_ = sent ? kFireUpRepeats : kFireUpRepeats + 1;
    nextFireUpRepeatNs_ = nowNs + kFireUpRepeatGapNs;
}

/// Sends the owed repeats of a fire lift (see liftFire), one every few tens of milliseconds.
void AimLoop::repeatFireUp(int64_t nowNs) {
    if (fireUpRepeats_ <= 0 || fireDown_.load(std::memory_order_relaxed) || nowNs < nextFireUpRepeatNs_) {
        return;
    }
    if (link_->fireUp()) {
        --fireUpRepeats_;
    } else if (!loggedLostFireUp_) {
        note("Fire finger: a lift could not be sent at once; sending it again");
        loggedLostFireUp_ = true;
    }
    nextFireUpRepeatNs_ = nowNs + kFireUpRepeatGapNs;
}

void AimLoop::standDown(int64_t nowNs) {
    if (!wasActive_) {
        if (link_->isConnected()) {
            keepHeartbeat(nowNs, kIdleHeartbeatNs);   // a helper that hears nothing for a few seconds shuts itself down
        }
        return;
    }
    if (link_->isConnected()) {
        if (controller_.isTouching()) {
            link_->aimUp();
        }
        if (fireDown_.load(std::memory_order_relaxed)) {
            liftFire(nowNs);
        }
        link_->release();
    }
    forgetFinger(nowNs);
    wasActive_ = false;
    wasMerging_ = false;
    fingerDown_.store(false, std::memory_order_relaxed);
    fireDown_.store(false, std::memory_order_relaxed);
    lockedTrack_.store(-1, std::memory_order_relaxed);
}

#ifdef AIMBUDDY_DEBUG_HOOKS
void AimLoop::startTrace() {
    std::lock_guard<std::mutex> lock(traceMutex_);
    trace_.clear();
    trace_.reserve(kTraceReserve);
    tracing_.store(true, std::memory_order_release);
}

void AimLoop::recordTrace(int64_t nowNs) {
    if (!tracing_.load(std::memory_order_acquire)) {
        return;
    }
    TraceRow row;
    row.timeNs = nowNs;
    row.aim = controller_.telemetry();
    row.response = motion_->response();
    row.confidence = motion_->confidence();
    std::lock_guard<std::mutex> lock(traceMutex_);
    trace_.push_back(row);
}

bool AimLoop::writeTrace(const std::string& path) {
    tracing_.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lock(traceMutex_);
    FILE* file = std::fopen(path.c_str(), "w");
    if (file == nullptr) {
        return false;
    }
    std::fprintf(file, "t_ns,target,err_x,err_y,deadzone,moving,stability,finger_x,finger_y,touching,gain_x,gain_y,delay_ms,confidence\n");
    for (const TraceRow& row : trace_) {
        std::fprintf(file, "%lld,%d,%.2f,%.2f,%.2f,%.3f,%.3f,%.1f,%.1f,%d,%.3f,%.3f,%.1f,%.3f\n",
                     static_cast<long long>(row.timeNs), row.aim.targetId, row.aim.errorX, row.aim.errorY, row.aim.deadzone,
                     row.aim.movingShare, row.aim.stability, row.aim.fingerX, row.aim.fingerY, row.aim.touching ? 1 : 0,
                     row.response.gainX, row.response.gainY, row.response.delayS * 1000.0f, row.confidence);
    }
    std::fclose(file);
    trace_.clear();
    return true;
}
#endif

}  // namespace aimbuddy
