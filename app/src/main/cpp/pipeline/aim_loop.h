#ifndef AIMBUDDY_PIPELINE_AIM_LOOP_H
#define AIMBUDDY_PIPELINE_AIM_LOOP_H

#include <atomic>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../core/aim_controller.h"
#include "../core/aim_decision_log.h"
#include "../core/scope_button.h"
#include "../core/camera_motion.h"
#include "../core/look_watch.h"
#include "../core/model_profile.h"
#include "../core/tracker.h"
#include "../touch/touch_link.h"

namespace aimbuddy {

/// What the app wants from the assist at this moment.
struct AimLoopConfig {
    bool enabled = false;          ///< The player's switch for the assist.
    AimSettings aim;
    CameraResponse cameraGuess;    ///< How the camera is believed to answer the finger until it has been measured.
    bool learnCamera = true;       ///< Measure the camera's answer instead of trusting the guess.
    bool hasLearned = false;       ///< An earlier run measured the camera: the two fields below say what it found.
    CameraResponse learned;
    float learnedConfidence = 0.0f;
    bool hasLearnedScoped = false;   ///< An earlier run measured the camera while scoped: the two fields below.
    CameraResponse learnedScoped;
    float learnedScopedConfidence = 0.0f;
    bool scopeButtonSet = false;   ///< The player placed the game's scope button: their presses say when they are scoped.
    float scopeX = 0.0f;           ///< Its centre, display pixels.
    float scopeY = 0.0f;
    int scopeMode = 0;             ///< ScopeButton::Mode: 0 tap to open and close, 1 hold.
};

/**
 * Runs the aim controller at a steady rate and carries out what it decides through the touch helper.
 *
 * Each step it reads the targets from the tracker, lets the controller decide how to move the
 * extra finger, and sends that to the helper. It also looks after the connection's manners:
 * asking the helper to take the touchscreen over when the assist is switched on, giving it back
 * when the assist is switched off or anything goes wrong, and keeping the heartbeat going, which
 * the helper requires before it lets an extra finger stay on the screen.
 *
 * It does nothing at all while the assist is off or the helper is not connected.
 */
class AimLoop {
public:
    /// Asked for the current wishes a few times a second; must be cheap and safe to call from this loop's thread.
    using ConfigSource = std::function<AimLoopConfig()>;

    /// Told now and then what the camera's answer to the finger turned out to be, for the hipfire
    /// state and the scoped one, so both can be kept for next time. A state that was never measured
    /// reports a confidence of zero and must not be kept.
    using LearnedSink = std::function<void(const CameraResponse& hipfire, float hipfireConfidence,
                                           const CameraResponse& scoped, float scopedConfidence)>;

    /// What the loop is doing, for the app to show.
    struct Stats {
        bool helperConnected = false;
        touch::protocol::State helperState = touch::protocol::State::kStopped;
        touch::protocol::Reason helperReason = touch::protocol::Reason::kNone;
        bool fingerDown = false;
        bool firing = false;   ///< The trigger bot's fire finger is down.
        int lockedTrack = -1;
    };

    AimLoop(Tracker* tracker, const ModelProfile* profile, touch::TouchLink* link, CameraMotion* motion);
    ~AimLoop() { stop(); }
    AimLoop(const AimLoop&) = delete;
    AimLoop& operator=(const AimLoop&) = delete;

    /// Sets where the loop reads the player's wishes from. Call while stopped.
    void setConfigSource(ConfigSource source) { source_ = std::move(source); }

    /// Sets where the measured camera response is reported. Call while stopped.
    void setLearnedSink(LearnedSink sink) { learnedSink_ = std::move(sink); }
    /// Told the recoil rates (hipfire, scoped; px/s) whenever recoil learning changed one.
    using RecoilSink = std::function<void(float hipfirePxS, float scopedPxS)>;
    void setRecoilSink(RecoilSink sink) { recoilSink_ = std::move(sink); }
    /// Where lines for the exportable session log go (scope, recoil and fire-finger events).
    using SessionNote = std::function<void(const char* line)>;
    void setSessionNote(SessionNote note) { sessionNote_ = std::move(note); }

    /// Tells the loop the display's size in pixels and rotation (0 to 3, as Android numbers them). Thread safe.
    void setDisplay(int width, int height, int rotation);

    /// Starts the loop thread. Does nothing if it is running.
    void start();

    /// Stops the loop thread, lifts the extra finger and gives the touchscreen back. Safe to call when stopped.
    void stop();

    bool isRunning() const { return running_.load(std::memory_order_acquire); }
    Stats stats() const;

    /// True for a box that stays put on the screen however the camera turns (see AimController::isDecoy). Thread safe.
    bool isDecoy(const TrackView& view, int64_t nowNs) const { return controller_.isDecoy(view, nowNs); }

#ifdef AIMBUDDY_DEBUG_HOOKS
    /// Testing only: starts keeping a row for every step, with what the controller saw and did.
    void startTrace();

    /// Testing only: writes the rows kept since startTrace to `path` as CSV and stops keeping them.
    bool writeTrace(const std::string& path);
#endif

private:
    struct Display {
        int width = 0;
        int height = 0;
        int rotation = 0;
        uint32_t version = 0;   ///< Counts up with every change, so the loop knows to resend it.
    };

    void run();
    void refreshConfig(int64_t nowNs);
    void reportLearned(int64_t nowNs);
    void syncDisplayWithHelper();
    void stepWhileActive(int64_t nowNs);
    void logDecision(const AimOutput& output, const PlayerInput& input);
    void logChanges(touch::protocol::State state);
    void standDown(int64_t nowNs);
    void forgetFinger(int64_t nowNs);
    void sendOutput(const AimOutput& output);
    void keepHeartbeat(int64_t nowNs, int64_t maxSilenceNs);
    PlayerInput readPlayer(int64_t nowNs);
    void reportLearnedRecoil(int64_t nowNs);
    void liftFire(int64_t nowNs);
    void repeatFireUp(int64_t nowNs);
    void readScope(const touch::TouchLink::PlayerReport& report, int64_t nowNs);
    void sendScopeZone(const Display& display);
    Display currentDisplay() const;
#ifdef AIMBUDDY_DEBUG_HOOKS
    void recordTrace(int64_t nowNs);
#endif

    Tracker* tracker_;
    const ModelProfile* profile_;
    touch::TouchLink* link_;
    CameraMotion* motion_;
    ConfigSource source_;
    LearnedSink learnedSink_;
    RecoilSink recoilSink_;
    SessionNote sessionNote_;
    void note(const char* format, ...);

    AimController controller_;
    AimDecisionLogger decisionLog_;   ///< Keeps the session log's account of the controller's decisions.
    LookWatch lookWatch_;        ///< Tells from the helper's reports whether the player is steering the camera.
    AimLoopConfig config_;
    std::thread thread_;
    std::atomic<bool> running_{false};

    mutable std::mutex displayMutex_;
    Display display_;

    // State owned by the loop thread.
    int64_t lastConfigNs_ = 0;
    int64_t lastLearnedReportNs_ = 0;
    int64_t lastRecoilReportNs_ = 0;
    bool pendingRecoil_ = false;
    float pendingRecoilHipfire_ = 0.0f;
    float pendingRecoilScoped_ = 0.0f;
    int64_t lastEngageNs_ = 0;
    uint32_t configuredSession_ = 0;
    uint32_t configuredDisplayVersion_ = 0;
    float configuredFireX_ = -1.0f;   ///< The fire button the helper was last told about, display pixels.
    float configuredFireY_ = -1.0f;
    float configuredScopeX_ = -1.0f;  ///< The scope button the helper was last told about (-1: none).
    float configuredScopeY_ = -1.0f;
    ScopeButton scopeButton_;
    bool scopeFromButton_ = false;    ///< The loop is the one saying whether the player is scoped.
    bool loggedScoped_ = false;
    int64_t fireDownSinceNs_ = 0;      ///< When the fire finger went down (0: up).
    int fireUpRepeats_ = 0;            ///< Lifts of the fire finger still to send again.
    int64_t nextFireUpRepeatNs_ = 0;
    bool loggedLostFireUp_ = false;
    bool wasActive_ = false;    ///< The assist was working on the previous step, so there is something to undo.
    bool wasMerging_ = false;
    int64_t mergingSinceNs_ = 0;           ///< When the helper took the touchscreen over.
    int64_t handledDisplayChangeNs_ = 0;   ///< The display change the loop has acted on.
    touch::protocol::State loggedState_ = touch::protocol::State::kStarting;   ///< What the log last said about the helper...
    bool loggedTouching_ = false;                                              ///< ...and about the assist finger...
    int loggedDeadFingers_ = 0;                                                ///< ...and about fingers the game ignored...
    bool loggedSteering_ = false;                                              ///< ...and about the player steering the camera.

    std::atomic<int64_t> displayChangedNs_{0};   ///< When the display last changed shape (steady clock).
    std::atomic<bool> fingerDown_{false};
    std::atomic<bool> fireDown_{false};   ///< The fire finger is down on the helper's side.
    std::atomic<int> lockedTrack_{-1};

#ifdef AIMBUDDY_DEBUG_HOOKS
    /// One step of the controller as it was seen and done, with what was known of the camera at that moment.
    struct TraceRow {
        int64_t timeNs = 0;
        AimTelemetry aim;
        CameraResponse response;
        float confidence = 0.0f;
    };
    std::mutex traceMutex_;
    std::vector<TraceRow> trace_;
    std::atomic<bool> tracing_{false};
#endif
};

}  // namespace aimbuddy

#endif  // AIMBUDDY_PIPELINE_AIM_LOOP_H
