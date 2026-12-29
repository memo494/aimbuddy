# Settings guide

Every setting AimBuddy has, what it does, and what to try when something is off. Most settings are on the Settings screen of the app and in the in-game menu, which opens from the round button over the game (or from the notification's Menu button), and a change in either shows in both. A few are in one place only: the touch area's visibility and opacity are in the in-game menu, and Touch access, Prioritize my swipes, Calibrate automatically, Appearance, Accent color and the update settings are in the app. A change takes effect at once.

Where the settings are kept, and the limits each value is held to, are in `app/src/main/cpp/settings/settings.h` and `settings_store.cpp`.

## The in-game menu

The round button over the game opens it. Visuals, Aim assist and Info are tabs at the top, and they stay in view while the page under them scrolls. Drag a finger up or down on a page to scroll it; a finger that moves sideways drags a slider instead. Close and Stop AimBuddy are at the bottom of every page. A tap outside the menu closes it, and holding the button for two seconds stops AimBuddy.

## Modes

At the top of Settings, one tap sets several settings at once. Balanced is the defaults. Fastest lock lowers the confidence to 35%, widens the detection area to 300 px and the aim reach to 300 px, raises the aim strength to 80% and switches the performance readout on: locks come faster, at the cost of more false boxes. Battery saver raises the confidence to 65%, narrows the detection area to 150 px and the aim reach to 150 px, and lowers the aim strength to 50%: fewer detections, less work for the phone. A mode only sets values you could already set by hand, and changing any of them by hand afterwards leaves no mode selected.

## Overlay

| Setting | Default | What it does |
|---------|---------|--------------|
| Box color | Red | The color of the corner marks around each target. Ten colors. |
| Line thickness | 2 px | 1 to 6 px. Thicker lines are easier to see, and change what the detector sees a little more. |
| Confidence labels | On | The detector's confidence next to each box. |
| Aim point | On | A marker where the assist aims. |
| Detection area outline | On | A blue square around the area the detector looks at, so you can see what it can see. It is drawn just outside that area, so it is never part of the picture the detector reads. |
| Aim reach circle | On | A red circle around the crosshair, as far as the assist reaches. It is dimmer while the assist is off. |
| Line to nearest target | Off | A line from the crosshair to the nearest target. |
| Target count | Off | How many targets are in view, at the top of the screen. |
| Performance readout | Off | Top right: how many detections finish each second, how old the picture is when its targets are ready, and whether the CPU or the GPU runs the model. Use it to judge whether a setting is too heavy for the phone. |

Targets are marked with corners a little way off the target, not a full box. The overlay is part of the picture the detector reads, and a full box close to a target made the model's confidence in it jump two to three times as much as the corners do.

The two outlines are drawn while you play when their switches are on, and always while the menu or the touch area editor is open, so that the sliders that set them have something to show. The crosshair guide for setting up is drawn only while the menu or the touch area editor is open. In streamer mode nothing is drawn over the game, so neither outline shows.

## Detection

| Setting | Default | What it does |
|---------|---------|--------------|
| Detection confidence | 50% | The lowest score that starts a target, 10% to 95%. Lower finds more targets and more false ones. |
| Detection area | 200 px | The radius around the crosshair that the detector looks at, 100 to 650 px. A smaller area makes targets look larger to the detector, so far ones are easier to find; targets outside it are not seen. The square it makes is never smaller than the model's input or larger than 1.75 times it, so the ends of the slider can look alike. |
| Find targets with | Model | What finds the targets: the detection model, or Colour (experimental), which needs no model and looks for one colour, such as the outline some games draw round enemies. Taken when you press Start. |
| Learn colour | | With Colour chosen, in the in-game menu only. The menu closes and a bar asks you to tap the colour inside the blue square. AimBuddy takes the most vivid colour round the tap; a dull spot says so and keeps the colour it had. Not offered in streamer mode. |
| Colour tolerance | 14 deg | How far either side of the learned hue still counts, 4 to 40 degrees. Raise it if the outline's shade changes with the light, lower it if the scenery is picked up. |
| Smallest target | 40 px | Patches of the colour shorter than this, in screen pixels, are not targets, 10 to 300 px. |

Colour detection finds patches of the learned colour inside the blue square, joins the head and the body of one player, and keeps the patches that are shaped like a person. It cannot tell an enemy's outline from the same colour anywhere else, so a colour that is also in the scenery or on the game's buttons gives false targets: learn a colour the game uses for nothing but enemies. While it is on, the overlay turns its own marks away from that colour, and the performance readout says Colour instead of CPU or GPU.

## Aim assist

The assist starts off every time AimBuddy runs, because it moves the aim by itself. Switch it on from the Aim tab of the in-game menu once you are in the game.

| Setting | Default | What it does |
|---------|---------|--------------|
| Aim at | Head | Which part of a target to steer towards: head, chest or centre. When the model detects heads, a head is aimed at exactly. Otherwise the point is worked out from the shape of the visible box: near the top for a figure seen head to foot, nearer the middle for one that is partly hidden. |
| Strength | 60% | How quickly the aim closes on a target. Higher closes faster and can overshoot; lower is calmer. |
| Prioritize my swipes | On | In the app's Settings. A swipe starting on the same half of the screen as the touch area pauses aiming and automatic fire until the motion settles. A resting thumb or a joystick drag starting on the other half leaves the assist active. Turn this off to keep some assistance during swipes. |
| Reach | 220 px | Targets farther than this from the crosshair are left alone. |
| Target pick | Crosshair | Which target to take when there are several: the one nearest the crosshair, the biggest, or the one the detector is surest of. The assist keeps the target it has until a better one is clearly better, so it does not hop between two that are almost equally good. |
| Once on target | Keep following | What the assist does when the crosshair is on a target. Keep following stays with it: it follows the target as it moves and brings the crosshair back if it drifts off. One correction lifts the finger after the crosshair has stayed on the target for a moment and leaves the aiming to you; it makes another correction only for the next target, or for the same one after it left the reach and came back. |
| Switching targets | Balanced | How readily the assist moves to another target that has come closer to the crosshair. Sticky moves only to one less than 55% as far away, after 0.3 s. Balanced: 70% as far, after 0.15 s. Quick: 85% as far, after 0.06 s, which follows the crosshair from one player to the next almost at once. |

## Trigger bot

The trigger bot is a second finger that presses the game's fire button once the aim has stayed on a locked target. It only works while aim assist is on, it is off by default, and it starts off every time AimBuddy runs — switch it on from the Aim tab of the in-game menu once you are in the game. Auto-fire is the easiest feature for a game to notice: a finger that lands the instant the crosshair is on a target is easy to tell from a human's.

| Setting | Default | What it does |
|---------|---------|--------------|
| Fire automatically | Off | The trigger bot's own switch, inside the assist's. |
| Fire mode | Hold | How it fires. Hold keeps the button down while the aim is on the target. Bursts fire a fixed number of taps, then rest. Taps fire one tap at a time. |
| Hold on target before firing | 50 ms | How long the aim must have stayed on the target, without a break, before the fire finger goes down. |
| Grace before letting go | 100 ms | How long the fire holds after the aim leaves the target or the target is lost. Muzzle flash blinds the detector while firing, so a short grace keeps the fire from cutting out on every shot. |
| Longest hold | 2 s | Hold mode only: how long one hold may last before it lifts and rests. |
| Rest between holds and bursts | 500 ms | Hold and burst modes: how long to wait before the next hold or burst. |
| Taps in a burst | 3 | Burst mode only: how many taps make one burst. |
| Finger down per tap | 80 ms | Burst and tap modes: how long the fire finger stays down for one tap. |
| Time between taps | 300 ms | Burst and tap modes: the time between the starts of two taps. |
| Fire button across / down | 90% / 70% | Where the fire button is, as a share of the screen's width and height. Set it from the in-game menu: "Move the fire button on screen" lets you drag a marker onto the game's fire button, or tap the button to put the marker there at once. |

The trigger never fires at a target that is not yet confirmed, at a decoy, or while you are steering hard yourself. It lifts the fire finger at once when the assist is switched off, when the finger is lifted, or when the helper leaves. While it is firing, the performance readout (Settings, Overlay, "Performance readout") shows `FIRING` next to the detection rate.

## Game camera

How far the view turns for each pixel the assist's finger moves, and how long the game takes to react, differ a lot between games and sensitivity settings. AimBuddy measures both while you play.

Automatic calibration keeps hipfire separate from the scoped profiles. Existing scoped measurements stay in Shared. Each profile learns horizontal and vertical sensitivity and response delay independently. The scoped recoil setting still applies to all sights. The sensitivity here is measured in screen pixels per pixel of finger travel. PUBG Mobile's Camera and ADS percentages use different units. AimBuddy does not read those settings or control the game's gyroscope.

For a touch setup, place the touch area on the camera side, away from the joystick and buttons. Use the Aim tab's Scope section to mark the scope button and match Tap or Hold to the game. This helps with sights such as a red dot that are hard to recognise from the picture. With **Prioritize my swipes** on, the camera still tracks scene motion during a manual swipe but leaves those frames out of sensitivity calibration.

| Setting | Default | What it does |
|---------|---------|--------------|
| Scope profile | Shared | Select Shared, Red dot / Holo / Iron / Canted (one group), 2x, 3x, 4x, 6x or 8x. The selection chooses the calibration used through a sight. With recognition on, it selects which sight to teach. |
| Recognize learned sights | Off | Automatically use a learned profile after two confident matches. Ambiguous or unknown sights use Shared. A brief disagreement holds the previous match for one probe. |
| Calibrate automatically | On | Measure the game's answer to the assist's finger instead of trusting the two numbers below. What it found is saved and used as a first guess next time, never as a fact. |
| Camera sensitivity | 1.5 | The first guess for how far the scene slides per finger pixel. Used until the measurement is trustworthy, and always when calibration is off. |
| Response delay | 50 ms | The first guess for how long the game takes to react. |
| Invert vertical | Off | For a game that looks up when the finger moves down. |

If the aim overshoots or crawls with calibration on, give it a minute of aiming, because the first moves are small on purpose. If it still does, turn calibration off and set the two numbers by hand.

### Teach a sight

Use **Aim → Scope** in the in-game menu. The bundled examples cover 4x and 6x experimentally. Other profiles can be selected manually immediately. To teach automatic recognition for a sight, including a replacement for a bundled example, follow these steps.

1. Select the **Scope profile** for the optic. Leave aiming and automatic fire off during setup.
2. Press **Learn this sight**. The menu closes. With the overlay visible a countdown and result appear near the top left. Open the chosen sight within three seconds and keep looking through it for two more. Pan a little without firing. Use the same zoom you plan to use later.
3. Reopen **Aim → Scope** to check the result. A failed attempt keeps the previous template. Repeat with a clearer view if necessary.
4. Turn on **Recognize learned sights**. A successful identification selects that profile. Turning recognition off restores manual selection. **Forget this sight** clears its visual template only. The learned sensitivity remains.
5. Use Stop to save changes to the visual templates. The app keeps small contrast descriptors in private app storage. Force-closing before Stop can lose the latest changes.

The picture check samples up to eight times a second. The ring must appear or disappear in two consecutive probes to change the visual scope state. A press on the mapped scope button still registers directly. At that rate confirmation needs two probes, roughly 125 to 250 ms after a stable view begins, plus the time to apply the new setting. This is a timing estimate. Frame drops, zoom changes, leaning, darkness, overlays and similar housings can delay or prevent recognition. The app cannot determine a sight's name or sensitivity from a menu screenshot. A button in Tap mode can also stay out of sync if the game closes the sight itself.

## Touch

| Setting | Default | What it does |
|---------|---------|--------------|
| Touch access | Automatic | How AimBuddy reaches the touchscreen: Shizuku, root, or automatic, which prefers Shizuku. It is on a screen of its own, opened from the Touch access row on Home or from Settings, Touch, which also shows where Shizuku and root stand and has a test button. Taken when you press Start, so it is in the app and not in the in-game menu. See [Shizuku setup](ShizukuSetup.md). |
| Show touch area | On | Draws the touch area on the screen while the assist is on. In-game menu only. |
| Touch area opacity | 30% | How strongly the touch area is drawn, 10% to 100%. In-game menu only. |

The touch area is where the assist's finger rests. Move and resize it from the Aim tab of the in-game menu while AimBuddy is running, so that it is away from your own thumbs. The assist's finger never travels farther than the area's radius from its centre. The menu also resets the area to where it started.

## App

| Setting | Default | What it does |
|---------|---------|--------------|
| Language | English | English, Chinese or Russian, for the app and the in-game menu together. |
| Appearance | System | Follow the phone, or always dark or light. |
| Accent color | Blue | The color of buttons and highlights in the app. Ten colors. |
| Streamer mode | Off | Draws nothing over the game (no boxes, outlines, touch area, labels or readout), makes the floating button invisible, and keeps the menu out of screenshots and recordings. Aim assist keeps working. The button stays where it is: tap there to open the menu and hold to stop. The notification has a Menu button too. While the menu is open a recording shows a black panel where the menu is and the game everywhere else. The touch area and the detection colour cannot be set in streamer mode; turn it off for that. |

## About

The version, whether a newer one is available, and a switch for checking by itself when the app opens. There are also links to the source code and the license, and the list of open source notices. Export session log writes the session's `Pipeline:` lines to a file and offers it to share, so a slow or hot session can be looked at away from the phone. Reset all settings puts everything back to how it started and keeps the language.

## Where the settings live

One file, `settings.cfg`, in the app's private storage, with a `name=value` line per setting. Names the app does not know are ignored and missing ones keep their default, so a file from another version still loads. The assist's on/off switch is not saved.

## Tuning

1. Start with the defaults and use the performance readout. If detections per second are low, read [Performance](Performance.md) first: the detection area does not change how fast the detector runs.
2. Raise the confidence if boxes appear on things that are not enemies; lower it if enemies are missed.
3. Pick the target pick and aim point that suit the game, then set the strength to taste.
4. Leave calibration on. Turn it off only if the aim keeps missing after a minute of aiming.
