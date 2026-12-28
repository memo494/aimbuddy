# NEXT ROUND PLAN — General 4 (successor to General 3 v1)

**Design only — no pod, no spending, no training run, no downloads. Written 2026-12-03.**
**Status: awaits the user's launch approval (one approval: pod create + ~$8 spend).**

## 0. Verdict up front: what went wrong with v2, and why this round is different

General 3 v2 (scoped fine-tune from v1, 31 epochs) failed **all four automated gates vs v1**
and the user confirmed it in a real game ("V2 مش منيح كتير الاول احسن"). The numbers:

| Gate (781 ready test squares, 851 people) | v1 | v2 | Verdict |
|---|---|---|---|
| Gate 1 — clear recall @0.5 | 0.680 | 0.662 | FAIL (−1.8 pp) |
| Gate 2 — strafe blur recall | 0.566 | 0.541 | FAIL (−2.5 pp) |
| Gate 2 — radial blur recall | 0.616 | 0.611 | FAIL (−0.5 pp) |
| Gate 4 — self-as-enemy rate | 0.208 | 0.280 | FAIL (regressed) |
| Gate 5 — scoped recall (92 sq, 99 ppl) | 0.778 | 0.758 | FAIL (−2.0 pp) |
| Gate 3 — held-out clips, finds /76 | 62 | 69 | WIN (+7) — but self 1 vs 0, false 3 vs 2 |

Diagnosis (from `SCOPED-RUN-REPORT.md` + `results/gate3-v2/GATE3-V2-VERDICT.md`):

1. **The recipe was the problem, not the data.** A fine-tune from v1's weights
   (lr0 0.0007, 40 epochs) on a scoped-skewed mix drifted the weights: the model got
   more trigger-happy overall (73 boxes vs v1's 64 over the same 215 frames) — that is
   where the +7 Gate-3 finds came from — and it forgot the self class (Gate 4 regressed
   on BOTH measurements). Val mAP50 said v2 was better (0.772 vs 0.737) and it did not
   transfer to the shipped NCNN format on the test split. **Lesson: val mAP50 is never
   a publish criterion again; only the gates decide.**
2. **The scoped data was real but thin where it matters.** Real scoped frames were
   ~13% of v2's train (up from ~6% in v1) — but the model still never saw a person
   *through* scope lines often enough, and there is still **no 2x/3x/4x/6x combat
   footage** (8x dominates; 6x only in trimmed demos). The scoped subset it was built
   to fix (92 squares) was too small to measure a real win, and the gaps (0.5–2.5 pp)
   sit inside the test set's ~±1.5 pp noise.
3. **The outline-contamination question was never answered.** v1's video data was
   mostly broadcast-flagged (23 of 27 old videos — see §2; the audit said 22, the
   file shows 23). Broadcast bands are greyed out by `grey_out_broadcast`, but
   in-frame spectator outlines (X-ray outlines drawn on the player, centre-frame)
   are NOT removed and could teach a cue that does not exist in the user's game.

**This round is a different approach, not a bigger v2:** a **fresh retrain from COCO**
on a **first-person-only** dataset (broadcast excluded), with **scope-line augmentation**,
**General 3 as an extra teacher** (its knowledge moves into the labels, not the
weights), a **bigger test set** so small gaps are measurable, and a **bounded teammate
experiment** with a go/no-go gate. A full retrain IS the right move: the first-person
pool (~51k frames) is bigger than anything trained before, the failure mode is
understood (fine-tune drift), and the fresh-run cost fits the balance. The fallback
if the gates fail is to keep shipping v1 — not another fine-tune.

---

## 1. Base: FRESH from COCO yolo26n.pt

| Option | Verdict | Why |
|---|---|---|
| **Fresh from COCO `yolo26n.pt`** | ✅ **CHOSEN** | v1's own proven recipe (91 epochs, val 0.737). No v1 weight baggage, so no drift. v1's PUBG knowledge re-enters through the labels (General 3 as teacher, §3). Publishable — COCO base, no licensing caveat. |
| Fine-tune from v1 `best.pt` | ❌ Rejected | This IS the v2 recipe. It drifted (self-regression, trigger-happy) on a scoped-skewed mix. A "balanced-mix, lower-LR" variant is the same family and risks the same drift. Kept only as a fallback if the fresh run's gates fail (§6.4). |
| sunxds 0.8.3 base | ❌ Rejected | Run B stays **PRIVATE** (0.8.3 licensing unknown). Any model derived from it cannot be published. 0.8.3's role stays: second family voice in labelling + head-fill (§3). |

Model name: **General 4**, store id `aimbuddy-general-v4`, title "AimBuddy General 4".
Published alongside General 2 / General 3 v1; General 2 stays the default until the
user approves a switch (same pattern as PR #18).

## 2. Data mix

### 2.1 What is IN

**First-person videos only — 26 videos** (all `broadcast=False` in `scripts/sources.py`):

| Group | Videos | Sampled frames (est.) |
|---|---|---|
| Old first-person (4) | highlight19, drive-1-1535, drive-2-1613, yt-p4PYVVC9sM8 | ~7,300 |
| Scoped round (13 scoped + 3 squad-general) | 10 scoped @4 fps, 3 squad-as-scoped @4 fps, 3 squad-general @2 fps | ~33,700 |
| Batch 7 (4 scoped + 2 rush) | 1MBaMvdPnQI, 2V2XRvO6vmA, sbE8Up0l-Ko, -Iqg6zFjWdE @4 fps; ocIsP0yhEoc, PHFtaO8VRnQ @2 fps | ~21,100 |
| **Total first-person** | **26 videos** | **~62,000 sampled; ~51,000 after the near-duplicate skip** |

The 3 trims stay as they are: `yt-scope-ok1C4pKxu50-6x` (30 s, 6x demos, scoped
negatives only), `yt-squad-aUcD-HaW8Cg-cut` (revive window t=400–520 REMOVED — it
holds the only legible teammate marker; labelling it would teach teammate = enemy),
`yt-squad-FgGaJ6ciXcI-cut` (cut at t=426). The aUcD **raw** file is kept for the
teammate harvest (§2.5), never for training.

**Ready set (merged-pubg): reused unchanged** — 12,301 train + 1,545 val + 781 test
squares (PC sets included, as in v1/v2). The 781 test squares are the fixed primary
test set (§6).

### 2.2 What is OUT — broadcast exclusion (the outline answer)

**All 23 broadcast-flagged videos are excluded from training** (10 chunks
`chunk_000`–`chunk_009` + 13 highlights: highlight, highlight2, highlight4,
highlight5, highlight6, highlight8, highlight10, highlight11, highlight13,
highlight17, hightlight16, highlight9, highlight14). They are the outline-
contamination source: spectator X-ray outlines drawn on players, centre-frame,
which `grey_out_broadcast` does not remove.

Cost of the exclusion is small: the broadcast videos contribute only ~3–4k of the
~51k first-person frames' equivalent volume, and the remaining pool is still bigger
than v2's whole training set. This is a clean cut, not a filter: no new unvalidated
outline-detection heuristic is needed, and no outlined player can enter the labels.
(If a future round wants the broadcast volume back, it needs a validated
outline-frame detector first — out of scope here.)

*Note: the data audit said "22 of 27" broadcast; `sources.py` actually flags 23
of 27 True (10 chunks + 13 highlights). The file is the authority; the plan uses 23.*

### 2.3 Splits (video-level, in `sources.py`)

| Split | Videos | Frames (est.) |
|---|---|---|
| **train** | 22 first-person videos | ~45,400 |
| **val** | `yt-scope-WQ8sxLbiBLA` (quick-scopes, 206 s) + `yt-rush-PHFtaO8VRnQ` (rush + red-dot ADS, 1186 s) | ~3,200 (~6%) |
| **test (Gate 6, §6.2)** | `yt-scope-2V2XRvO6vmA` (sniper AWM, 18 scope moments) + `yt-rush-ocIsP0yhEoc` (rush + red-dot/holo ADS), sampled at **1.0 s** | ~2,440 → ~3,800 squares |

The old val videos (chunk_009, highlight9, highlight14) are broadcast and leave
with §2.2. The ready-set val (1,545) stays.

**Expected volumes:** ~70,400 video train squares + 12,301 ready = **~82,700 train
squares** (+15,000–18,000 scope-augmented copies, §2.4 → **~98,000–101,000 train
items**). Val ≈ 4,900 video + 1,545 ready ≈ 6,400 squares. Test: 781 ready + ~3,800
video (Gate 6).

### 2.4 Scope-line augmentation (the user's observation, made systematic)

The user was right: the detector is not trained on characters with scope lines /
a scope circle over them. Two sources fix that — real scoped frames AND synthetic
scope overlays:

- **Real scoped frames:** ~4,900 scoped frames across the 16 scoped videos
  (8x dominates; 6x only in trimmed demos; still no 2x/3x/4x/6x combat footage —
  the augmentation below is the only cover for those zooms). After the val/test
  designations (§2.3) ~4,500 remain in train → ~7,000 real scoped
  squares, ~8% of train.
- **Synthetic scope overlay (NEW script `scripts/augment_scope.py`, written and
  eye-checked locally BEFORE the pod run):** after `cut_squares.py`, take
  15,000–18,000 general train squares at random and draw a scope overlay on the
  image (labels unchanged — the person is still a person, now seen through the
  scope). Three modes, mixed evenly:
  1. **Ring + crosshair** — dark annulus (r 0.55–0.95 of the square, darkness
     0.35–0.65× interior) + 1–2 px crosshair lines (the 8x look).
  2. **Dark corners only** — circle larger than the frame, so only dark corners
     show (the prep log found 8/10 corner-flagged stills are true full-frame
     scope views with no visible ring).
  3. **Crosshair only** — thin lines, no ring (the red-dot / holo-ADS look, which
     has no ring to detect).
  Vary radius, darkness, line thickness and centre jitter per copy. The overlay
  must never cover more than the frame edges + thin lines — it must not hide the
  person. Eye-check 20 augmented squares before the run; if any person is
  unreadable through the overlay, thin the ring.
- **Resulting scoped-seeing share of train: ~22–25%** (real ~8% + augmented ~14–17%),
  up from v2's ~13% and v1's ~6%. The augmentation is what covers 2x/3x/4x/6x,
  where no real combat footage exists.

### 2.5 Teammate class — bounded experiment, honest fallback

The requirement stands (teammates must NEVER be aimed at), but the data is still
starved: **~16 clear boxes, one teammate (Capi), one scene, one video** (aUcD
revive window t=487–490). A class trained on that would memorise one outfit.
This round runs a **bounded experiment** to grow it, with a go/no-go gate. The
round's success does NOT depend on it.

1. **Real harvest (local, before the pod run):** NEW script
   `scripts/find_teammate_markers.py` — scan the squad videos at 1 fps
   (dNvZOmpEWWg, asXs9oT7oGU, aUcD raw incl. revive window, FgGa-cut, 7lzoj5De1CM,
   77b_D3R8XpI, batch-7 rush ×2; ~8,200 frames) for candidate frames: a
   teacher-detected head with a saturated disc-coloured blob (green/yellow/orange/
   blue — the user's map: 1 yellow, 2 orange, 3 blue, 4 green) directly above it.
   Eye-check every candidate. Target: ≥300 distinct teammate boxes across ≥3
   scenes. Honest expectation: the yield will probably be 30–150 — still short.
   The harvest decides nothing by itself; it feeds step 2.
2. **Synthetic marker augmentation:** for a fraction of train squares containing a
   head, paste a small coloured disc (yellow/orange/blue/green, per the user's map)
   with a white digit 1–4 above the head and label that person class 3
   (teammate). The disc is 8–11 px at 256 px input, matching the measured real
   marker. This is the volume bridge to a trainable class.
3. **Go/no-go gate (before training, on real data only):** the 4th class is kept
   ONLY if, on the 44-frame real validation set
   (`datasets/teammates/validation/`) + the 16 real aUcD positives, a model
   trained WITH the class fires "teammate" on ≥12/16 real markers with ≤5% false
   teammate fires on enemy boxes. That check happens after a short probe train
   (or, cheaper: after the main train, the class is dropped from the exported
   model if it fails — the export step can already drop a class). **If the gate
   fails → ship 3 classes (body/head/self), exactly as v1/v2.**
4. **Fallback (already shipped, unchanged):** the PR #19 runtime colour-disc check
   stays the teammate protection in the app. The aUcD revive window stays
   EXCLUDED from training either way, so the model is never taught that a
   green-marked teammate is an enemy.

## 3. Teachers

| Teacher | Role this round | Notes |
|---|---|---|
| sunxds 0.8.1 | Primary (unchanged) | Best in the 100-frame pre-test (84/100 frames). |
| sunxds 0.8.3 | Second family voice via `--sunxds2` (unchanged) | Folds into the sunxds voice (best of the two) — one lineage, ONE vote. Its heads are the most numerous; also the head-fill source. NOT a fine-tune base (Run B stays private). |
| COCO yolo11x | People voice (unchanged) | Downloaded on the pod (curl), as in v1/v2. |
| fvossel, vombit | Shooter voices (unchanged) | Any two of the three shooter models ≥0.45 = a player. |
| keremberke | Shooter voice, floor **0.60** (unchanged) | `KEREMBERKE_MIN = 0.60` — below that its boxes are flood noise (shop icons, specks). Its high-conf boxes are mostly the own character, which the self rule needs. |
| **General 3 v1 (`best.pt`)** | **NEW — 6th teacher** | The user approved it as an EXTRA teacher/vote, not a replacement. It has the **self class** and PUBG-specific knowledge the big teachers lack. Its body/head scores enter the vote; its **self score populates `own_votes`** — the first time fusion has a real self vote (currently always 0; the self rule in `cut_squares.py` is look-based only). |

**Fusion changes (small, in `fusion.py` + `label_frames.py`):**
- Add `"general3"` to `TEACHERS` / `CLASS_MAP` (body 0, head 1, self 2 → `own_votes`).
- Vote: General 3 counts as a trained-model voice — body ≥0.45 corroborates another
  teacher at its bar; head ≥0.25 corroborates a head. It does NOT vote alone
  (same discipline as the other teachers: no single model decides a player,
  except sunxds at 0.25).
- `people_in`: General 3's self boxes set `own_votes` on the person they overlap.
  `cut_squares.py` already reads `person.own_votes` in the own-place rule — no
  change needed there.
- **Pre-check (local, free, BEFORE the pod run):** re-run `teacher_check.py` on
  the same 100 frames with General 3 added (CPU, this machine). If its self class
  fires wrongly (e.g. on enemies), drop its self vote but keep body/head. If it
  finds <30% of real players, drop it entirely. The fusion.py docstring's Dec-1
  note ("0.8.3 is NOT kept as a voting second voice") is stale — both v1 and v2
  actually ran with `--sunxds2`; fix the docstring in the launch prep.

**Fusion thresholds: all existing bars unchanged** (sunxds alone 0.25, any two
shooters 0.45, shooter+COCO 0.40/0.35, sunxds-with-help 0.12, keremberke floor
0.60, heads ≥0.25). Only General 3's bars are new (body 0.45, head 0.25,
self 0.45).

## 4. Input size: train 320, ship 256 (unchanged)

- **Train at 320 px** (`train.py` `imgsz=320`, as in v1/v2). Heads are the weak
  class (v1: 0.563 vs body 0.831) and need the detail at train time.
- **Ship NCNN at 256 px** (as in v1/v2). The app runs ~20 ms at 256 px; the
  session-log delay budget (44–48 ms total with 20–30 ms inference) has no room
  for a bigger ship size.
- **256 vs 320 ship:** 320²/256² = 1.56× the pixels → ~31 ms inference, ~55–60 ms
  total delay. That needs an **on-phone A/B measurement** (the sim bench cannot
  measure phone inference) and is NOT this round. The 320-px NCNN export may be
  built as a test artifact alongside the 256 one, but it is not the shipped model.
- **Model size stays YOLO26n (nano).** A bigger model (YOLO26m) would break the
  ~20 ms budget; the 99% plan's "bigger model" lever needs the phone-speed check
  first, which this round does not do.

## 5. Training config

Fresh run, v1's recipe, on the §2 mix:

```
python3 train.py --base yolo26n.pt --data <data.yaml> --epochs 100 --batch 64 \
  --lr0 0.0014 --patience 20 --name universal-gen4
# (train.py defaults: AdamW, cos_lr, imgsz 320, mosaic 0.5, close_mosaic 10,
#  scale 0.3, translate 0.1, fliplr 0.5, seed 20261030)
```

- **Epochs 100 max, patience 20** (v1 stopped at 91). Early stopping on **val
  mAP50 only** — it picks the checkpoint, it never decides publishing (§6).
- **Why this differs from the failed v2 recipe:** v2 was a fine-tune (lr0 0.0007,
  40 epochs, patience 10) from v1's weights on a scoped-skewed mix. This is a
  fresh run at the full rate on a balanced mix (scoped-seeing ~21–23%, general
  the rest), so there is no v1 weight to drift and no skewed distribution to
  chase. The dataset is also bigger than v1's (30k → ~100k train items).

## 6. Judging — the gates, and a bigger test set

**The v2 lesson on measurement:** the 781-square test set has ~±1.5 pp noise, and
v2's gaps (0.5–2.5 pp) sat inside it. This round judges on THREE independent sets,
and the publish rule is stricter than v2's.

### 6.1 Primary: the same 781 ready test squares (comparable to v1/v2)

Scored with `score_pubg_test.py` (NCNN 256 px, conf 0.5), v1 re-scored on the
same run for apples-to-apples. Targets vs v1:

| Gate | v1 | PASS this round |
|---|---|---|
| Gate 1 — clear recall @0.5 | 0.680 | **≥0.700** |
| Gate 2 — strafe blur recall | 0.566 | ≥0.556 (no regression beyond −1 pp) |
| Gate 2 — radial blur recall | 0.616 | ≥0.606 |
| Gate 4 — self-as-enemy rate | 0.208 | **≤0.208** (no regression; lower is better) |
| Gate 5 — scoped clean recall (92 sq) | 0.778 | **≥0.800** (must actually improve — the thing v2 failed) |

### 6.2 NEW Gate 6: video test set (~3,800 squares, 2 held-out videos)

`cut_squares.py` gains a `test` split for the two §2.3 test videos, emitting the
same `images/test` + `labels/test` layout `score_pubg_test.py` expects. Both v1
and General 4 are scored on it (v1's NCNN export exists locally; re-scoring is
free). PASS: **General 4 beats v1 on Gate-6 clear recall by ≥2 pp AND on Gate-6
scoped recall by ≥2 pp, with Gate-6 self rate ≤ v1's.** This is the set that
resolves the small gaps the 781-square set cannot.

### 6.3 Gate 3: the user's held-out clips (unchanged)

Same 215 frames, every 2 s, centre crop, eye-count (`scripts/gate3_v2.py`
pattern, new script for v4). PASS: **finds ≥62 (v1), false boxes ≤2, self-as-enemy
= 0.** The 3 clips are NEVER on the pod and NEVER in any step before judging.

### 6.4 Publish rule

**ALL of Gates 1, 2, 4, 5, 6 and 3 must pass vs v1. Any single fail → NO PUBLISH,**
same rule as v1/v2. Val mAP50 is not a publish criterion. If the fresh run fails,
the fallback is: keep shipping v1, and consider the v1-init low-LR fine-tune on
the same §2 mix as a second attempt — with the same gates, and with the v2 drift
failure explicitly watched (Gate 4 first).

## 7. Cost, time, launch steps

### 7.1 Estimate (RTX 4090 Secure, $0.89/hr; balance **$17.06**)

| Step | Time | Basis |
|---|---|---|
| Pod setup + transfer (reuse Drive tars + new batch-7 tar) | ~0.5 h | v2 run |
| Labelling (~51k frames, 6 teachers) | ~3.0 h | v2: 38,877 frames ≈ 2 h (~19.4k/h); +6th teacher ≈ +10% |
| Prep merged + cut squares + scope augmentation + merge | ~1.0 h | v2: prep 12 min, cut 20 min, merge ~40 min (with the §7.3 fix) |
| Training, fresh, ≤100 epochs (~100k items) | ~3.0 h | v2: 72.7k squares, 31 ep ≈ 0.7 h (1.35 min/ep); 100k ≈ 1.85 min/ep; early stop ~70–90 ep |
| Export NCNN 256 (+320 test artifact) + automated gates | ~1.0 h | v2 run |
| Gate 3 eye-count (local, after download) + download + buffer | ~0.5 h | v2 run |
| **Total** | **~9.0 h** | **≈ $8.00 (range $7–9)** |

**Leaves ~$8–10 of the $17.06 balance as margin.** Inside the balance with room
for a second attempt if the first train fails early (a re-train from a checkpoint
is ~3 h ≈ $2.70). Hard cap stays $20 total spend for the round; anything above
needs the user's approval first.

### 7.2 Pre-launch work (local, no pod, no spend)

1. `merge_datasets.py`: fix the O(n²) orphan check (precomputed stem set, O(n)) —
   it hung 20+ min in the v2 run. Verify with a small local run.
2. `scripts/augment_scope.py`: write per §2.4; eye-check 20 augmented squares.
3. `scripts/find_teammate_markers.py`: write per §2.5; run over the squad videos;
   eye-check candidates; decide the 4th-class arm.
4. `teacher_check.py`: re-run on the 100 frames with General 3 added (CPU, free);
   decide its self vote (§3).
5. `fusion.py` / `label_frames.py`: add the General 3 teacher; fix the stale
   sunxds2 docstring; `py_compile` + `test_fusion.py` pass.
6. `cut_squares.py`: add the `test` split (§6.2); `test_scoped.py` still passes.
7. `sources.py`: apply §2.2 (drop the 23 broadcast videos) + §2.3 splits
   (val ×2, test ×2). Verify all 26 videos resolve to files on disk.
8. Rebuild the scripts tar + a new `batch7-videos.tar` (~530 MB, the 6 accepted
   batch-7 videos); upload both to the Drive transfer folder; update
   `transfer/MD5SUMS.txt`. Reuse: `scoped-teachers.tar` (5 teachers + General 3
   best.pt), `gen3-merged.tar` (ready set), `scoped-videos.tar` parts (43 old
   videos). Note: the teachers tar already contains General 3 best.pt — no new
   teacher upload needed.
9. Write RUNBOOK Part III (General 4) from this plan.

### 7.3 Launch steps (for the parent, after the user's ONE approval)

1. **User approval (one card):** create the pod + spend ~$8 of the $17.06 balance.
   (History: the pod-setup scripts were flagged twice by an execution-risk check
   in the v2 run; the user approved continuing in plain words twice. If the flag
   fires again, stop and ask the user in plain words — do not retry silently.)
2. Create pod: RTX 4090 Secure, $0.89/hr, name `aimbuddy-gen4` (new
   `scripts/pod-body-gen4.json`, same spec as `pod-body-scoped.json`).
3. Setup (pod-setup scripts, same as Part II) + transfer: download the Drive tars
   (teachers, scripts-gen4, videos parts, merged, batch7), verify every md5,
   extract; HF download of the 31 PUBG videos + curl yolo11x.pt (as in v2).
4. `prep_merged.py` (ready set) → `label_frames.py` (all 26 first-person videos
   + PC head-fill, with `--sunxds2` and General 3) → `cut_squares.py` (train/val/
   test splits + scope augmentation) → `merge_datasets.py` (fixed) → `data.yaml`.
5. `train.py` fresh (§5) → export NCNN 256 (+320 test artifact) → automated
   gates (§6.1 + §6.2) on the pod.
6. Download best.pt + NCNN + scores; **terminate the pod**; Gate 3 eye-count
   locally (§6.3); publish decision by §6.4 (new store entry `aimbuddy-general-v4`,
   PR by Muse — the user's call, as with PR #18).

## 8. Risks (stated honestly)

- **The fresh run could still underperform v1** (new mix, new teacher, new
  augmentation — three changes at once). Mitigation: the gates catch it before
  anything ships; v1 keeps shipping; the fallback is §6.4.
- **The 4th teammate class will probably fail its gate** (real harvest likely
  short of 300 boxes). That is fine — it is a bounded experiment, and the PR #19
  runtime check is the shipped protection either way.
- **Scope-line augmentation could teach the wrong thing** (e.g. the model learns
  "ring = person here" rather than "person through a ring"). Mitigation: the
  overlay is thin lines + edge darkening only, the person stays fully visible,
  and Gate 6's real scoped frames are the check — if Gate 6 scoped does not
  improve, the augmentation goes.
- **Pod availability was LOW** at several regions in the v2 run; creation may need
  a region retry (US-IL-1 worked last time).
- **The execution-risk flag** stopped the v2 run twice; the launch needs the user's
  plain-words go-ahead if it fires again.
- **Still no 2x/3x/4x/6x combat footage.** The augmentation is the only cover for
  those zooms. If the user or a future gathering round finds real 2x/3x/4x/6x
  footage, it goes straight into the next round's train set.
