# Next training run — DESIGN ONLY (no run, no VM, no spend)

**Written:** 2026-12-28 · **Status:** proposal awaiting the lead's (Muse's) approval.
Nothing in this document has been launched. One approval from the lead starts
it; publishing its result would be a separate, later decision.
**Working name for the candidate:** General 5 candidate (v1-init fine-tune).

---

## 1. The conflict this design has to resolve

Two project documents point in different directions:

- **`NEXT-ROUND-PLAN.md` §0/§1 (2026-12-03, written before the Gen4 run)**
  rejected fine-tune-from-v1 as the Gen4 recipe. Its evidence was v2: a
  fine-tune from v1 (lr0 0.0007, 40 epochs) on a **scoped-skewed mix** drifted —
  self-as-enemy regressed 0.208 → 0.280, the model went trigger-happy, and all
  four automated gates failed vs v1. The plan chose a fresh from-COCO retrain
  instead, and kept the fine-tune only as the §6.4 fallback "if the fresh run
  fails".
- **`GEN4-VERDICT.md` §6.4 (2026-12-03, written after Gen4 failed)** names
  exactly that fallback as "now the more promising next attempt": a **v1-init
  low-LR fine-tune on the same §2 mix**. Its diagnosis: the fresh retrain's
  failure mode — self regression (Gate 4: 0.264 vs v1's 0.208) and scoped
  regression (Gate 5: 0.717 vs 0.778) despite scope augmentation — suggests
  the from-COCO route *lost v1's hard-won self/scoped knowledge*; a fine-tune
  starts from that knowledge instead of re-deriving it.

**Reading them together, the conflict is narrower than it looks.** The plan
rejected a fine-tune as the *primary* recipe *on a scoped-skewed mix*; the
verdict proposes it as the *fallback* on the *balanced* Gen4 mix — which is
precisely the branch the plan's own §6.4 reserved for "the fresh run failed".
The fresh run has now failed (5 of 8 gates, NO PUBLISH). What survives from
the plan's objection is the **risk**, not the ban: fine-tunes from v1 can
drift, and Gate 4 is where the drift shows first. This design therefore takes
the verdict's recipe and spends most of its effort on the plan's warning:
drift guards that neither v2 nor Gen4 had.

## 2. Recommended recipe — v1-init low-LR fine-tune on the Gen4 mix, with drift guards

| Setting | Value | Why |
|---|---|---|
| Init | `results/aimbuddy-general-v3/best.pt` (General 3 v1, the shipped model) | Starts from v1's self/scoped knowledge (verdict §6.4 diagnosis) |
| Data | The Gen4 §2 mix, unchanged (§3 below) | Balanced (~22–25% scoped-seeing), not v2's scoped-skewed mix — the plan's core objection does not apply to this mix |
| lr0 | **0.0004** (cos, lrf 0.1) | Below v2's 0.0007 — v2's rate is the one measured to drift |
| Epochs / patience | ≤40 epochs, patience 10 | v2's horizon, at the lower rate |
| Train size / batch / seed | imgsz 320, batch 64, seed 20261030, `train.py` defaults otherwise | Same harness as v1/v2/Gen4, so results stay comparable |
| Checkpointing | Save every 5 epochs from epoch 10 | Feeds the gate screen below |
| **Checkpoint gate screen (NEW)** | Every saved checkpoint is scored on ready-set Gates 1, 4, 5. The publish candidate is a checkpoint that passes **all** gates (§4), chosen by best Gate 1 + Gate 5 margin — **not** the val-best checkpoint | v2 and Gen4 both proved val mAP50 picks the wrong checkpoint ("val mAP50 is never a publish criterion again" — plan §0). Screening turns drift from a verdict discovered after the run into a curve watched during it |
| **Gate 4 drift abort (NEW)** | If any screened checkpoint's Gate 4 exceeds **0.25**, stop the run early | v2 drifted to 0.280 and Gen4 landed at 0.264; 0.25 is the line past which no later checkpoint in either run recovered. Continuing past it burns budget on a dead candidate |

**Why not a second fresh retrain instead:** it just failed on the ready set
(Gates 1/4/5) while winning only on fresh video (Gate 6); repeating it with
tweaks costs ~3.7 h of GPU to re-derive knowledge v1 already has. **Why not
ship Gen4 for video-like cases:** the publish rule is all-gates or nothing,
and Gate 3's eye-count failed too (false 3 > 2, self 1 > 0). The fine-tune is
also the cheap option: ≤40 epochs ≈ ≤2 h GPU vs Gen4's 3.66 h.

**Exports (audit Option D, adopted):** export **both** NCNN 256 (the shipped
format) and the FP16 TFLite twin (the LiteRT GPU vehicle), and gate both. The
TFLite export pipeline and parity harness already exist
(`~/workspace/aimbuddy-tflite/`); a candidate that only exists as NCNN repeats
the General 3 publishing gap this programme just spent an audit closing.

## 3. Data

Unchanged from the Gen4 round (`NEXT-ROUND-PLAN.md` §2), which is the point:
the mix was not Gen4's problem.

- **26 first-person videos only; all 23 broadcast-flagged videos excluded**
  (spectator X-ray outlines are an unremoved teaching cue).
- Ready set (merged-pubg) unchanged: 12,301 train / 1,545 val / **781 test**
  squares; ~82,700 train squares total, +15–18k scope-augmented copies
  (`augment_scope.py`, three overlay modes) → ~98–101k train items.
- Splits unchanged: 22 train videos; val = `yt-scope-WQ8sxLbiBLA` +
  `yt-rush-PHFtaO8VRnQ`; Gate-6 test videos = `yt-scope-2V2XRvO6vmA` +
  `yt-rush-ocIsP0yhEoc` (~3,800 squares), held out of training.
- Labels: the six-teacher fusion incl. General 3 as 6th teacher, mapping per
  `~/workspace/aimbuddy-retrain/LABELLING-MAPPING.md`. **Pre-launch check:**
  reuse the Gen4 run's already-labelled dataset if its artefacts are intact
  (Drive tars / local results). If re-labelling from scratch is required, it
  costs ~3 h of pod time and the economics change — the launch then needs a
  fresh look before approval, it does not silently absorb the cost.
- The bounded teammate experiment (§2.5 of the plan) is **out of scope** for
  this run: 3 classes (body/head/self), exactly as v1. The PR #19 runtime
  colour-disc check remains the shipped teammate protection.

## 4. Evaluation gates — unchanged bars, all must pass

Scored against General 3 v1 re-scored in the same run. **Val mAP50 is never a
publish criterion.** Any single fail → NO PUBLISH, v1 keeps shipping.

| Gate | Set | Bar |
|---|---|---|
| 1 — clear recall | 781 ready test squares | ≥ 0.700 |
| 2 — strafe / radial blur recall | 781 ready squares | ≥ v1 − 1 pp (≥0.556 / ≥0.606) |
| 4 — self-as-enemy | 781 ready squares | ≤ 0.208 (no regression; lower is better) — watched first |
| 5 — scoped recall | 92 ready scoped squares | ≥ 0.800 |
| 6 — video clear + scoped recall, self rate | ~3,800 squares, 2 held-out videos | beat v1 by ≥2 pp on both recalls, self rate ≤ v1's |
| 3 — eye-count | **215 frames from the user's 3 held-out PUBG clips** | finds ≥62, false boxes ≤2, self-as-enemy = 0 |

**Held-out discipline (hard rule):** the user's 3 PUBG clips are a test set,
full stop. They are never uploaded to the VM, never labelled for training,
never used in any step before Gate 3 judging, which runs locally after the
candidate is downloaded — the same discipline that made Gen4's NO PUBLISH
verdict trustworthy.

## 5. Platform and budget — hard cap, enforced in the script

- **Vehicle:** one Google Cloud GPU VM (the user's 2026-12-28 direction),
  single L4 (the programme's existing GPU quota is 1, europe-west3 /
  us-central1), created only for this run and deleted at its end. (RunPod
  remains a cheaper alternative — Gen4's vehicle, ~$0.89/h for a 4090, with
  ~$17 of balance recorded on 2026-12-03 — if the lead prefers it; the cap
  logic below applies identically, against that balance.)
- **The user's total cap is $100 of Google Cloud credit across the
  programme.** This run's own hard cap is **$12**, enforced in-script, not by
  intention:
  1. The run script takes `RUN_CAP_USD=12` and the VM's confirmed hourly
     rate as arguments; a watchdog checks elapsed × rate every 5 minutes
     and **terminates the VM** when projected spend reaches the cap.
  2. The VM is created with a maximum-run-duration backstop (DELETE) sized
     to the cap, so even a dead script cannot leave a VM billing.
  3. **Launch precondition:** before creation, read the project's current
     billing total; launch only if `spent_so_far + $12 ≤ $100`. If the
     headroom is smaller, the cap shrinks to the headroom; if it is zero,
     the run does not launch. (Expected actual cost is ~$3–5 — ≤2 h GPU plus
     setup and gating — an estimate from Gen4's timings, stated as an
     estimate; the $12 cap is the binding number, not the estimate.)
  4. The script deletes the VM and prints the final instance lifetime +
     rate on every exit path, success or failure.

## 6. Stop conditions (any one stops the run)

1. Budget watchdog trips ($12, §5) or the billing precondition fails.
2. Gate 4 drift abort: any screened checkpoint > 0.25 self-as-enemy (§2).
3. Two consecutive checkpoint screens with Gate 1 < 0.60 — the run is not
   learning; do not spend the remaining epochs confirming it.
4. Any evidence the held-out clips entered any training step — abort and
   invalidate the candidate outright.
5. The VM's actual hourly rate at creation exceeds the rate assumed in the
   cap calculation — stop and re-price before training starts.
6. Export or gate-scoring failure that survives one fix attempt — stop,
   keep all artefacts, report. (Gen4's lesson: a broken scorer discovered
   after the pod is gone costs a second run.)
7. No publishable checkpoint by epoch 40 → NO PUBLISH, v1 keeps shipping,
   and the verdict is written up the same way Gen4's was — a clean negative
   result, not a reason to relax a gate.

## 7. What the lead's approval covers

One approval: create the one VM + spend up to the $12 in-script cap, run
§2–§4 end to end (train → gate screen → full gates → local Gate 3 →
download artefacts → delete VM → write the verdict). It does **not** cover
publishing: if a checkpoint passes every gate, the store entry (NCNN +
TFLite, per §2) is prepared as a separate PR and the publish decision goes
to the user, as with every model before it.

## 8. Risks, stated plainly

- **Drift is the known failure mode of this recipe family** (v2). The guards
  in §2 (lower LR, balanced mix, checkpoint gate screen, Gate 4 abort) are
  mitigations, not guarantees; §6.7 is the honest ending if they fail.
- **The scoped-data gap is unchanged:** still no real 2x/3x/4x/6x combat
  footage; synthetic scope overlays are the only cover, and Gate 5's
  92-square set is noisy (±~1.5 pp) — Gate 6's real scoped frames are the
  resolver, as before.
- **Fine-tune gains may be small.** The realistic best case is a candidate
  that keeps v1's ready-set numbers and adds Gen4's video-set wins (Gate 6
  clear +4.9 pp, video self rate 0.036 vs 0.243). That is a real improvement
  worth one capped run — and the gates, not enthusiasm, decide whether it
  ships.
