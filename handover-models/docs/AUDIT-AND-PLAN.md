# AimBuddy — Audit and Improvement Plan

**Date:** 2026-12-28 · **Repo:** memo494/aimbuddy (fork of 1337Xcode/AimBuddy) · **Type:** audit only — no code changed, nothing pushed, no money spent.
**Method:** every repo fact below was read live on 2026-12-28 through the GitHub connector (commits, PRs, branches, file contents on master) and checked against the project record and the local workspace (`~/workspace/aimbuddy-phase5/`, `~/workspace/aimbuddy-retrain/`, `~/workspace/aimbuddy-tflite/`).
**Purpose:** input to the consultation with Claude, the programme's plan lead/reviewer, on developing AimBuddy toward paid-hack quality without a subscription.
**One limit, stated honestly:** the connector's reviewed read tools cannot list GitHub Actions *run results*, so this audit verifies that the CI workflows exist on master and what they run — not whether the latest run is green.

---

## 0. Where the record is wrong — read this first

The project record (topic file + goal notes) describes the repo as it stood around 2026-12-04. The repo then had a merge burst on 2026-12-05 → 2026-12-08 that the record never caught up with. Six mismatches, in order of importance:

1. **The exclusion zone already shipped.** PR #26 is **closed and unmerged** (closed 2026-12-05T11:06:41Z) — not "still open, awaiting merge". Its content landed on master in the 2026-12-05 merge burst: the merge commit for PR #25 (`03763213`) lists "exclusion zone" among the merged contents, PR #26 was closed 17 seconds after that merge, and `app/src/main/cpp/core/exclusion_zone.h` is present on master today — including the head-over-the-top-edge refinement that PR #30 later merged on top of it (2026-12-08). The feature is live; only its **on-phone behaviour** has never been tested.
2. **The GitHub workflows block is resolved.** `.github/workflows/` on master contains `debug-apk.yml`, `release.yml`, `deploy-pages.yml` and `models.yml`. Phase 5 landed as **PR #7 (merged)**, branch `phase5-product-polish`, base `c78b88f`. The local `~/workspace/aimbuddy-phase5/phase5.patch` (verified on disk: 22 files, 49,444 B, and its header is exactly the Phase 5 change including both workflow files) is now a historical artifact — its contents are in the repo. Nobody needs to route workflow files through another writer anymore; CI runs on every push to master and every PR.
3. **Master has moved.** Master head is **`0e9a5dff`** (2026-12-08, merge of PR #32). The record's reference points `4e816f5` (PR #26's base) and `c78b88f` are both old; `c78b88f` survives as the head of branch `phase5-product-polish-2`.
4. **PR #25 (merged) found and fixed the real reason the LiteRT GPU path was dead.** It wasn't only "serves .tflite only": the APK packaged only `libLiteRt.so`, while the GPU accelerator lives in a separate library (`libLiteRtClGlAccelerator.so`, from the `litert-gpu` AAR) that was never packaged — so the GPU step could never succeed at all. PR #25 packages it and reports partial delegation honestly (`LiteRT GPU+CPU`).
5. **PR #24 (merged) shipped a user-facing Processor choice** — Automatic / CPU / GPU in the in-game menu and in Detection settings, switchable mid-match, with a `Processor:` line in the session log giving the choice, the reason, CPU/GPU timings and whether the GPU's answers matched the CPU's. This covers most of what the still-open PR #22 was written for (see §1.3).
6. **A General 3 TFLite export already exists locally** (`~/workspace/aimbuddy-tflite/`, built 2026-12-03): an FP16 `model.tflite` (4,922,196 B) plus a ready local-import zip, with offline detection parity against the NCNN model verified on 570 PUBG test frames (recall@0.5 and AP50 within ≤0.008 on clean/strafe/radial sets). It was **never published**: `model/index.json` on master lists `aimbuddy-general-v3` with NCNN `param`/`bin` only — no `tflite` entry. The GPU comparison vehicle is built; it is sitting in a local folder, not in the store.

Everything else in the record checked out: PR #26's head/base/file count (bd0e8f21 / 4e816f5 / 14 files), General 4's best validation (0.81168 on disk vs the record's 0.812) and its NO PUBLISH verdict, the teachers on disk, and the Phase 5 patch's existence and size class.

---

## 1. Verified current repo state (live reads, 2026-12-28)

### 1.1 Master

- Head: **`0e9a5dffc4cb341e5d82a3a1071829774816a8ba`** — "Merge pull request #32 … Let the picture scope probe run beside a placed scope button", 2026-12-08.
- Recent merges (newest first): #32 scope probe + placed scope button · #30 exclusion-zone head-over-top · #29 gain-step fix #3 (retuned) · #27 scope package re-apply (auto scope detection, zoom-aware ROI/reach, fixes #6/#8) · #14 frame clock · #25 LiteRT GPU packaging fix + stacked features · #24 processor choice.
- Workflows on master: `debug-apk.yml` (test job: Kotlin unit tests + native C++ tests + training Python tests on every push to master and every PR; build job: `assemblePrimaryDebug` APK uploaded as a run artifact), `release.yml`, `deploy-pages.yml`, `models.yml` (fails any model-folder change that doesn't rebuild `model/index.json`).
- Model store (`model/index.json` on master): General (v2, NCNN), **General 3 (NCNN only)**, plus community TFLite models (pubg-mobile-v26n, valorant-256-v26n, yolo26n-pose) — i.e. the store format already supports `tflite` entries; General 3 simply doesn't have one.
- Master is **not branch-protected** (the workflow file itself notes that merging without green needs branch protection, which the owner enables in Settings).

### 1.2 Pull requests — full inventory (32 PRs)

- **Open (3): #20, #21, #22** — all based on the old master `4e816f5`, all substantially superseded (see §1.3).
- **Merged (23):** #1–#12, #14, #15, #16, #18, #19, #24, #25, #27, #29, #30, #32 (and #7 Phase 5).
- **Closed unmerged (6):** #13 (superseded by #14), #17 (CI flake test), #23 (combined stack, superseded), #26 (exclusion zone — content landed via the #25 stack), #28 (gain-step, re-applied as #29), #31 (scope probe, re-applied as #32).
- Pattern worth naming for Claude: the December burst repeatedly used *close-and-re-apply* (open PR → closed unmerged → re-applied onto newer master → merged). It worked, but it means the open/closed state of any older PR is a poor guide to what is actually in the app — the tree on master is the only reliable source.

### 1.3 The three open PRs — real status

| PR | What it is | Live status |
|---|---|---|
| #20 `scope-package` (head 2c6627f2, base 4e816f5) | Automatic scope detection, zoom-aware ROI/reach, per-scope gains | **Superseded.** Re-applied and merged as PR #27 (head literally titled "re-apply of #20/#21 on current master"), then extended by #29/#30/#32. Nothing in #20 remains to merge. |
| #21 `scope-fixes-6-8` (head ef1a0a41, base = #20's branch) | Reticle masking (#6), scoped finger caps (#8) | **Superseded** by the same #27 re-apply, whose title includes "scope fixes #6/#8". |
| #22 `detector-backend-switch` (head 9b05577d, base 4e816f5) | Settings preference to force CPU/GPU; forced-mode semantics in both detector gates; session-log backend line | **Largely superseded by merged PR #24** (user-facing Auto/CPU/GPU choice in menu + settings, `Processor:` session-log line, "a chosen GPU is used whenever it can run the model at all"). The only possible remainder is #22's exact forced-mode behaviour inside the NCNN Vulkan gate (skip the 0.80 speed bar when forced, parity still required). Needs a diff review against current master before anyone spends effort on it; do not merge as-is (stale base, certain conflicts). |

### 1.4 Branches

33 branches exist; **none were deleted after merging** — every PR branch above is still there, plus leftovers (`codespace-super-trout-…`, `ccr-b61bd588-k4950w`, `combined-all-fixes`, `gain-step-fix`, `phase5-product-polish-2`, …). Harmless but noisy; the branch list no longer tells you what is live. Master is the only branch that matters today.

### 1.5 Local workspace state (verified on disk)

- `~/workspace/aimbuddy-phase5/phase5.patch` — 22 files, 49,444 B; contents now in the repo via PR #7 (see §0.2). Archive it; stop treating it as a pending upload.
- `~/workspace/aimbuddy-tflite/` — the General 3 TFLite export of §0.6, with `NOTES.md`, parity JSONs, FP32 twin, and the local-import zip `aim-buddy-general-v3-tflite.zip` (4,484,952 B). One trap documented in its own notes: the all-FP16 file in `tflite_fp16/` is **unusable** (fails to allocate in the interpreter) — only the TF-converter FP16 file (`model.tflite`) is the deliverable.
- `~/workspace/aimbuddy-retrain/` — teachers in `teachers/`: fvossel-yolo26n-csgo.pt (5,410,821 B), keremberke-yolov8m-csgo.pt (52,004,960 B), vombit-yolo11n-cs2.pt (5,484,883 B), plus sunxds 0.8.1 / 0.8.3. Results include `aimbuddy-general-v4/` with `GEN4-VERDICT.md` (NO PUBLISH; best val mAP50 0.81168; failed gates 1, 2, 4, 5 and the eye-count gate; passed the fresh-video gate) and a documented fallback (§6.4 of the verdict: a v1-init low-LR fine-tune — note this sits in tension with NEXT-ROUND-PLAN.md, which rejected fine-tune-from-v1 as the Gen4 recipe because v2 drifted; Claude should reconcile the two before any new run).
- The user's 3 PUBG clips remain the held-out manual test set (per record, `~/workspace/user/media_library/video/`) — never train on them. Gate 3 of the Gen4 verdict used held-out frames from this set, which is the correct use.

---

## 2. PR #26 (exclusion zone) — what actually blocks what

**Nothing blocks merging PR #26, because there is nothing left to merge.** The PR is closed; the feature — drop any detection whose box centre falls inside the user-drawn zone, after the own-character filter and before the tracker — is on master, and PR #30 already improved it there (a head hanging within 8% of screen height above the zone's top edge is dropped too, which fixes the own-character's head escaping the centre rule). The record's "still unmerged" is true only of the PR ticket, not of the feature.

What remains genuinely unverified for the feature **as it exists on master**:

| Gap | Why it matters | Cheapest verification |
|---|---|---|
| Kotlin/Compose compile of the settings-screen change | The PR-era builds were host syntax checks only; a Kotlin break would only surface in a full Android build | **Already covered by infrastructure:** `debug-apk.yml` runs `testPrimaryDebugUnitTest` + `assemblePrimaryDebug` on every push to master and every PR, $0, no phone. Any future change to this feature gets the full compile check for free by opening a PR. (This audit could not read the run *results* via the connector — §0 limit.) |
| Native behaviour | Covered by the native test suite (424/424 at PR time, incl. 22 zone tests; the suite has grown since) | Same CI test job runs `app/src/test/native/run.sh` on every PR/push, $0. |
| On-phone behaviour | The zone editor, the amber guide drawing, the >80%-screen guard and the session-log drop counter have never run on the user's phone; the merged scope package and processor choice are in the same boat (merged 2026-12-05/08, no phone round since) | **Needs the phone** — fold into the single Phase 0 / comparison round (§4, item 6). No offline substitute exists, and none should be faked. |

**Recommendation:** formally retire PR #26 and the `exclusion-zone` branch from the work list. The open question is not "merge it" but "include the zone in the next phone test round".

---

## 3. The backend problem, stated plainly

**Why the GPU never helps this user today — three stacked reasons, two now fixed:**

1. **His model is NCNN; NCNN's GPU path is broken on his phone.** General 3 ships in the store as NCNN only. NCNN's Vulkan backend returns wrong results on the Poco X7 Pro's Mali-G720 MC7 (Dimensity 8400-Ultra). The app's safety gate compares GPU answers against CPU answers and refuses a GPU that disagrees — correctly — so for this user detection always falls back to CPU.
2. **The working GPU path only eats TFLite.** The LiteRT GPU detector serves `.tflite` models only. Pose-tracker runs the same class of model at ~12 ms on the same Mali-G720 through LiteRT, so the path itself is proven on this exact GPU — but General 3 had no TFLite build in the store.
3. **Until PR #25, the LiteRT GPU path was physically incomplete** — the accelerator library wasn't in the APK, so even a `.tflite` model could never reach the GPU. PR #25 (merged 2026-12-05) fixed the packaging and added honest reporting of partial delegation.

**Where that leaves us:** reason 3 is fixed, reason 1 is an upstream/driver problem, and reason 2 is now purely a *publishing* gap — the FP16 TFLite export of General 3 already exists locally with offline parity proven (detections identical to the NCNN model within rounding on 570 test frames). Until it is in the user's hands, detection keeps competing with the game for the same CPU cores — which is the leading explanation for the fight stutter the user reports (the PR #22 investigation already ruled out the touch path: steering runs through a Shizuku helper; the stutter tracks detection load). And because Phase 0 was never run, nobody has ever measured the CPU-vs-GPU split on his phone under game load.

### Options to fix it

| Option | What it is | Effort | Risk | Needs |
|---|---|---|---|---|
| **A. Publish the existing General 3 TFLite to the store** | Add the `tflite` + profile entries for `aimbuddy-general-v3` in `model/index.json` with the already-built FP16 file (the store format and the `models.yml` index check already support this shape — community models use it) | **S** — a small PR; CI verifies the index and builds the APK | Low. Offline parity is proven; the app's parity gate still protects the phone; worst case the gate falls back to CPU and the `Processor:` line says why. One caveat from the export notes: 44 of 633 graph nodes (TRANSPOSE / BATCH_MATMUL / RESIZE_NEAREST_NEIGHBOR) are not on the delegate's *documented* list — partial delegation (`GPU+CPU`) is possible; still measured honestly by the gate | Offline work + Claude review + the user's publish decision (the export notes record the store step as the user's decision) + one phone round to confirm |
| **B. Local-import the TFLite zip first** | The user imports `aim-buddy-general-v3-tflite.zip` via Models → import .zip — no repo change at all | **XS** | Lowest possible; fully reversible; not a store publish | The user's phone, one short session. Fastest route to the CPU-vs-GPU comparison numbers |
| **C. Fix NCNN Vulkan on Mali-G720** | Debug an upstream NCNN/Vulkan-driver disagreement | **Unbounded** | High — driver-level, outside the project's control; months of precedent say the parity gate just keeps saying no | Not recommended in any form |
| **D. TFLite-first for the next model** | Whatever model comes next (Gen4-fallback or later) is exported and gated in TFLite form first, NCNN second, so the GPU path is the default comparison vehicle from day one | Folded into the retrain round (M) | Low — the export pipeline and parity harness already exist in `~/workspace/aimbuddy-tflite/` | The retrain round itself (Claude + money, §4 item 7) |
| **E. Squeeze the CPU path meanwhile** | Input-size/ROI tuning and scheduling tweaks so CPU detection costs less during fights | S–M per tweak | Low, but gains are marginal next to moving detection off the CPU entirely | Offline; measurable only in the same phone round |

**Bottom line for Claude:** Option B now (it needs nobody's permission and produces the Phase 0 GPU numbers), Option A when the user agrees to publish, Option D as a standing rule for future models. Option C should be closed permanently.

---

## 4. Prioritised improvement plan — toward "professional" (paid-hack) quality

Sizes: XS ≈ an hour · S ≈ a day · M ≈ a few days · L ≈ a week+. "Needs" uses: **Offline** (this machine, $0) · **Phone** (the user's phone, one session) · **Claude** (plan/review decision) · **Money** (paid compute).

### P0 — unblock everything else (all $0, no phone)

| # | Item | Why | Needs | Size |
|---|---|---|---|---|
| 1 | **Retire the stale queue**: close PRs #20/#21/#22 as superseded (with a one-line pointer to the PR that replaced each), and take PR #26 + the workflows block off the open-items list | Three open PRs on a dead base invite the next worker to build on sand; the record itself was 3 weeks stale. The close-and-re-apply pattern of December makes the PR list actively misleading | Claude (confirm #22's remainder is truly covered by #24) | XS |
| 2 | **Prepare the General 3 TFLite store PR** (Option A, §3) so publishing is one decision, not a project | The export, parity proof and zip already exist; the only missing artefact is the `index.json` entry + files in `model/` | Offline; publish itself needs the user's yes + Claude review | S |
| 3 | **Teacher labelling mapping**: add the team→body/head class mapping for fvossel / keremberke / vombit in the labelling script | Claude's standing rule for the model line: one teacher (Muse) owns the labelling rules and audit; the three CS teachers on disk are verified but unusable until their team classes map onto body/head. This is the gate in front of any better dataset | Offline | M |
| 4 | **Write the Phase 0 + comparison-round protocol** as a single checklist: install CI debug APK → import TFLite zip → one match NCNN/CPU → one match TFLite/GPU → export session log after each; decision rules written down in advance (what `Processor:`/`Pipeline:` lines must show to call GPU the winner) | Phase 0 has been "outstanding" since November because it was never packaged as one short sitting. The user's part must stay minutes, and the verdict must come from the exported log, not impressions | Offline | S |

### P1 — the one phone session that answers the most questions

| # | Item | Why | Needs | Size |
|---|---|---|---|---|
| 5 | **Run the combined phone round**: Phase 0 baseline (current master build, General 3 NCNN/CPU) → General 3 TFLite with Processor = GPU → compare session logs; in the same sitting, exercise the exclusion zone and the merged scope package (neither has ever run on the phone) | This single round settles: real detection ms on his phone, whether LiteRT GPU engages and wins on Mali-G720, whether the fight stutter tracks the backend, and whether two merged feature packages behave. It is the highest-value measurement in the project | Phone (one sitting) | S (his time: minutes per step) |
| 6 | **Act on the round's verdict**: if GPU wins, make TFLite the recommended General 3 format (Option A publish); if the gate reports partial delegation or parity failure, the log line names the reason and the next fix is scoped by evidence, not guesswork | Prevents another quarter of building on an unmeasured assumption | Claude (verdict) | XS |

### P2 — detection quality (the model line)

| # | Item | Why | Needs | Size |
|---|---|---|---|---|
| 7 | **Next model round on the Gen4 fallback**: v1-init low-LR fine-tune on the Gen4 mix, gates unchanged, Gate 4 (self-as-enemy) watched first. First reconcile the verdict's fallback with NEXT-ROUND-PLAN's rejection of fine-tunes (the plan rejected a scoped-skewed fine-tune; the fallback is a balanced-mix one — Claude to rule) | General 4 (fresh retrain, best val 0.81168) failed 5 of 8 gates and is NO PUBLISH; General 3 v1 remains the ceiling: clear recall 0.680, scoped recall 0.778, self-rate 0.208 on the ready set. Paid-hack quality starts with beating those numbers on the gates, not with val mAP (v2 already proved val mAP lies) | Claude (recipe ruling) + Money (RunPod first — Gen4's run was ~3.7 h on a 4090, planned ~$8; then Google Cloud credit per standing order) + item 3 done first | L |
| 8 | **Close the scoped-data gap**: the training pool has almost no 2x/3x/4x/6x combat footage (8x dominates), and the scoped test set is only 92 squares — differences of ±1.5 pp are inside its noise | Scoped recall is the weakest gate (0.778) and the least measurable; no recipe fixes data that doesn't exist | Offline (sourcing/labelling) + Claude (what counts as usable footage) | M–L |
| 9 | **Keep the held-out discipline**: the user's 3 clips stay a manual test set only; every candidate is scored on the frozen gates before anyone calls it better | This discipline is why Gen4's NO PUBLISH verdict is trustworthy; it is also the project's best defence against shipping a v2-style regression | — (standing rule) | — |

### P3 — stability and repo health

| # | Item | Why | Needs | Size |
|---|---|---|---|---|
| 10 | **Enable branch protection on master** (require the CI test job green before merge) | The workflow file itself flags this gap; December's burst merged 23 PRs on trust. One Settings toggle by the repo owner | User (2 minutes in GitHub Settings) | XS |
| 11 | **Delete merged/superseded branches** (33 branches, incl. `codespace-*` and `ccr-*` leftovers) | The branch list currently hides the one branch that matters | User or Claude (deletion is a write this audit didn't perform) | XS |
| 12 | **One-feature-one-PR rule against current master** | The close-and-re-apply pattern (#23→stack, #28→#29, #31→#32, #13→#14) doubled several features' work. Cheap discipline, real savings | Claude (as reviewer) | XS |
| 13 | **Session-log-first debugging as the standing loop** | The user cannot read logcat; the app already exports session logs, and PR #24 put the backend decision into them. Every future phone round should end with an exported log, so verdicts are evidence-based | — (standing rule) | — |

### What "professional" means here, concretely

Paid hacks win on three things: the detector finds people reliably (item 7/8 — gates, not val scores), the assist doesn't stutter in fights (items 2/5/6 — GPU detection on his exact phone), and nothing ships untested (items 1/10/12 — CI green + one measured phone round per package). AimBuddy already has the bones for all three — a gated model line, a parity-gated GPU path, and full CI. What it has been missing is the measurements and the queue hygiene, which is why P0/P1 come before any new training spend.

---

## 5. What can be done at $0 with nobody's phone — in order

1. **Close the stale queue** (§4.1): PRs #20/#21/#22 marked superseded with pointers; PR #26 and the workflows block struck from the open-items list; the project record updated to master `0e9a5dff`. *(Needs Claude's confirmation on #22's remainder — the only decision in this step.)*
2. **Build the General 3 TFLite store PR** (§4.2) from the existing export in `~/workspace/aimbuddy-tflite/` — files + `index.json` entry, left unmerged for the user's publish decision. CI (`models.yml` + `debug-apk.yml`) verifies it for free.
3. **Write the teacher team→body/head mapping** (§4.3) in the labelling script, with a small self-check on the teacher-pretest frames already on disk.
4. **Write the combined phone-round protocol** (§4.4) — one page, decision rules fixed in advance — so the next time the user has ten minutes, the project gets Phase 0, the GPU verdict, and the exclusion-zone/scope phone check in a single sitting.
5. **Draft the Gen4-fallback run design** (design only, like NEXT-ROUND-PLAN was: dataset mix, LR schedule, gate table, budget cap written into the run script) and send it to Claude for the recipe ruling — so a future "go" is one approval, not another planning round.
6. **Archive `~/workspace/aimbuddy-phase5/`** as completed history (its patch is in the repo via PR #7) so no future session re-derives the "workflows are blocked" problem that no longer exists.

Nothing in this list needs the phone, a pod, or a approval card. Items 1–4 also finish the prerequisites for everything in P1/P2: after them, the project is exactly two decisions away from progress — the user's publish/phone-round yes, and Claude's recipe ruling.

---

*Sources: GitHub connector live reads 2026-12-28 (list_commits, list_pull_requests open+closed, pull_request_read #24/#25/#26/#30 incl. file lists, list_branches, get_file_contents for `.github/workflows/`, `exclusion_zone.h`, `model/index.json`); local files `~/workspace/aimbuddy-phase5/phase5.patch`, `~/workspace/aimbuddy-tflite/NOTES.md` + parity JSONs, `~/workspace/aimbuddy-retrain/results/aimbuddy-general-v4/GEN4-VERDICT.md`, `~/workspace/aimbuddy-retrain/NEXT-ROUND-PLAN.md`; project record `~/memory/topics/aimbuddy-pubg.md`.*
