# AimBuddy model handover — for ChatGPT (and any future worker)

**Date:** 2026-12-28 · **Repo:** memo494/aimbuddy (PUBLIC) · **Branch:**
`chatgpt-handover-models` (based on master `0e9a5dff`, 2026-12-08)
**Purpose:** the user asked for every AimBuddy model artefact Muse has
worked on to be put on GitHub so the work can be continued from here. This
folder is that handover: the project's own trained weights, their exports,
the verdicts, and the design documents. Master was not touched.

## How to get the actual model files

The upload route used here accepts text only, so each binary is stored as
base64 text split into 1 MB chunks (`*.b64.part-NNN`). To restore the
originals:

```bash
git clone -b chatgpt-handover-models https://github.com/memo494/aimbuddy
cd aimbuddy/handover-models
python3 restore_models.py
```

This writes `restored/…` with every binary decoded and **SHA-256-verified**
against `manifest.json` (which lists, for each file: stored path, encoding,
restored path, exact size, full SHA-256). Do not trust any restored file
whose line does not say `OK`.

## The model line — what each model is

All AimBuddy student models are YOLO26n detectors with 3 classes —
**0 body, 1 head, 2 self** (the user's own character; the app must never aim
at it) — trained for PUBG Mobile. **Val mAP50 is never a publish criterion in
this project**; candidates are judged on the frozen gate set (see
`docs/GEN4-VERDICT.md` and `docs/TRAINING-DESIGN-NEXT.md` §4). Any single
gate failure = NO PUBLISH.

| Model | Status | Files here | Notes |
|---|---|---|---|
| **General (v2)** | shipped earlier | *not here — already on master* | NCNN only, in the model store: `model/aimbuddy-general/` (param sha256 `fcd5aa28…`, bin sha256 `535a497c…`). Upstream-era model. |
| **General 3 v1** (`aimbuddy-general-v3`) | **SHIPPED — the current model** | `general3-v1/best.pt`, `best.onnx`, `model-fp16.tflite`, `model-fp32.tflite`, `model.json`, `results.csv` | Ready-set scores: clear recall 0.680, scoped recall 0.778, self-as-enemy 0.208. Its NCNN export is already on master (`model/aimbuddy-general-v3/`, bin sha256 `615d1346…`, param `4034f2c3…`) so it is not duplicated here. |
| **General 3 v2** (scoped fine-tune of v1) | **REJECTED — drifted** | `general3-v2-scoped/best.pt`, `ncnn-model.bin`, `ncnn-model.param`, `results.csv`, `pubg_test_scores.json` | Fine-tune from v1 (lr0 0.0007) on a scoped-skewed mix: self-as-enemy regressed 0.208 → 0.280, went trigger-happy, all four automated gates failed vs v1. Kept as evidence of the drift failure mode. Do not ship. |
| **General 4** | **NO PUBLISH** | `general4/best.pt`, `ncnn-model.bin`, `ncnn-model.param`, `results.csv`, `pubg_test_scores_*.json` | Fresh from-COCO retrain on the balanced 26-video mix (~98–101k train squares, 3.66 h on a 4090). Best val mAP50 **0.81168** — and still failed 5 of 8 gates (Gates 1, 2, 4, 5 and the Gate 3 eye-count; it won only on fresh video). Full reasoning in `docs/GEN4-VERDICT.md`. Do not ship. |
| **General 5 candidate** | **in preparation / running** | *no weights yet* | The next attempt, per `docs/TRAINING-DESIGN-NEXT.md`: a **v1-init low-LR fine-tune** (init = General 3 v1 `best.pt`, lr0 0.0004, ≤40 epochs, patience 10) on the unchanged balanced Gen4 mix, with a per-checkpoint gate screen (Gates 1/4/5), a Gate 4 drift abort at 0.25, and **both** NCNN + FP16 TFLite exports gated. This is the work to continue. |

### General 3 exports — read this before touching the TFLite files

- `general3-v1/model-fp16.tflite` is the **TF-converter FP16** build
  (sha256 `a9bda899…`). Offline detection parity vs the shipped NCNN model
  was proven on 570 PUBG test frames (recall@0.5 and AP50 within ≤0.008;
  reports in `docs/parity_tflite-*.json`, method in `docs/TFLITE-NOTES.md`).
  It exists so the app's LiteRT GPU detector can run General 3 — NCNN's
  Vulkan path returns wrong results on the user's Mali-G720, so today
  detection always falls back to CPU (the leading explanation for the
  in-fight stutter the user reports). It has **not** been published to the
  model store yet; the prepared store change set is described in
  `docs/STORE-PR-MANIFEST.md` (a separate entry `aimbuddy-general-v3-tflite/`
  — the store builder forbids mixing NCNN and TFLite in one folder).
- `general3-v1/model-fp32.tflite` is the FP32 twin used for the parity check.
- **Trap:** an onnx2tf all-FP16 conversion of the same model exists in the
  local workspace and is **deliberately not included** — it fails to
  allocate in the LiteRT interpreter. Only the TF-converter FP16 file above
  is a deliverable. Details in `docs/TFLITE-NOTES.md`.
- `general3-v1/best.onnx` is the ONNX intermediate the TFLite builds were
  converted from.
- `general3-v1/model.json` is the TFLite profile (roles body/head/ignore,
  inputSize 256, endToEnd false) used by the local-import zip / store entry.

## The teachers — NOT uploaded, on purpose

Training labels come from a six-teacher fusion (see the mapping summary
below). The five third-party teacher weights are **not in this handover**:
this repo is public, the teachers are other projects' models (fetch them
from their original publishers — the filenames carry the author names), and
one of them (sunxds 0.8.3) has unknown licensing that the project record
explicitly keeps private. Verify any copy you obtain against these hashes:

| File | Size (B) | SHA-256 | Classes |
|---|---|---|---|
| `fvossel-yolo26n-csgo.pt` | 5,410,821 | `3e96daa887a67af2d976f1918323eae9c05d39fd878da0dbb5d50c1a11f8c97d` | none, ct_body, ct_head, t_body, t_head |
| `keremberke-yolov8m-csgo.pt` | 52,004,960 | `d0fcd8f9bb695a03b296cb58da6cdda4ff5e6427e0d637c6ebb9e6a7d0205ac5` | ct, cthead, t, thead |
| `vombit-yolo11n-cs2.pt` | 5,484,883 | `0b2852426a0354f58e1117d4db544d86b977174d2be7cd81d24664b7fdc9bcbb` | c, ch, t, th |
| `sunxds-0.8.1.pt` | 18,927,770 | `77be1e2472bf32405588f59bb8416888e291768a9f89e86e94f7ef78389a2d4b` | player, head |
| `sunxds-0.8.3.pt` | 5,410,373 | `1a15e0c8a2cd30f7da160ee998c948d20489c694127c4b9ca4ce85631448fe69` | player, head |

The sixth teacher is General 3 v1 itself (classes body/head/self; its
`self` votes are the only source of the self class). COCO YOLO11x
(person → body) is downloaded on the training machine, not kept locally.

One further local variant exists from a private run and is **deliberately
excluded** from this public handover (the project record marks that line
private — do not publish).

### Labelling mapping — summary (full document: `docs/LABELLING-MAPPING.md`)

- The three CS teachers split players by Counter-Strike team (ct/t). **In
  PUBG the team split means nothing and is discarded:** any whole-player
  class → body (0), any head class → head (1). fvossel's `none` class is
  dropped. sunxds: player → body, head → head.
- **No teacher class encodes friend-or-foe.** Own character → self (2) is
  decided by General 3's self votes plus a look-based rule; squadmates are
  protected by the app's runtime colour-disc check (PR #19), not by labels.
- keremberke boxes below **0.60** confidence are discarded (flood noise).
- The mapping is applied at label time (`label_frames.py` `CLASS_MAP`);
  downstream code only ever sees classes 0/1/2.

## Audit headline findings (full document: `docs/AUDIT-AND-PLAN.md`)

Live-repo audit, 2026-12-28, master `0e9a5dff`:

1. The exclusion zone **already shipped** (PR #25 merge + PR #30 refinement);
   PR #26 was closed unmerged as superseded. Its on-phone behaviour is still
   untested.
2. The GitHub workflows block is resolved — `debug-apk.yml`, `release.yml`,
   `deploy-pages.yml`, `models.yml` are all on master (Phase 5 landed as
   PR #7). CI runs tests + APK build on every push/PR.
3. PR #25 fixed the real LiteRT GPU blocker: the APK had never packaged
   `libLiteRtClGlAccelerator.so`. PR #24 shipped the user-facing
   Auto/CPU/GPU processor choice with a `Processor:` session-log line.
4. The stale open PRs #20/#21/#22 are all superseded by merged work
   (#27/#29/#30/#32 and #24). Do not build on their branches.
5. NCNN Vulkan is wrong on the user's phone (Poco X7 Pro, Dimensity
   8400-Ultra, Mali-G720 MC7, Android 16); the TFLite/LiteRT path is the
   only GPU route, which is why the General 3 TFLite export above matters.
6. Master is not branch-protected; 33 stale branches exist. The tree on
   master is the only reliable source of what is in the app.

## Rules that travel with this handover

- **Held-out discipline:** the user's 3 PUBG clips are a manual test set
  (Gate 3). They are **not** in this handover, must never be trained on,
  and are used for scoring only, locally, after a candidate exists.
- **Gates, not val scores:** a candidate ships only if it passes every
  gate in `docs/TRAINING-DESIGN-NEXT.md` §4 against General 3 v1 re-scored
  in the same run. A clean negative result is a result — do not relax a
  gate to make a candidate pass.
- **Exports come in pairs:** any future candidate is exported and gated as
  both NCNN (the shipped format) and FP16 TFLite (the GPU vehicle).
- No credentials, keys, or signing material are in this handover, by
  design. Do not add any.
