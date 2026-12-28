# General 3 TFLite — model-store change set (prepared, NOT pushed)

**Prepared:** 2026-12-28 · **Repo:** memo494/aimbuddy · **Base:** master `0e9a5dff`
**Status:** complete change set, verified locally. **No PR was opened** — see "What blocked the PR" below.
**Intended PR (do not merge — awaiting the user's publish decision):**
- Branch: `store-general3-tflite` (from master `0e9a5dff`)
- Title: `STORE — AWAITING PUBLISH DECISION: add General 3 TFLite (LiteRT GPU) — do not merge`
- Body: the FP16 TFLite export of General 3 (already built and parity-proven on
  2026-12-03, `~/workspace/aimbuddy-tflite/NOTES.md`) added to the store as its
  own model entry, so the app can offer it through the LiteRT GPU detector.
  Publishing is the user's decision; this PR exists so the decision is one
  click, not a project.

## A design correction to the original brief — read first

The brief assumed `model/index.json` would gain a `tflite` block **inside** the
existing `aimbuddy-general-v3` entry, next to its NCNN `param`/`bin`. The
store's own builder forbids that. `model/index.py` (master) raises:

> `{folder} mixes TFLite and NCNN model files`

— one folder is either NCNN (`model.param` + `model.bin`) or TFLite
(`model.tflite`), never both, and each index entry is built from one folder.
The only store-legal shape is therefore a **separate folder and entry**,
`aimbuddy-general-v3-tflite/`, which is also exactly the shape of the existing
community TFLite entries (`pubg-mobile-v26n`, `valorant-256-v26n`,
`yolo26n-pose`) and of the local-import profile prepared on 2026-12-03 (title
"AimBuddy General 3 (TFLite)"). The change set below follows the store's rule,
not the brief's assumed shape.

## Files in this change set (paths are repo-relative)

| Path | Size (B) | SHA-256 | Source |
|---|---|---|---|
| `model/aimbuddy-general-v3-tflite/model.tflite` | 4,922,196 | `a9bda899e1e29d1fbdb677c6ef6c681f31afbad56a31ea523f36b937ae67760a` | `~/workspace/aimbuddy-tflite/model.tflite` — the TF-converter FP16 deliverable |
| `model/aimbuddy-general-v3-tflite/model.json` | 339 | `9eed11f3c2f174a9fd6acc8b7eac2c5f6d59900a4ebfba24194bb3792bc4f052` | `~/workspace/aimbuddy-tflite/model.json` (profile: roles body/head/ignore, inputSize 256, endToEnd false) |
| `model/index.json` | 4,268 | (rebuilt index; see verification) | master's index + the new entry, rebuilt per `model/index.py` |

**Never substitute** `~/workspace/aimbuddy-tflite/tflite_fp16/best_float16.tflite`
(the onnx2tf all-FP16 file): it fails to allocate in the LiteRT interpreter
(`conv.cc: input_type == kTfLiteFloat32 ... was not true`). Only the
TF-converter FP16 file above is the deliverable — its hash matches the one
recorded in `~/workspace/aimbuddy-tflite/NOTES.md` on 2026-12-03.

## Verification performed (2026-12-28, local, $0)

1. `model.tflite` carries the `TFL3` FlatBuffer magic at byte offset 4, as
   `model/index.py` requires.
2. Profile field limits from `model/index.py` all pass: title 27 ≤ 40 chars,
   description 155 ≤ 160 chars, author present, version = 1.
3. The project's own builder was run against a replica tree containing only
   the new folder: `python model/index.py` generated the entry and
   `python model/index.py --check` reported the index up to date.
4. The full rebuilt `model/index.json` was produced by splicing that
   builder-generated entry into master's index at the builder's sort position
   (folders sort alphabetically: `aimbuddy-general-v3-tflite` after
   `aimbuddy-general-v3`). Removing the new entry from the rebuilt file
   reproduces master's `index.json` **byte-for-byte**, so no existing entry
   was altered. (Master's index itself was first confirmed to round-trip
   through the builder's exact serialisation: `json.dumps(indent=2,
   ensure_ascii=False) + "\n"`.)
5. Offline detection parity of this exact file against the published NCNN
   General 3 was proven on 2026-12-03 (570 PUBG test frames; recall@0.5 and
   AP50 within ≤0.008 on clean/strafe/radial sets) — see
   `~/workspace/aimbuddy-tflite/NOTES.md`. Not re-run today.

On the real repo, the PR would be checked by `.github/workflows/models.yml`
(`python model/index.py --check`) and `debug-apk.yml`, for free.

## What blocked the PR — exactly

The GitHub connector's only file-push route is `push_files`, and per the
connector's own snapshot-push reference
(`/opt/hatch/connectors/github/references/snapshot-push.md`) it accepts
**UTF-8 text only**: a snapshot is "a snapshot commit creating or updating
UTF-8 files, without deletions, local Git history, tags, branches, file modes,
symlinks, or **binary contents**", validation rejects non-UTF-8 content, and
the total is capped at 16 MiB. `model.tflite` is a 4,922,196-byte binary
FlatBuffer, so the push that would create this PR is rejected by design; the
text-only alternative (`create_or_update_file`) likewise takes text content.
The connector doc also forbids falling back to a separate `gh`/PAT auth flow.
So the branch + PR could not be created through the available GitHub tools.

**To land this change set** (one minute of work for any route that can push a
binary — a normal local git push, or Claude's writer): create branch
`store-general3-tflite` from master `0e9a5dff`, add the three files above at
their repo paths, open the PR with the title/body sketched at the top, and
leave it unmerged for the user's publish decision.
