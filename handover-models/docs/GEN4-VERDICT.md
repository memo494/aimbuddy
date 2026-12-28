# General 4 verdict — NO PUBLISH (2026-12-03 ~16:05 +03)

General 4: fresh YOLO26n retrain from COCO on 26 first-person videos, scope-line
augmentation, General 3 v1 as 6th teacher. Trained 77/100 epochs (early stop,
patience 20), 3.66 h on pod a48u5g6uktmfl1 (RTX 4090). Best val mAP50 0.81168
(epoch 52; best.pt = epoch 57's weights). NCNN 256 px export verified.

## Gates (plan §6 — any single fail = no publish)

| Gate | Bar | General 4 | General 3 v1 | Result |
|---|---|---|---|---|
| 1 clear recall (781 sq) | ≥0.700 | 0.647 | 0.680 | FAIL |
| 2 strafe blur | ≥ −1 pp vs v1 | −5.2 pp (0.514 vs 0.566) | — | FAIL |
| 2 radial blur | ≥ −1 pp vs v1 | −2.4 pp (0.592 vs 0.616) | — | FAIL |
| 4 self-as-enemy (781 sq) | ≤0.208 | 0.264 (33/125) | 0.208 (26/125) | FAIL |
| 5 scoped recall (92 sq) | ≥0.800 | 0.717 | 0.778 | FAIL |
| 6 clear recall (3,656 video sq) | beat v1 by ≥2 pp | 0.623 vs 0.574 (+4.9 pp) | — | PASS |
| 6 scoped recall (video sq) | beat v1 by ≥2 pp | not measurable* | — | — |
| 6 self rate (video sq) | ≤ v1's | 0.036 vs 0.243 | — | PASS |
| 3 eye-count (215 held-out frames) | finds ≥62, false ≤2, self 0 | finds 69, false 3, self 1 | finds 67, false 1, self 0 | FAIL |

\* Gate 6 scoped: the scoring script's scoped matching is built for the
ready-set naming (ready_&lt;stem&gt;_&lt;n&gt;) and returns 0 squares for video-square
names; the ready-set Gate 5 (0.717 vs 0.778) is the scoped measure. The
script's own PASS/FAIL labels also use the OLD Gate 2 rule (win by ≥10 pp),
so its "Gate 2 FAIL" on Gate 6 (+5.6/+3.7 pp) is stale-rule noise — under the
Gen4 plan's rule those rows are wins.

## What happened, in one line

The fresh retrain is better on fresh first-person video (Gate 6 clear +4.9 pp,
self 0.036 vs 0.243; Gate 3 finds 69 vs 67) but worse on the legacy ready set
and on precision — it trades recall for self-boxes (0.264 vs 0.208 automated,
1 vs 0 by eye on the same defeat-screen frame v2 failed on), wall boxes, and
worse scoped recall (0.717 vs 0.778; 4/6 vs 6/6 by eye). Same
precision-for-recall trade as v2, not a clear improvement.

## Verdict

**NO PUBLISH. General 3 v1 stays the published model.** Nothing was published:
no PR, no Drive upload, no store change.

## Files

- Trained weights: results/aimbuddy-general-v4/best.pt (5,430,014 B, md5 7cf88da5fff570803696c318d892e66d)
- NCNN 256 px export: results/aimbuddy-general-v4/ncnn/ (model.bin 9,577,420 B, md5 54eedc84ab647c7093740640f2fb34e8; model.param; model.json)
- Training curve: results/aimbuddy-general-v4/results.csv
- Gate scores: results/aimbuddy-general-v4/pubg_test_scores_ready.json, pubg_test_scores_squares.json
- Gate 3 eye-count: results/gate3-v4/ (eye-1..8.jpg, empty-check-1/2.jpg, gate3_v4.json, GATE3-V4-VERDICT.md)
- Run log: GEN4-RUN-REPORT.md

## Fallback (§6.4)

Keep shipping v1. The planned fallback — a v1-init low-LR fine-tune on the
same §2 mix — is now the more promising next attempt, because the fresh
retrain's failure mode (self regression + scoped regression despite scope
augmentation) suggests the from-COCO route lost v1's hard-won self/scoped
knowledge; a v1-init fine-tune starts from that knowledge instead. Gate 4
(self) is the first thing to watch on any second attempt.
