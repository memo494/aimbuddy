# Teacher labelling mapping — team classes → AimBuddy body/head

**Written:** 2026-12-28 · **Status:** verified against the `.pt` files on disk (see §1).
**Purpose:** the one rule sheet for how each teacher model's own classes become
AimBuddy training labels for PUBG. Muse owns the labelling rules and the audit;
this document is the human-readable form of the mapping that
`scripts/label_frames.py` already applies in code (`CLASS_MAP`, applied at
label time, so the label cache and `fusion.py` never see a teacher's raw class
names). Any future change goes here first, then into the code.

## AimBuddy's target classes

The labelling cache and the student models use three classes:

| Class | Meaning |
|---|---|
| 0 — **body** | a player who is not the user's own character: torso/full-body box |
| 1 — **head** | that player's head box |
| 2 — **self** | the user's own character (third-person view). Only General 3 has this class; in the cache it becomes `own_votes`. In the shipped app profiles the same class carries the role name `ignore` (roles body/head/ignore): the app must never aim at it. |

## 1. The teachers on disk, and how their class lists were verified

Class lists were read **directly from the `.pt` files** on 2026-12-28 with a
restricted unpickler that stubs every pickle global to an inert dummy (no
checkpoint code executed; run inside the no-network sandbox). Every list below
matches the 2026-12-01 pretest log (`teacher-pretest.log`, which loaded the
same three CS files from these exact paths) — two independent reads agree.

| File | Size (B) | SHA-256 | Classes (id: name) |
|---|---|---|---|
| `teachers/fvossel-yolo26n-csgo.pt` | 5,410,821 | `3e96daa887a67af2d976f1918323eae9c05d39fd878da0dbb5d50c1a11f8c97d` | 0: none · 1: ct_body · 2: ct_head · 3: t_body · 4: t_head |
| `teachers/keremberke-yolov8m-csgo.pt` | 52,004,960 | `d0fcd8f9bb695a03b296cb58da6cdda4ff5e6427e0d637c6ebb9e6a7d0205ac5` | 0: ct · 1: cthead · 2: t · 3: thead |
| `teachers/vombit-yolo11n-cs2.pt` | 5,484,883 | `0b2852426a0354f58e1117d4db544d86b977174d2be7cd81d24664b7fdc9bcbb` | 0: c · 1: ch · 2: t · 3: th |
| `teachers/sunxds-0.8.1.pt` | 18,927,770 | `77be1e2472bf32405588f59bb8416888e291768a9f89e86e94f7ef78389a2d4b` | 0: player · 1: head |
| `teachers/sunxds-0.8.3.pt` | 5,410,373 | `1a15e0c8a2cd30f7da160ee998c948d20489c694127c4b9ca4ce85631448fe69` | 0: player · 1: head |

No teacher is UNVERIFIED: all five class lists were read from the files
themselves.

## 2. The team rule — the point of this document

The three CS teachers split players by **Counter-Strike team**: `ct` =
Counter-Terrorist side, `t` = Terrorist side (fvossel spells the parts out as
`ct_body/ct_head/t_body/t_head`; keremberke as `ct/cthead/t/thead`; vombit
abbreviates the CT side to `c/ch`).

**In PUBG, the CS team split means nothing and is discarded.** A player model
wearing either side's kit is simply a player. Both teams map onto the same two
AimBuddy targets:

- any `*_body` / whole-player class → **body (0)**
- any `*_head` class → **head (1)**

And the reverse warning, which matters more: **no teacher class encodes
PUBG friend-or-foe.** Nothing in a `ct` or `t` label says "teammate" — in PUBG
everyone the teachers can see, on either CS team, is labelled body/head,
including, potentially, the user's own character and his squadmates. Those two
exceptions are handled outside the teacher mapping, by design:

- **Own character → self (2):** decided by General 3's self votes
  (`own_votes`) plus the look-based own-place rule in `cut_squares.py`. The CS
  teachers *do* fire on the own character (keremberke's high-confidence boxes
  are mostly the own character), which is exactly why the self rule exists and
  why Gate 4 (self-as-enemy) is the first gate watched on every candidate.
- **Squadmates:** protected by the app's runtime colour-disc check (PR #19),
  not by labels. The one training window that shows a legible teammate marker
  (the aUcD revive window) stays excluded from training, so the model is never
  taught that a marked teammate is an enemy.

## 3. Per-teacher mapping tables

### fvossel — YOLO26n, CS:GO

| Raw id | Raw name | AimBuddy target | Note |
|---|---|---|---|
| 0 | none | **dropped** | fvossel's negative/no-person class. Never enters the cache. |
| 1 | ct_body | body (0) | |
| 2 | ct_head | head (1) | |
| 3 | t_body | body (0) | team discarded (§2) |
| 4 | t_head | head (1) | team discarded (§2) |

### keremberke — YOLOv8m, CS:GO

| Raw id | Raw name | AimBuddy target | Note |
|---|---|---|---|
| 0 | ct | body (0) | whole-player box |
| 1 | cthead | head (1) | |
| 2 | t | body (0) | team discarded (§2) |
| 3 | thead | head (1) | team discarded (§2) |

**Floor rule (part of this teacher's mapping in practice):** keremberke boxes
below **0.60** confidence are not mapped at all — `KEREMBERKE_MIN = 0.60` in
the fusion, because below that its boxes are flood noise (shop icons, specks).
The mapping table alone is not sufficient for this teacher; the floor is part
of its rule.

### vombit — YOLO11n, CS2

| Raw id | Raw name | AimBuddy target | Note |
|---|---|---|---|
| 0 | c | body (0) | `c` = the CT side, abbreviated |
| 1 | ch | head (1) | |
| 2 | t | body (0) | team discarded (§2) |
| 3 | th | head (1) | team discarded (§2) |

### sunxds 0.8.1 and 0.8.3 — SunOner PC shooter model

| Raw id | Raw name | AimBuddy target | Note |
|---|---|---|---|
| 0 | player | body (0) | no team split in this model |
| 1 | head | head (1) | |

- 0.8.1 is the primary sunxds voice; 0.8.3 runs as the second voice of the
  **same family** (`--sunxds2`): fusion merges the two (best of the two) into
  one sunxds vote — never two votes for one lineage.
- sunxds heads are also the **head-fill source** for PC training sets whose
  human labels have bodies but no heads (kept at ≥0.30, `PC_HEAD_SCORE`).
- 0.8.3 is never a fine-tune base for a publishable model (its licensing is
  unknown; the Run B line stays private).

## 4. The other two voices (for completeness — not part of the on-disk teacher set above)

| Model | Classes | Mapping | Source of the class list |
|---|---|---|---|
| COCO YOLO11x (downloaded on the pod, not kept in `teachers/`) | 0: person (+79 non-person classes, filtered out) | person → body (0); no head class exists | pretest log 2026-12-01 (loaded from `aimbuddy-model-test/weights/yolo11x.pt`) |
| AimBuddy General 3 v1 (`results/aimbuddy-general-v3/best.pt`) — 6th teacher since the Gen4 round | 0: body · 1: head · 2: self | body → 0, head → 1, **self → 2 (`own_votes`)** | the model's own published profile; the only self-class source |

## 5. Standing rules that travel with this mapping

1. The mapping is applied **at label time** (`label_frames.py`); downstream
   code only ever sees classes 0/1/2.
2. Fusion thresholds are unchanged by this document (sunxds alone 0.25, any
   two shooter voices 0.45, shooter+COCO 0.40/0.35, sunxds-with-help 0.12,
   keremberke floor 0.60, heads ≥0.25, General 3 body 0.45 / head 0.25 /
   self 0.45). No single teacher decides a player alone, except sunxds at
   its bar.
3. The user's 3 PUBG clips are the held-out manual test set. They are never
   labelled into training data — this mapping is never applied to them for
   training, only (via the gate scripts) for scoring.
