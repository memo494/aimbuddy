# AimBuddy General 3 v1 — TFLite export notes

Source (read-only): `~/workspace/aimbuddy-retrain/results/aimbuddy-general-v3/best.pt`
(5,428,286 B, YOLO26n, 256 px, 3 classes body/head/self). This is a NEW export of the
EXISTING v1 weights, not a retrain. Work dir: `~/workspace/aimbuddy-tflite/`.

## What was produced

| File | Size | SHA-256 | What it is |
|---|---|---|---|
| `model.tflite` (= `tflite_tf/best_float16.tflite`) | 4,922,196 B | `a9bda899…67760a` | **FP16 model (TF-converter route)** — FP32 input/output, FP16 weights. **The deliverable.** |
| `model.json` | 339 B | `9eed11f3…4f052` | Profile for the app: roles body/head/ignore, inputSize 256, endToEnd false, normalizedCoordinates false. |
| `aim-buddy-general-v3-tflite.zip` | 4,484,952 B | — | **Local-import package**: `model.tflite` + `model.json` (Models screen → import .zip). |
| `tflite_fp16/best_float32.tflite` | 9,689,656 B | `ca67c991…e137` | FP32 model (onnx2tf flatbuffer_direct). Verified twin of the NCNN model; fallback. |
| `tflite_fp16/best_float16.tflite` | 4,898,232 B | `cfbd08f8…f154` | All-FP16 model (onnx2tf flatbuffer_direct). **DO NOT USE** — see below. |
| `best.onnx` | 9,713,023 B | — | Raw ONNX export, output [1,7,1344] (channels-first, NMS-free). |

## Why the raw layout, not end-to-end

Ultralytics 8.4's default ONNX export (`nms=False`) emits the YOLO26 end-to-end
head: output [1,300,6] with TopK/ReduceMax/GatherElements inside the graph. The
published NCNN model is the RAW output [7,1344] (4 box rows cx/cy/w/h + 3 class
rows) — because the exporter disables the end-to-end branch for NCNN. Exporting
with `nms=None` gives the raw layout, matching the NCNN sibling exactly and
keeping the same C++ decode + NMS path in the app.

The raw graph is also the most GPU-friendly form: it contains NO TopK, Gather,
ReduceMax or Mod. The end-to-end form would have added those, and they are not
GPU-delegate ops.

## The FP16 trap (all-FP16 vs proper FP16)

onnx2tf's default `flatbuffer_direct` path writes EVERYTHING as FP16 — input,
activations and output. That model fails to allocate in the LiteRT interpreter:
`conv.cc: input_type == kTfLiteFloat32 || ... was not true` (the CPU reference
kernels take no FP16 conv input). The app's CPU TFLite detector would fail to
load it too, and the pipeline's CPU-vs-GPU parity gate needs the CPU detector.
So the all-FP16 file is unusable — do not ship it.

The proper FP16 model comes from the TF-converter route (`onnx2tf
--tflite_backend tf_converter -ett float16`): FP32 input/output, FP16 weights.
CPU runs it (weights dequantized to FP32 at load); the GPU delegate runs the
FP16 weights natively. That is `tflite_tf/best_float16.tflite`.

## GPU-delegate op check (deliverable FP16 model; same graph as its FP32 twin)

633 nodes: 208 DEQUANTIZE (FP16 weights unpacked at load — not per-frame work;
the GPU delegate reads FP16 constants natively) + 425 compute nodes. On the
LiteRT GPU delegate's documented supported list (Google AI Edge docs, "GPU
delegates for LiteRT"):

- Supported, documented: CONV_2D 94, DEPTHWISE_CONV_2D 8, LOGISTIC 88, MUL 91,
  ADD 22, SUB 2, PAD 7, MAX_POOL_2D 3, CONCATENATION 23, RESHAPE 12, SOFTMAX 2,
  STRIDED_SLICE 26 = 378 nodes. SiLU is LOGISTIC+MUL (both supported) — no
  fused SILU op. All the heavy compute (every convolution) is covered.
- NOT on the docs' short list (44 nodes): TRANSPOSE 38, BATCH_MATMUL 4,
  RESIZE_NEAREST_NEIGHBOR 2. Layout/shape ops; the delegate implementation
  supports most of them, but the docs do not guarantee them — the phone is the
  final proof (the delegate logs a warning per op it cannot take; the app's
  LiteRT detector even has a `LiteRtCompiledModelIsNonCpuFullyAccelerated`
  check, and the pipeline's timing gate measures GPU vs CPU).
- Nothing in the graph is a known-unsupported op (no TopK, Gather, ReduceMax).

(The flatbuffer_direct FP32 twin has the same compute with slightly different
glue: SLICE 24 instead of STRIDED_SLICE 26, TRANSPOSE 24 instead of 38.)

## Parity vs the NCNN model (570 merged-pubg test frames, gate's own math)

Raw tensors (40 frames): FP32 twin max abs diff 0.00234 (mean 0.000723);
FP16 max abs diff 1.64 (mean 0.785) — FP16 weight rounding on box coords up
to ~300, correlation still 1.000000. Detections are what matter, and they are
identical. Decoded + scored (clean/strafe/radial):

| variant | NCNN recall@0.5 / AP50 | FP32 recall@0.5 / AP50 | FP16 recall@0.5 / AP50 |
|---|---|---|---|
| clean | 0.544 / 0.659 | 0.544 / 0.659 | 0.544 / 0.659 |
| strafe | 0.503 / 0.629 | 0.507 / 0.637 | 0.509 / 0.637 |
| radial | 0.547 / 0.652 | 0.544 / 0.654 | 0.544 / 0.654 |

Differences ≤ 0.008 (rounding-level). These full-frame numbers are lower than
the 781-square gate (0.683 / 0.751) because full 640px frames resized to 256
make people smaller — the DELTA between the two models is what matters, and it
is ~0. Note: this frame set has 0 labelled own-character squares, so the
self-as-enemy rate could not be compared here (it was 0/0 for both).

FP32 vs ONNX on the same random input: max abs diff 0.0017, corr 1.000000.
FP16 vs ONNX: max abs diff 0.73, mean 0.017, corr 1.000000.

## How it reaches the app (verified from the code)

- **Local import (Models screen):** a .zip with ONE model: `model.tflite` +
  `model.json` (same stem). `ModelZipImporter` extracts them to
  `<modelId>.tflite` + `<modelId>.json`. No store change needed to try it.
- **Store:** add an entry to `model/index.json` with `tflite: {path, size,
  sha256}` + `profile: {path, size, sha256}` (same shape as pubg-mobile-v26n /
  valorant-256-v26n / yolo26n-pose). NOT done — the store step is the user's
  decision. No PR opened.
- The pipeline loads a `.tflite` model through TFLiteDetector (CPU/XNNPACK)
  AND attempts LiteRtGpuDetector; the parity gate compares raw outputs and
  times both before using the GPU. PR #22's backend switch (Automatic / CPU /
  GPU) applies to `.tflite` models.

## Environment (installed locally, venv `~/workspace/aimbuddy-tflite/venv`, ~3.2 GB)

torch 2.15.0+cpu, ultralytics 8.4.226, onnx 1.23.2, onnxruntime 1.32.0,
ncnn 1.0.20261020, ai-edge-litert 2.4.1, onnx2tf 2.6.9, tensorflow-cpu 2.22.0,
tf-keras 2.22.0. Nothing existed locally before; the retrain pipeline ran on
RunPod, not here. /tmp is a 512 MB tmpfs — pip needed TMPDIR under home.

Dead ends (for the record):
- `onnx2tflite`: not on PyPI; GitHub clone blocked (git egress has no GitHub
  credentials in this shell).
- `tflite-runtime`: no Python 3.12 wheel (ai-edge-litert used instead).
- ultralytics `format='tflite'` is deprecated in 8.4.226 (redirects to
  'litert'), and the litert format does NOT support FP16 (quantize=16).
- The 781-square gate set is not on disk locally (only the 570 full test
  frames); parity was run on those 570 frames instead.
