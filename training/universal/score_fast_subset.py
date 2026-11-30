"""Scores an exported model on the human-labelled test splits of the four PC sets, on the fast subset: the same app
squares as score_pc_tests.py, but each square also scored after a horizontal strafe blur and after a radial
camera-pan blur, the two kinds of motion a fast target or a fast turn puts on the picture.

The headline recall on clean squares hides how bad the fast frames are, so the blurred squares are reported
separately: recall at the app's default score (0.5) and at 0.3, other boxes per square, and AP50, for clean,
strafe-blurred and radial-blurred squares, per set and overall. The blur is the same code the training squares are
built with (cut_squares.py), at a fixed seed, so the measurement repeats exactly.

Usage: score_fast_subset.py <folder with the PC sets> <model folder> [<model folder> ...]
"""
import pathlib
import random
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))   # python -I leaves the script's folder off the path
from app_detector import AppDetector, iou  # noqa: E402
from cut_squares import radial_blur, strafe_blur  # noqa: E402
from score_pc_tests import SETS, squares_of  # noqa: E402

SEED = 20261130


def ap50(records, truth_total):
    """Average precision at IoU 0.5 from (score, matched) records, strongest first."""
    if not records or truth_total == 0:
        return 0.0
    records = sorted(records, key=lambda r: -r[0])
    hits = np.cumsum([r[1] for r in records])
    precision = hits / np.arange(1, len(records) + 1)
    recall = hits / truth_total
    total = 0.0
    for level in np.linspace(0, 1, 101):
        reached = precision[recall >= level]
        total += (reached.max() if len(reached) else 0.0) / 101
    return total


def score_variant(detector, root, person_classes, variant, rng):
    """People, squares, (found share, other boxes per square) at 0.5 and at 0.3, and AP50, for one variant.

    variant is "clean", "strafe" or "radial"; the blurred variants smear each square before the model sees it.
    """
    records = []   # (score, matched a person) for every body box
    truth_total = 0
    squares = 0
    for image_path in sorted((root / "test" / "images").glob("*.jpg")):
        for square, truth in squares_of(image_path, person_classes):
            if variant == "strafe":
                square = strafe_blur(square, rng)
            elif variant == "radial":
                square = radial_blur(square, rng)
            squares += 1
            truth_total += len(truth)
            taken = [False] * len(truth)
            for box in detector.detect(square):   # strongest first
                best, best_iou = -1, 0.5
                for k, person in enumerate(truth):
                    overlap = iou(box, person)
                    if not taken[k] and overlap >= best_iou:
                        best, best_iou = k, overlap
                if best >= 0:
                    taken[best] = True
                records.append((box[4], best >= 0))

    def at(threshold):
        kept = [r for r in records if r[0] >= threshold]
        found = sum(r[1] for r in kept)
        return found / max(truth_total, 1), (len(kept) - found) / max(squares, 1)

    return truth_total, squares, at(0.5), at(0.3), ap50(records, truth_total)


def main():
    """Scores every model folder given on every set, clean and blurred side by side."""
    data_root = pathlib.Path(sys.argv[1])
    variants = ("clean", "strafe", "radial")
    for name, (folder, classes) in SETS.items():
        for model_folder in sys.argv[2:]:
            detector = AppDetector(model_folder)
            line = f"{name:8s} {pathlib.Path(model_folder).name:18s}"
            for variant in variants:
                rng = random.Random(SEED)
                people, squares, (r50, f50), (r30, f30), ap = score_variant(
                    detector, data_root / folder, classes, variant, rng)
                line += (f" | {variant:6s} people {people:5d} sq {squares:5d} "
                         f">=0.5 {100 * r50:5.1f}% other/sq {f50:.3f} "
                         f">=0.3 {100 * r30:5.1f}% other/sq {f30:.3f} AP50 {100 * ap:5.1f}")
            print(line, flush=True)


if __name__ == "__main__":
    main()
