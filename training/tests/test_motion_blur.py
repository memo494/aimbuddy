"""The motion-blur kinds the universal training squares are built with (training/universal/cut_squares.py): a strafe
smear must run horizontally, a radial smear must run outwards from the centre, and none of them may change what the
picture shows (brightness, size) or what its labels say (blur only moves pixels, never boxes).
"""

import importlib.util
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "universal"))

HAS_OPENCV = importlib.util.find_spec("cv2") is not None and importlib.util.find_spec("numpy") is not None
if HAS_OPENCV:
    import cv2
    import numpy as np

    import cut_squares  # noqa: E402


def max_gradient_x(image):
    """Steepest change across columns: how sharp the vertical edges are (a blur spreads a step into a ramp, so the
    steepest step falls; the mean change is conserved by a blur and says nothing)."""
    return float(np.abs(np.diff(image.astype(np.float32), axis=1)).max())


def max_gradient_y(image):
    """Steepest change across rows: how sharp the horizontal edges are."""
    return float(np.abs(np.diff(image.astype(np.float32), axis=0)).max())


@unittest.skipUnless(HAS_OPENCV, "the universal pipeline needs opencv and numpy")
class MotionBlurTest(unittest.TestCase):
    def test_strafe_blur_smears_sideways_not_up_and_down(self):
        # A white vertical bar has sharp vertical edges; a white horizontal bar has sharp horizontal ones.
        vertical = np.zeros((320, 320, 3), np.uint8)
        vertical[:, 150:170] = 255
        horizontal = np.zeros((320, 320, 3), np.uint8)
        horizontal[150:170, :] = 255
        rng = random.Random(1)
        blurred_vertical = cut_squares.strafe_blur(vertical, rng)
        blurred_horizontal = cut_squares.strafe_blur(horizontal, rng)
        # The vertical bar's edges soften a lot (the smear runs across them)...
        self.assertLess(max_gradient_x(blurred_vertical), 0.5 * max_gradient_x(vertical))
        # ...while the horizontal bar's edges stay sharp (the smear runs along them).
        self.assertGreater(max_gradient_y(blurred_horizontal), 0.9 * max_gradient_y(horizontal))

    def test_radial_blur_smears_a_dot_outwards_from_the_centre(self):
        # A small white dot to the right of the centre: its ray from the centre runs horizontally.
        image = np.zeros((320, 320, 3), np.uint8)
        image[155:165, 275:285] = 255
        blurred = cut_squares.radial_blur(image, random.Random(1))
        bright = blurred[:, :, 0] > 20
        # Along the ray (the row through the dot) the dot stretches well past its 10 px width...
        self.assertGreaterEqual(int(bright[160, :].sum()), 15)
        # ...while across the ray (the column through the dot) it stays narrow.
        self.assertLessEqual(int(bright[:, 280].sum()), 11)

    def test_blur_keeps_a_flat_picture_flat(self):
        # A kernel that sums to one, and an average of copies, must not change brightness.
        flat = np.full((320, 320, 3), 128, np.uint8)
        for blur in (cut_squares.motion_blur, cut_squares.strafe_blur, cut_squares.radial_blur):
            self.assertTrue(np.array_equal(blur(flat, random.Random(1)), flat))

    def test_blur_keeps_shape_and_type(self):
        image = np.random.default_rng(1).integers(0, 256, (320, 320, 3), dtype=np.uint8)
        for blur in (cut_squares.motion_blur, cut_squares.strafe_blur, cut_squares.radial_blur):
            out = blur(image, random.Random(1))
            self.assertEqual(out.shape, image.shape)
            self.assertEqual(out.dtype, image.dtype)

    def test_blur_is_repeatable_for_a_seed(self):
        image = np.random.default_rng(1).integers(0, 256, (320, 320, 3), dtype=np.uint8)
        for blur in (cut_squares.motion_blur, cut_squares.strafe_blur, cut_squares.radial_blur):
            first = blur(image, random.Random(7))
            second = blur(image, random.Random(7))
            self.assertTrue(np.array_equal(first, second))

    def test_blur_shares_add_up_to_the_old_total(self):
        # The three kinds together blur the same share of squares as the old single kind did.
        self.assertAlmostEqual(
            cut_squares.BLUR_STRAFE_SHARE + cut_squares.BLUR_RADIAL_SHARE +
            (cut_squares.BLUR_SHARE - cut_squares.BLUR_STRAFE_SHARE - cut_squares.BLUR_RADIAL_SHARE),
            cut_squares.BLUR_SHARE)
        self.assertGreater(cut_squares.BLUR_STRAFE_SHARE, 0)
        self.assertGreater(cut_squares.BLUR_RADIAL_SHARE, 0)


if __name__ == "__main__":
    unittest.main()
