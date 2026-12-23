"""Frame selection checks. Run next to capture.py in the speech worker environment."""

import unittest

import numpy as np
from capture import CLIP_FRAMES, EXTRA_FRAMES, keep_frames


class FrameSelection(unittest.TestCase):
    def test_trim_opening_and_long_pauses_on_the_same_clock(self):
        quiet = np.zeros(CLIP_FRAMES + EXTRA_FRAMES, dtype=bool)
        quiet[:17] = True
        quiet[37:65] = True
        quiet[110:117] = True
        keep = keep_frames(quiet)
        self.assertEqual(len(keep), CLIP_FRAMES)
        self.assertEqual(keep[0], 15)
        self.assertEqual(keep[-1], CLIP_FRAMES + 35 - 1)
        self.assertEqual(np.sum((keep >= 37) & (keep < 65)), 8)
        self.assertTrue(set(range(110, 117)).issubset(keep))

    def test_never_drop_speech_and_always_return_a_full_clip(self):
        size = CLIP_FRAMES + EXTRA_FRAMES
        rng = np.random.default_rng(42)
        for p in (0.0, 0.5, 0.9, 1.0):
            for _ in range(50):
                quiet = rng.random(size) < p
                keep = keep_frames(quiet)
                self.assertEqual(len(keep), CLIP_FRAMES)
                self.assertTrue(np.all(np.diff(keep) > 0))
                removed = np.setdiff1d(np.arange(keep[-1] + 1), keep)
                self.assertTrue(quiet[removed].all())


if __name__ == "__main__":
    unittest.main()
