"""Tests for working out the turret camera's position."""

import unittest

import numpy as np

from vision import calib
from vision.camera import Intrinsics
from vision.geometry import turret_mount

INTR = Intrinsics.from_hfov(640, 480, 70.0)
TRUE = np.array([70.0, 12.0, 450.0, 38.0, -4.0, 2.5])
SPOTS = [(250, 0, -74, 0), (320, 60, -74, 20), (220, -80, -74, -20), (300, -30, -40, 0), (380, 40, -74, 10)]


def samples(spots, noise=0.0, seed=1):
    rng = np.random.default_rng(seed)
    return [dict(pixel=calib.pixel_of(TRUE, (x, y, z), b, INTR) + rng.normal(0, noise, 2) if noise else
                 calib.pixel_of(TRUE, (x, y, z), b, INTR), arm=(x, y, z), base=b, intr=INTR)
            for x, y, z, b in spots]


class Calib(unittest.TestCase):
    def test_default_matches_the_guess_in_geometry(self):
        self.assertLess(np.abs(calib.mount(calib.default_params()).T - turret_mount()).max(), 1e-9)

    def test_params_round_trip(self):
        np.testing.assert_allclose(calib.params_from(calib.mount(TRUE)), TRUE, atol=1e-6)

    def test_fit_finds_the_camera_from_five_fruit(self):
        p, px, mm = calib.fit(samples(SPOTS, noise=1.5))
        self.assertLess(px, 4.0)
        new = samples([(280, 20, -74, 0), (340, -50, -74, 15)])
        self.assertLess(calib.errors(p, new)[1], 8.0)

    def test_one_fruit_fixes_the_tilt(self):
        before = calib.errors(calib.default_params(), samples(SPOTS[:1]))[1]
        p, px, mm = calib.fit(samples(SPOTS[:1]))
        self.assertGreater(before, 100.0)
        self.assertLess(mm, 5.0)
        self.assertAlmostEqual(p[3], TRUE[3], delta=3.0)


if __name__ == "__main__":
    unittest.main()
