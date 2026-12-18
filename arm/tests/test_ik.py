"""Tests for the IK: angles land the hand on the point, no collisions."""

import itertools
import unittest

from arm import ik


def hud(sh=0.0, el=0.0, wr=0.0):
    return {"shoulder": ik.HUD_A1 + sh, "elbow": ik.HUD_A2 - ik.HUD_A1 + el, "wrist": wr - ik.HUD_A2}


class IK(unittest.TestCase):
    def test_lengths_match_cad(self):
        self.assertAlmostEqual(ik.L1, 165.0, delta=0.1)
        self.assertAlmostEqual(ik.L2, 125.0, delta=0.1)
        self.assertAlmostEqual(ik.HUD_A1, 32.3, delta=0.1)
        self.assertAlmostEqual(ik.HUD_A2, -45.0, delta=0.2)

    def test_zeros_are_straight_and_level(self):
        x, y, z = ik.forward({})
        self.assertAlmostEqual(x, ik.L1 + ik.L2 + ik.L3)
        self.assertAlmostEqual(z, ik.SHOULDER[1])

    def test_home_pose(self):
        x, y, z = ik.forward(ik.HOME_POSE)
        self.assertAlmostEqual(x, ik.GRASP_X)
        self.assertAlmostEqual(y, 0)
        self.assertAlmostEqual(z, 106)
        angles, pitch = ik.solve(ik.GRASP_X, 0, 106)
        self.assertEqual(pitch, 0)
        for j, a in angles.items():
            self.assertAlmostEqual(a, ik.HOME_POSE[j], places=6)

    def test_round_trip_over_the_workspace(self):
        n = 0
        for x, y, z in itertools.product(range(150, 451, 50), range(-200, 201, 100),
                                         range(-100, 301, 50)):
            try:
                angles, _ = ik.solve(x, y, z)
            except ik.Unreachable:
                continue
            n += 1
            for got, want in zip(ik.forward(angles), (x, y, z)):
                self.assertAlmostEqual(got, want, places=6)
            self.assertTrue(ik.within(angles, ik.default_limits()))
            self.assertFalse(ik.hits_something(angles))
        self.assertGreater(n, 50)

    def test_base_turns_toward_target(self):
        angles, _ = ik.solve(200, 200, 150)
        self.assertAlmostEqual(angles["base"], 45)

    def test_home_is_clear(self):
        self.assertFalse(ik.hits_something(ik.HOME_POSE))

    def test_folding_back_hits_camera_pillar(self):
        self.assertTrue(ik.hits_pillar(hud(73, 60)))
        self.assertFalse(ik.hits_pillar(hud(73, -30)))

    def test_floor_is_riser_near_base(self):
        self.assertEqual(ik.floor_z(0, 0), ik.RISER[3])
        self.assertEqual(ik.floor_z(300, 0), ik.BENCH_Z)

    def test_low_reach_near_base_refused(self):
        with self.assertRaises(ik.Unreachable):
            ik.solve(150, 0, 0)

    def test_too_far(self):
        with self.assertRaises(ik.Unreachable):
            ik.solve(800, 0, 100)

    def test_fixed_pitch(self):
        angles, pitch = ik.solve(300, 0, 50, pitch=-30)
        self.assertEqual(pitch, -30)
        self.assertAlmostEqual(angles["shoulder"] + angles["elbow"] + angles["wrist"], -30)


if __name__ == "__main__":
    unittest.main()
