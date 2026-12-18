"""Tests for grasp planning and safe joint order."""

import unittest

from arm import ik, pick, wristcam
from arm.calibration import default_calibration
from arm.motion import Arm
from arm.pwm import FakeDriver


class Pick(unittest.TestCase):
    def test_look_pose_is_safe(self):
        self.assertFalse(ik.hits_something(pick.LOOK_POSE))
        self.assertTrue(ik.within(pick.LOOK_POSE, ik.default_limits()))

    def test_home_to_look_has_a_safe_order(self):
        home = {j: ik.HOME_POSE[j] for j in pick.ARM_JOINTS}
        self.assertEqual(sorted(pick.safe_order(home, pick.LOOK_POSE)), ["elbow", "shoulder", "wrist"])

    def test_every_look_can_be_reached_and_turned_to(self):
        poses = [{j: ik.HOME_POSE[j] for j in pick.ARM_JOINTS}] + [pick.look_pose(b) for b in pick.LOOK_BASES]
        for a in poses:
            for b in poses:
                if a != b and not pick.straight_ok(a, b, ik.default_limits()):
                    pick.safe_order(a, b)

    def test_grasp_keeps_the_hand_angle_close_to_the_one_asked_for(self):
        got = pick.plan_grasp(342, -22, 85, pitch=-30)["pitch"]
        self.assertEqual(got, -30)

    def test_joints_move_together(self):
        arm = Arm(FakeDriver(), default_calibration(), sleep=lambda s: None)
        for j in pick.ARM_JOINTS:
            arm.home(j)
        seen = []
        arm.sleep = lambda s: seen.append(dict(arm.angles))
        goal = dict(ik.HOME_POSE, base=20.0, shoulder=ik.HUD_A1 + 10)
        arm.move_together({j: goal[j] for j in pick.ARM_JOINTS})
        mid = seen[len(seen) // 2 - 1]
        self.assertAlmostEqual(mid["base"], 10.0)
        self.assertAlmostEqual(mid["shoulder"], ik.HUD_A1 + 5)
        self.assertAlmostEqual(arm.angles["base"], 20.0)

    def test_approach_ends_on_the_fruit_along_the_hand(self):
        target = (300.0, 60.0, -59.0)
        plan = pick.plan_grasp(*target)
        at = ik.forward(plan["approach"][plan["i_target"]])
        for a, b in zip(at, target):
            self.assertAlmostEqual(a, b, places=6)
        first = ik.forward(plan["approach"][0])
        d = pick.hand_dir(target[0], target[1], plan["pitch"])
        back = [t - f for t, f in zip(target, first)]
        dist = sum(v * v for v in back) ** 0.5
        self.assertGreaterEqual(dist, pick.MIN_APPROACH_MM - 1e-6)
        for bv, dv in zip(back, d):
            self.assertAlmostEqual(bv / dist, dv, places=6)
        self.assertAlmostEqual(ik.forward(plan["lift"])[2], target[2] + pick.LIFT_MM, places=6)

    def test_every_waypoint_is_clear(self):
        plan = pick.plan_grasp(320.0, -80.0, -9.0)
        for pose in plan["approach"] + [plan["lift"]]:
            self.assertFalse(ik.hits_something(pose))

    def test_fruit_flat_on_bench_is_refused(self):
        with self.assertRaises(ik.Unreachable):
            pick.plan_grasp(300.0, 0.0, -144.0 + 35.0)


if __name__ == "__main__":
    unittest.main()


class WristCam(unittest.TestCase):
    class Intr:
        width, height, fx, fy, cx, cy = 1280, 720, 985.0, 985.0, 640.0, 360.0

    def test_lens_at_cad_position_at_home(self):
        o, right, down, fwd = wristcam.cam_pose(ik.HOME_POSE)
        for a, b in zip(o, (220.5, 0.0, 148.5)):
            self.assertAlmostEqual(a, b, places=6)
        self.assertAlmostEqual(fwd[0], 1.0)

    def test_look_pose_centres_the_fruit(self):
        target = (300.0, -10.0, -29.0)
        look = wristcam.look_pose(target)
        u, v = wristcam.project(target, look, self.Intr)
        self.assertAlmostEqual(u, self.Intr.cx, places=3)
        self.assertAlmostEqual(v, self.Intr.cy, places=3)
        self.assertFalse(ik.hits_something(look))

    def test_correction_puts_the_hand_line_through_the_fruit(self):
        true, est, pitch = (320.0, -40.0, -29.0), (300.0, -10.0, -29.0), None
        for _ in range(3):
            look = wristcam.look_pose(est, pitch)
            pitch = wristcam._hand_pitch(look)
            est = wristcam.corrected(est, look, wristcam.project(true, look, self.Intr), self.Intr)
        d = pick.hand_dir(est[0], est[1], pitch)
        off = [t - e for t, e in zip(true, est)]
        along = sum(a * b for a, b in zip(off, d))
        side = sum((o - along * k) ** 2 for o, k in zip(off, d)) ** 0.5
        self.assertLess(side, 2.0)
