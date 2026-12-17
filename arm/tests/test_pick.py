import unittest

from arm import ik, pick


class Pick(unittest.TestCase):
    def test_look_pose_is_safe(self):
        self.assertFalse(ik.hits_something(pick.LOOK_POSE))
        self.assertTrue(ik.within(pick.LOOK_POSE, ik.default_limits()))

    def test_home_to_look_has_a_safe_order(self):
        home = dict(base=0, shoulder=0, elbow=0, wrist=0)
        self.assertEqual(sorted(pick.safe_order(home, pick.LOOK_POSE)), ["elbow", "shoulder", "wrist"])

    def test_approach_ends_on_the_fruit_along_the_hand(self):
        target = (300.0, 60.0, -59.0)                 # orange on a 50 mm stand
        plan = pick.plan_grasp(*target)
        at = ik.forward(plan["approach"][plan["i_target"]])
        for a, b in zip(at, target):
            self.assertAlmostEqual(a, b, places=6)
        first = ik.forward(plan["approach"][0])
        d = pick.hand_dir(target[0], target[1], plan["pitch"])
        back = [t - f for t, f in zip(target, first)]
        dist = sum(v * v for v in back) ** 0.5
        self.assertGreaterEqual(dist, pick.MIN_APPROACH_MM - 1e-6)
        for bv, dv in zip(back, d):                   # run-in is along the hand
            self.assertAlmostEqual(bv / dist, dv, places=6)
        self.assertAlmostEqual(ik.forward(plan["lift"])[2], target[2] + pick.LIFT_MM, places=6)

    def test_every_waypoint_is_clear(self):
        plan = pick.plan_grasp(320.0, -80.0, -9.0)
        for pose in plan["approach"] + [plan["lift"]]:
            self.assertFalse(ik.hits_something(pose))

    def test_fruit_flat_on_bench_is_refused(self):
        with self.assertRaises(ik.Unreachable):       # bottom finger would hit the bench
            pick.plan_grasp(300.0, 0.0, -144.0 + 35.0)


if __name__ == "__main__":
    unittest.main()
