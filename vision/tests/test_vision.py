"""Run from the project root:  python3 -m unittest discover -s vision/tests -t ."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from vision import detect as det
from vision.camera import Intrinsics
from vision.geometry import (CameraToArm, base_angle_to, deproject, look_at, project,
                             turret_mount)


def scene(peppers, size=(480, 640), bg=(40, 100, 40)):
    img = np.full((*size, 3), bg, np.uint8)
    for center, axes, bgr in peppers:
        cv2.ellipse(img, center, axes, 0, 0, 360, bgr, -1)
    return img


RED, YELLOW, ORANGE = (30, 30, 200), (40, 210, 230), (20, 120, 240)


class Detect(unittest.TestCase):
    def test_finds_each_color_at_its_center(self):
        img = scene([((150, 200), (40, 55), RED), ((350, 220), (35, 50), YELLOW),
                     ((520, 300), (40, 50), ORANGE)])
        found = {d.color: d for d in det.detect(img)}
        self.assertEqual(set(found), {"red", "yellow", "orange"})
        for color, (u, v) in (("red", (150, 200)), ("yellow", (350, 220)), ("orange", (520, 300))):
            self.assertAlmostEqual(found[color].center_px[0], u, delta=2)
            self.assertAlmostEqual(found[color].center_px[1], v, delta=2)

    def test_ignores_small_and_thin_blobs(self):
        img = scene([((100, 100), (8, 8), RED)])                         # speck
        cv2.rectangle(img, (300, 50), (310, 400), RED, -1)                # stem-like strip
        self.assertEqual(det.detect(img), [])

    def test_leaves_are_not_peppers(self):
        img = scene([((200, 200), (60, 25), (30, 140, 50))])
        self.assertEqual(det.detect(img), [])

    def test_depth_is_median_inside_pepper(self):
        img = scene([((200, 200), (50, 60), RED)])
        depth = np.full(img.shape[:2], 0.9, np.float32)
        depth[150:250, 160:240] = 0.5
        depth[195:205, 195:205] = 0.0                     # a hole in the depth image
        (d,) = det.detect(img, depth)
        self.assertAlmostEqual(d.depth_m, 0.5, places=3)

    def test_out_of_range_depth_is_skipped(self):
        img = scene([((200, 200), (50, 60), RED)])
        self.assertEqual(det.detect(img, np.full(img.shape[:2], 3.0, np.float32)), [])


class Geometry(unittest.TestCase):
    intr = Intrinsics(640, 480, 600, 600, 320, 240)

    def test_center_pixel_is_straight_ahead(self):
        np.testing.assert_allclose(deproject(320, 240, 0.7, self.intr), [0, 0, 0.7])

    def test_project_round_trip(self):
        p = deproject(100, 400, 0.62, self.intr)
        np.testing.assert_allclose(project(p, self.intr), (100, 400))

    def test_look_at_points_camera_at_target(self):
        eye, target = np.array([-100, 90, 330.0]), np.array([250, 0, -144.0])
        T = look_at(eye, target)
        np.testing.assert_allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(T[:3, :3]), 1.0)       # proper rotation
        dist_m = np.linalg.norm(target - eye) / 1000
        np.testing.assert_allclose(CameraToArm(T, False).to_arm([0, 0, dist_m]), target, atol=1e-9)

    def test_image_down_is_arm_down_when_level(self):
        T = look_at([0, 0, 0], [1000, 0, 0])            # level, looking along +x
        c = CameraToArm(T, False)
        self.assertLess(c.to_arm([0, 0.1, 1])[2], 0)    # lower in image -> lower z
        self.assertLess(c.to_arm([0.1, 0, 1])[1], 0)    # right in image -> -y (right of +x)

    def test_save_load(self):
        T = look_at([1, 2, 300], [200, 0, 0])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.json"
            CameraToArm(T, False).save(p)
            back = CameraToArm.load(p)
        self.assertTrue(back.measured)
        np.testing.assert_allclose(back.T, T, atol=1e-6)


class TurretCamera(unittest.TestCase):
    """The D455 rides on the turret: 19 in up, centred behind the arm."""

    def test_camera_sits_above_turret_behind_arm(self):
        T = turret_mount(above_turret_mm=483, behind_mm=60, tilt_down_deg=45)
        np.testing.assert_allclose(T[:3, 3], [-60, 0, 78 + 483])

    def test_tilt_sets_view_direction(self):
        c = CameraToArm(turret_mount(483, 60, tilt_down_deg=45), False)
        d = c.to_turret([0, 0, 1]) - c.to_turret([0, 0, 0])      # lens axis, per mm
        np.testing.assert_allclose(d / np.linalg.norm(d), [np.sqrt(.5), 0, -np.sqrt(.5)], atol=1e-9)

    def test_centre_of_picture_is_straight_ahead_of_arm(self):
        c = CameraToArm(turret_mount(483, 60, 60), False)
        self.assertAlmostEqual(c.to_arm([0, 0, 0.5])[1], 0.0)    # y = 0: on the arm's line

    def test_base_rotation_turns_camera_with_it(self):
        c = CameraToArm(turret_mount(483, 60, 60), False)
        p0 = c.to_arm([0.05, 0.02, 0.6], base_deg=0)
        p90 = c.to_arm([0.05, 0.02, 0.6], base_deg=90)
        np.testing.assert_allclose(p90, [-p0[1], p0[0], p0[2]], atol=1e-9)   # +90 about z
        self.assertAlmostEqual(base_angle_to(c.to_arm([0, 0, 0.6], base_deg=30)), 30.0)

    def test_placeholder_used_without_file(self):
        with tempfile.TemporaryDirectory() as d:
            c = CameraToArm.load(Path(d) / "missing.json")
        self.assertFalse(c.measured)
        self.assertGreater(c.to_arm([0, 0, 0.6])[0], 0)          # sees in front of the arm


class Aim(unittest.TestCase):
    def test_aim_deg(self):
        from detect_peppers import aim_deg
        intr = Intrinsics(640, 480, 320, 320, 320, 240)
        self.assertEqual(aim_deg(320, 240, intr), (0.0, 0.0))
        r, dn = aim_deg(640, 0, intr)                 # right edge, top
        self.assertAlmostEqual(r, 45.0)
        self.assertLess(dn, 0)


if __name__ == "__main__":
    unittest.main()


class TableTrick(unittest.TestCase):
    def test_pixel_back_to_the_same_point(self):
        from vision.geometry import on_plane, rot_z
        intr = Intrinsics.d455_default()
        c2a = CameraToArm(turret_mount(), measured=False)
        for base in (0.0, 30.0, -30.0):
            for p in ((300.0, 0.0, -74.0), (380.0, -120.0, -9.0), (220.0, 90.0, -109.0)):
                turret = rot_z(-base) @ np.array(p)
                T = np.linalg.inv(c2a.T)
                cam = (T[:3, :3] @ turret + T[:3, 3]) / 1000.0
                u, v = project(cam, intr)
                got = on_plane(u, v, intr, c2a, p[2], base)
                np.testing.assert_allclose(got, p, atol=1e-6)

    def test_above_horizon_gives_none(self):
        from vision.geometry import on_plane
        intr = Intrinsics.d455_default()
        c2a = CameraToArm(look_at([0, 0, 500], [1000, 0, 500]), measured=False)  # level camera
        self.assertIsNone(on_plane(640, 100, intr, c2a, -144.0))
