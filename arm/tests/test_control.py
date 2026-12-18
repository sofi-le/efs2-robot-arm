"""Tests for the browser control panel's robot side, in fake mode."""

import argparse
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

import control
from arm import ik
from arm.calibration import DEFAULT_PATH, Calibration
from vision.camera import Frame, Intrinsics
from vision.live import static_file


class View:
    def __init__(self):
        self.lines = []

    def show(self, *a, **k):
        pass

    def say(self, msg):
        self.lines.append(msg)

    def set(self, **k):
        pass


class Cam:
    """One orange-ish blob in a fixed spot."""

    def read(self):
        time.sleep(0.02)
        img = np.full((480, 640, 3), (60, 60, 60), np.uint8)
        img[200:260, 300:360] = (0, 140, 255)
        return Frame(img, None, Intrinsics.from_hfov(640, 480, 70.0))

    def close(self):
        pass


def make():
    args = argparse.Namespace(fake=True, file=DEFAULT_PATH, colors="orange", oranges=False, yolo=None,
                              stand=80.0, fruit=70.0)
    r = control.Robot(args, View())
    r.arm.step_delay_s = 0.0
    return r


def wait(r, timeout=20):
    end = time.time() + timeout
    while r.busy and time.time() < end:
        time.sleep(0.02)
    return r.busy is None


class Control(unittest.TestCase):
    def test_needs_power_before_moving(self):
        r = make()
        self.assertIn("error", r.post("/api/action", {"name": "home"}))

    def test_power_on_homes_every_joint(self):
        r = make()
        r.post("/api/action", {"name": "power on"})
        self.assertTrue(wait(r))
        self.assertTrue(r.powered)
        self.assertTrue(all(v is not None for v in r.arm.angles.values()))

    def test_swapped_plugs_run_the_joint_backwards(self):
        r = make()
        r.arm.angles["elbow"] = -80.0
        a = r.swapped()["elbow"]
        r.arm.angles["elbow"] = -70.0
        self.assertAlmostEqual(r.swapped()["elbow"], a - 10.0)
        r.close()

    def test_web_server_only_gives_out_the_simulator(self):
        self.assertTrue(static_file("/hud/?live=1"))
        self.assertTrue(static_file("/hud/model/assembly.json"))
        for bad in ("/control.py", "/hud/../control.py", "/hud/%2e%2e/calibration.json", "/cad/../../x"):
            self.assertIsNone(static_file(bad), bad)

    def in_setup(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        r = make()
        r.args.file = Path(tmp.name) / "cal.json"
        r.cal.save(r.args.file)
        r.arm.sleep = lambda s: None
        r.post("/api/action", {"name": "power on"})
        wait(r)
        self.assertIn("ok", r.post("/api/setup/start", {}))
        return r

    def test_setup_marks_limits_and_saves_them(self):
        r = self.in_setup()
        self.assertIn("error", r.post("/api/action", {"name": "look", "args": [0]}))
        r.arm._send("elbow", -110.0, check_limits=False)
        r.post("/api/setup/lo", {"joint": "elbow"})
        r.arm._send("elbow", -40.0, check_limits=False)
        r.post("/api/setup/hi", {"joint": "elbow"})
        self.assertIn("ok", r.post("/api/setup/save", {}))
        self.assertEqual(tuple(Calibration.load(r.args.file)["elbow"].limits), (-110.0, -40.0))
        self.assertEqual(r.limits["elbow"], (-110.0, -40.0))
        self.assertTrue(r.args.file.with_suffix(".backup.json").exists())

    def test_setup_flip_and_home_do_not_move_the_arm(self):
        r = self.in_setup()
        r.arm._send("elbow", -60.0, check_limits=False)
        before, d = dict(r.driver.pulses), r.cal["elbow"].leader.direction
        r.post("/api/setup/flip", {"joint": "elbow"})
        r.post("/api/setup/home", {"joint": "elbow"})
        self.assertEqual(r.driver.pulses, before)
        self.assertEqual(r.cal["elbow"].leader.direction, -d)
        home = r.arm.angles["elbow"]
        for ch, us in r.cal["elbow"].pulses_for(home):
            self.assertAlmostEqual(us, before[ch])
        r.arm._send("elbow", home + 5, check_limits=False)
        r.post("/api/setup/cancel", {})
        self.assertEqual(r.cal["elbow"].leader.direction, d)
        us = dict(r.cal["elbow"].pulses_for(r.arm.angles["elbow"], check_limits=False))
        self.assertAlmostEqual(us[1], r.driver.pulses[1])

    def test_setup_drives_past_the_limits_slowly_and_home_comes_back(self):
        r = self.in_setup()
        lo = r.cal["wrist"].limits[0]
        r.arm._send("wrist", lo, check_limits=False)
        for _ in range(10):
            r.post("/api/jog", {"keys": {"wrist": -1}})
            time.sleep(0.05)
        r.post("/api/jog", {"keys": {}})
        time.sleep(0.1)
        self.assertLess(r.arm.angles["wrist"], lo - 1)
        self.assertGreater(r.arm.angles["wrist"], lo - 10)
        r.post("/api/setup/cancel", {})
        r.post("/api/action", {"name": "home"})
        wait(r)
        self.assertAlmostEqual(r.arm.angles["wrist"], ik.HOME_POSE["wrist"])

    def test_held_key_moves_and_release_stops(self):
        r = make()
        r.post("/api/action", {"name": "power on"})
        wait(r)
        start = r.arm.angles["base"]
        r.post("/api/jog", {"keys": {"base": 1}})
        time.sleep(0.3)
        r.post("/api/jog", {"keys": {}})
        time.sleep(0.1)
        moved = r.arm.angles["base"]
        time.sleep(0.2)
        self.assertGreater(moved, start + 3)
        self.assertEqual(r.arm.angles["base"], moved)

    def test_jog_stops_when_the_browser_goes_quiet(self):
        r = make()
        r.post("/api/action", {"name": "power on"})
        wait(r)
        r.post("/api/jog", {"keys": {"base": 1}})
        time.sleep(0.6)
        a = r.arm.angles["base"]
        time.sleep(0.3)
        self.assertEqual(r.arm.angles["base"], a)

    def test_stop_interrupts_a_move(self):
        r = make()
        r.post("/api/action", {"name": "power on"})
        wait(r)
        r.arm.step_delay_s = 0.02
        r.post("/api/action", {"name": "reach", "args": [380, 0, 20]})
        time.sleep(0.2)
        r.post("/api/stop", {})
        self.assertTrue(wait(r, 3))
        self.assertTrue(any("STOPPED" in l for l in r.view.lines))

    def test_find_and_camera_sample(self):
        r = make()
        r.turret = control.CamLoop("turret", Cam(), True, r)
        r.turret.fresh(after=0)
        self.assertEqual(r.post("/api/cam/sample", {"where": [300, 0, -74]}), {"ok": True})
        self.assertEqual(len(r.samples), 1)
        self.assertEqual(r.post("/api/cam/fit", {}), {"ok": True})
        self.assertLess(r.cam_status()["error"][1], 10.0)

    def test_photo_saves_plain_pictures(self):
        r = make()
        r.turret = control.CamLoop("turret (test)", Cam(), True, r)
        r.turret.fresh(after=0)
        with tempfile.TemporaryDirectory() as d:
            old, control.PHOTOS = control.PHOTOS, Path(d)
            try:
                self.assertEqual(r.post("/api/photo", {}), {"ok": True})
                self.assertEqual(len(list(Path(d, "turret").glob("*.jpg"))), 1)
            finally:
                control.PHOTOS = old


if __name__ == "__main__":
    unittest.main()
