"""Tests for calibration: angle to pulse and back, limits, saving."""

import io
import json
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from arm import config, ik
from arm.calibration import (Calibration, CalibrationError, JointCal, LimitError, ServoCal,
                             default_calibration, default_servo, from_servos_yaml)
from arm.motion import Arm
from arm.power import FakePower
from arm.pwm import FakeDriver

ROOT = Path(__file__).resolve().parents[2]


def zero_centred():
    cal = default_calibration()
    for j in config.JOINTS:
        if j.get("grip"):
            continue
        jc = cal[j["id"]]
        jc.servos = [default_servo(s.channel, j["range"], s.direction, False) for s in jc.servos]
        half = j["range"] / 2
        jc.limits = (max(jc.limits[0], -half), min(jc.limits[1], half))
    cal.validate()
    return cal


@unittest.skipUnless((ROOT / "hud" / "arm-data.js").exists(),
                     "hud/ not here (normal on the Pi)")
class MatchesHud(unittest.TestCase):
    def test_joints_and_limits(self):
        js = (ROOT / "hud" / "arm-data.js").read_text()
        for j in config.JOINTS:
            row = re.search(r"\{ id: '%s'.*?ch: \[([\d, ]+)\], range: (\d+)" % j["id"], js)
            self.assertIsNotNone(row, j["id"])
            self.assertEqual([int(c) for c in row[1].split(",")], j["channels"], j["id"])
            self.assertEqual(int(row[2]), j["range"], j["id"])
            lim = re.search(r"\b%s: \[(-?\d+), (-?\d+)\]" % j["id"], js)
            self.assertEqual((int(lim[1]), int(lim[2])), j["limits"], j["id"])


class ServoMath(unittest.TestCase):
    def test_two_points_give_offset_direction_scale(self):
        s = ServoCal(1, [(0, 1530), (90, 2480)])
        self.assertEqual(s.direction, 1)
        self.assertAlmostEqual(s.us_per_deg, 950 / 90)
        self.assertAlmostEqual(s.pulse_for(0), 1530)
        self.assertAlmostEqual(s.pulse_for(45), 2005)
        self.assertAlmostEqual(s.pulse_for(-30), 1530 - 30 * 950 / 90)

    def test_mirrored_servo(self):
        s = ServoCal(2, [(0, 1480), (90, 530)])
        self.assertEqual(s.direction, -1)
        self.assertAlmostEqual(s.pulse_for(45), 1005)

    def test_inverse(self):
        for s in (ServoCal(1, [(0, 1530), (90, 2480)]),
                  ServoCal(2, [(90, 530), (0, 1480), (-45, 1950)], trim_us=7)):
            for deg in (-60, -45, -10, 0, 33, 90, 100):
                self.assertAlmostEqual(s.angle_for(s.pulse_for(deg)), deg)

    def test_multi_point_is_piecewise(self):
        s = ServoCal(1, [(-45, 1000), (0, 1500), (45, 2100)])
        self.assertAlmostEqual(s.pulse_for(-22.5), 1250)
        self.assertAlmostEqual(s.pulse_for(22.5), 1800)

    def test_trim(self):
        self.assertAlmostEqual(ServoCal(1, [(0, 1500), (90, 2500)], trim_us=-12).pulse_for(0),
                               1488)

    def test_bad_tables(self):
        for pts in ([(0, 1500)], [(0, 1500), (0, 1600)], [(0, 1500), (45, 2000), (90, 1900)]):
            with self.assertRaises(CalibrationError):
                ServoCal(1, pts).validate()


class JointLimits(unittest.TestCase):
    def setUp(self):
        self.j = JointCal("shoulder", [ServoCal(1, [(0, 1530), (90, 2480)]),
                                       ServoCal(2, [(0, 1480), (90, 530)])], (-35, 73))

    def test_pulses_for_pair(self):
        (c1, u1), (c2, u2) = self.j.pulses_for(10)
        self.assertEqual((c1, c2), (1, 2))
        self.assertAlmostEqual(u1 - 1530, -(u2 - 1480), places=6)

    def test_soft_limit(self):
        with self.assertRaises(LimitError):
            self.j.pulses_for(80)
        self.j.pulses_for(80, check_limits=False)

    def test_pulse_limit(self):
        with self.assertRaises(LimitError):
            self.j.pulses_for(120, check_limits=False)


class Files(unittest.TestCase):
    def test_defaults_are_valid_and_centred(self):
        cal = default_calibration()
        for jid in ("base", "shoulder", "elbow", "wrist", "roll"):
            for s in cal[jid].servos:
                self.assertAlmostEqual(s.pulse_for(sum(cal[jid].limits) / 2), 1500)
        self.assertEqual(cal["shoulder"].servos[1].direction, -1)
        self.assertFalse(cal["shoulder"].calibrated)

    def test_round_trip(self):
        cal = default_calibration()
        cal.joints["elbow"].servos[0] = ServoCal(1, [(-120, 800), (-60, 1450), (0, 2100)], 4)
        cal.mark_calibrated("elbow")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cal.json"
            cal.save(p)
            back = Calibration.load(p)
            self.assertEqual(json.loads(p.read_text()), back.to_json())
        self.assertEqual(back["elbow"].servos[0].points, [(-120, 800), (-60, 1450), (0, 2100)])
        self.assertTrue(back["elbow"].calibrated)

    def test_missing_file_gives_defaults(self):
        self.assertFalse(Calibration.load("/nonexistent/cal.json")["base"].calibrated)

    def test_duplicate_channel_rejected(self):
        cal = default_calibration()
        cal.joints["wrist"].servos[0].channel = 0
        with self.assertRaises(CalibrationError):
            cal.validate()


class Motion(unittest.TestCase):
    def test_pair_moves_in_step(self):
        drv = FakeDriver()
        arm = Arm(drv, default_calibration(), sleep=lambda s: None)
        arm.move("shoulder", 0)
        drv.log.clear()
        arm.move("shoulder", 20)
        self.assertEqual(len(drv.log), 40)
        self.assertEqual([c for c, _ in drv.log[:4]], [0, 12, 0, 12])
        for (c1, u1), (c2, u2) in zip(drv.log[::2], drv.log[1::2]):
            self.assertAlmostEqual(u1 - 1500, 1500 - u2, places=6)

    def test_out_of_limits_moves_nothing(self):
        drv = FakeDriver()
        arm = Arm(drv, default_calibration(), sleep=lambda s: None)
        with self.assertRaises(LimitError):
            arm.move("shoulder", 110)
        self.assertEqual(drv.log, [])


class CalibratorRun(unittest.TestCase):
    def run_tool(self, keys, cal=None, power=None, drv=None, strict=False):
        import calibrate
        calibrate.Arm = lambda drv, cal: Arm(drv, cal, sleep=lambda s: None)
        drv = drv or FakeDriver()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cal.json"
            with redirect_stdout(io.StringIO()) as out:
                calibrate.Calibrator(cal or zero_centred(), drv, iter(keys), path=p,
                                     power=power).menu()
            if strict and not p.exists():
                raise FileNotFoundError(p)
            saved = Calibration.load(p)
        return saved, drv, out.getvalue()

    SHOULDER = ("2\n" "y\n" "\n" "\n" "\n"
                "aaa\n" "aa\n" "n\n"
                "\n" "dd\n" "\n"
                "\n")

    def test_shoulder_one_servo_at_a_time(self):
        keys = self.SHOULDER + "\n" "n\n" + "A" * 17 + "\n" + "D" * 17 + "\n" "q\n" "\n"
        cal, drv, out = self.run_tool(keys)
        sh = cal["shoulder"]
        self.assertTrue(sh.calibrated, out)
        self.assertEqual(sh.servos[0].points, [(45, 1980), (90, 2470)])
        self.assertEqual(sh.servos[1].points, [(45, 1000), (90, 520)])
        self.assertEqual(sh.limits, (8, 87))
        self.assertIn((0, 1500), drv.log)
        self.assertIn((12, 1500), drv.log)
        for ch, us in sh.pulses_for(ik.HOME_POSE["shoulder"]):
            self.assertAlmostEqual(drv.pulses[ch], us)

    def test_buzzing_pair_gets_trimmed(self):
        cal, _, out = self.run_tool(self.SHOULDER + "n\n" "cc\n" "\n" "q\n" "\n")
        f = cal["shoulder"].servos[1]
        self.assertEqual(f.trim_us, 10, out)
        self.assertAlmostEqual(f.pulse_for(90), 530)

    def test_limits_are_cut_to_what_the_servos_reach(self):
        start = zero_centred()
        start["shoulder"].limits = (-3, 105)
        cal, _, out = self.run_tool(self.SHOULDER + "\n" "\n" "q\n" "\n", cal=start)
        self.assertIn("limits cut", out)
        self.assertLess(cal["shoulder"].limits[1], 93)

    def test_out_of_limits_extra_angle_refused(self):
        _, _, out = self.run_tool("1\n" "\n" "\n" "y\n" "170\n" "n\n" "\n" "q\n" "\n")
        self.assertIn("outside this joint's limits", out)

    def test_bad_measurement_is_caught(self):
        keys = "1\n" "\n" + "D" * 5 + "\n" "n\n" "n\n" "q\n"
        with self.assertRaises(FileNotFoundError):
            self.run_tool(keys, strict=True)

    def test_keeps_limits_by_default(self):
        cal, _, out = self.run_tool("1\n" "\n" "\n" "n\n" "\n" "q\n" "\n")
        self.assertTrue(cal["base"].calibrated, out)
        self.assertEqual(cal["base"].limits, (-135, 111))

    def test_old_calibration_is_not_used_unless_asked(self):
        cal = zero_centred()
        cal.mark_calibrated("shoulder")
        _, drv, out = self.run_tool("1\n" "\n" "\n" "\n" "n\n" "\n" "q\n" "\n", cal=cal)
        self.assertIn("OLD calibration", out)
        self.assertNotIn(0, [ch for ch, us in drv.log if us is not None])

    def test_elbow_after_shoulder(self):
        cal = zero_centred()
        cal.mark_calibrated("shoulder")
        power = FakePower()
        keys = ("3\n" "y\n" "n\n"
                "\n" "y\n" "\n" "\n" "n\n"
                "\n" "y\n" "\n" "\n"
                "\n" "y\n" "\n" "\n"
                "q\n" "\n")
        saved, drv, out = self.run_tool(keys, cal=cal, power=power)
        self.assertTrue(saved["elbow"].calibrated, out)
        self.assertEqual([d for d, _ in saved["elbow"].servos[0].points], [-90, -45])
        self.assertEqual(power.log.count(False), 3)
        self.assertTrue(power.is_on)
        for j in ("shoulder", "elbow"):
            for ch, us in saved[j].pulses_for(ik.HOME_POSE[j]):
                self.assertAlmostEqual(drv.pulses[ch], us)


PROF_YAML = """
servos:
  shoulder_r: {channel: 0, joint: shoulder, zero_us: 1400, us_per_deg: 10, dir: 1, lo_deg: 0, hi_deg: 100, calibrated: true}
  elbow_r: {channel: 1, joint: elbow, zero_us: 2200, us_per_deg: 10, dir: 1, lo_deg: -140, hi_deg: -15, calibrated: true}
  elbow_l: {channel: 2, joint: elbow, zero_us: 800, us_per_deg: 10, dir: -1, lo_deg: -145, hi_deg: -10, calibrated: true}
  base: {channel: 3, joint: base, zero_us: 1500, us_per_deg: 7.41, dir: 1, lo_deg: -90, hi_deg: 90, calibrated: true}
  shoulder_l: {channel: 16, joint: shoulder, zero_us: 1600, us_per_deg: 10, dir: -1, lo_deg: 5, hi_deg: 105, calibrated: true}
  hand: {channel: 17, joint: hand, zero_us: 900, us_per_deg: 7, dir: 1, lo_deg: 0, hi_deg: 200, calibrated: true}
  wrist: {channel: 18, joint: wrist, zero_us: 1500, us_per_deg: 10, dir: 1, lo_deg: -45, hi_deg: 90, calibrated: false}
  roll: {channel: 19, joint: roll, zero_us: 1500, us_per_deg: 7.41, dir: -1, lo_deg: -90, hi_deg: 90, calibrated: true}
"""


class ProfYaml(unittest.TestCase):
    def load(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "servos.yaml"
            p.write_text(PROF_YAML)
            return from_servos_yaml(p)

    def test_pulses_match_the_prof_formula(self):
        cal, _ = self.load()
        r, l = cal["elbow"].servos
        self.assertAlmostEqual(r.pulse_for(-60), 2200 - 600)
        self.assertAlmostEqual(l.pulse_for(-60), 800 + 600)
        self.assertAlmostEqual(cal["grip"].servos[0].pulse_for(100), 1600)

    def test_board_b_moves_to_sockets_12_to_15(self):
        cal, warnings = self.load()
        for j in config.JOINTS:
            self.assertEqual([s.channel for s in cal[j["id"]].servos], j["channels"], j["id"])
        self.assertFalse([w for w in warnings if "channels" in w])

    def test_limits_are_where_both_servos_agree(self):
        cal, _ = self.load()
        self.assertEqual(cal["shoulder"].limits, (5, 100))
        self.assertEqual(cal["elbow"].limits, (-140, -15))

    def test_uncalibrated_servo_is_flagged(self):
        cal, warnings = self.load()
        self.assertFalse(cal["wrist"].calibrated)
        self.assertTrue(cal["roll"].calibrated)
        self.assertEqual(warnings, ["wrist: not calibrated in servos.yaml"])

    def test_planning_uses_calibrated_limits(self):
        cal, _ = self.load()
        lims = ik.default_limits(cal)
        self.assertEqual(lims["shoulder"], (5, 100))
        self.assertEqual(lims["elbow"], (-139, -15))

    def test_home_pose_fits(self):
        cal, _ = self.load()
        arm = Arm(FakeDriver(), cal, sleep=lambda s: None)
        for jid in config.JOINT_IDS:
            arm.home(jid)


if __name__ == "__main__":
    unittest.main()
