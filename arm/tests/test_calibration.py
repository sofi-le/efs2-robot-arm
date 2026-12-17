"""Run from the project root:  python3 -m unittest discover -s arm/tests -t ."""
import io
import json
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from arm import config
from arm.calibration import (Calibration, CalibrationError, JointCal, LimitError, ServoCal,
                             default_calibration)
from arm.motion import Arm
from arm.power import FakePower
from arm.pwm import FakeDriver

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless((ROOT / "hud" / "arm-data.js").exists(),
                     "hud/ not here (normal on the Pi)")
class MatchesHud(unittest.TestCase):
    """arm/config.py must agree with hud/arm-data.js."""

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
        self.assertAlmostEqual(s.pulse_for(-30), 1530 - 30 * 950 / 90)   # extrapolated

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
        s = ServoCal(1, [(-45, 1000), (0, 1500), (45, 2100)])   # steeper above home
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
        self.assertAlmostEqual(u1 - 1530, -(u2 - 1480), places=6)   # equal and opposite

    def test_soft_limit(self):
        with self.assertRaises(LimitError):
            self.j.pulses_for(80)
        self.j.pulses_for(80, check_limits=False)

    def test_pulse_limit(self):
        with self.assertRaises(LimitError):
            self.j.pulses_for(120, check_limits=False)    # follower would need < 500 us


class Files(unittest.TestCase):
    def test_defaults_are_valid_and_centred(self):
        cal = default_calibration()
        for jid in ("base", "shoulder", "elbow", "wrist", "roll"):
            for s in cal[jid].servos:
                self.assertAlmostEqual(s.pulse_for(0), 1500)
        self.assertEqual(cal["shoulder"].servos[1].direction, -1)
        self.assertFalse(cal["shoulder"].calibrated)

    def test_round_trip(self):
        cal = default_calibration()
        cal.joints["elbow"].servos[0] = ServoCal(1, [(0, 1520), (45, 2010), (90, 2470)], 4)
        cal.mark_calibrated("elbow")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cal.json"
            cal.save(p)
            back = Calibration.load(p)
            self.assertEqual(json.loads(p.read_text()), back.to_json())
        self.assertEqual(back["elbow"].servos[0].points, [(0, 1520), (45, 2010), (90, 2470)])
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
        self.assertEqual(len(drv.log), 40)                       # 20 steps x 2 servos
        self.assertEqual([c for c, _ in drv.log[:4]], [0, 12, 0, 12])
        for (c1, u1), (c2, u2) in zip(drv.log[::2], drv.log[1::2]):
            self.assertAlmostEqual(u1 - 1500, 1500 - u2, places=6)

    def test_out_of_limits_moves_nothing(self):
        drv = FakeDriver()
        arm = Arm(drv, default_calibration(), sleep=lambda s: None)
        with self.assertRaises(LimitError):
            arm.move("shoulder", 100)
        self.assertEqual(drv.log, [])


class CalibratorRun(unittest.TestCase):
    """Whole calibrations, driven by scripted key presses."""

    def run_tool(self, keys, cal=None, power=None, drv=None):
        import calibrate
        calibrate.Arm = lambda drv, cal: Arm(drv, cal, sleep=lambda s: None)
        drv = drv or FakeDriver()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cal.json"
            with redirect_stdout(io.StringIO()) as out:
                calibrate.Calibrator(cal or default_calibration(), drv, iter(keys), path=p,
                                     power=power).menu()
            saved = Calibration.load(p)
        return saved, drv, out.getvalue()

    # Professor's method for a pair: horns at 1500 us, each servo alone, quiet check.
    SHOULDER = ("2\n"            # menu: shoulder
                "\n"             # fit horns first: yes
                "\n"             # horns off
                "\n"             # both at 1500: horns fitted
                "\n"             # plug in ch0 only
                "ddd\n"          # ch0 home: 1500 -> 1530
                "45\n"           # second angle
                "aa\n"           # ch0 at 45: 2000 -> 1980
                "n\n"            # no more angles
                "\n"             # plug in ch12 only
                "aa\n"           # ch12 home: 1500 -> 1480
                "\n"             # ch12 at 45: guess 1000 is right
                "\n")            # plug both in

    def test_shoulder_professor_method(self):
        keys = (self.SHOULDER
                + "\n"                      # quiet: yes
                + "n\n"                     # measure limits
                + "A" * 8 + "\n"            # down to -40
                + "D" * 24 + "\n"           # up to 80
                + "q\n" "\n")
        cal, drv, out = self.run_tool(keys)
        sh = cal["shoulder"]
        self.assertTrue(sh.calibrated, out)
        self.assertEqual(sh.servos[0].points, [(0, 1530), (45, 1980)])
        self.assertEqual(sh.servos[1].points, [(0, 1480), (45, 1000)])
        self.assertEqual((sh.servos[0].direction, sh.servos[1].direction), (1, -1))
        self.assertEqual(sh.limits, (-37, 77))
        self.assertIn((0, 1500), drv.log)            # horn-fitting step sent 1500 us
        self.assertIn((12, 1500), drv.log)
        self.assertAlmostEqual(drv.pulses[0], 1530)  # back home and holding
        self.assertAlmostEqual(drv.pulses[12], 1480)

    def test_buzzing_pair_gets_trimmed(self):
        keys = (self.SHOULDER
                + "n\n"                     # not quiet
                + "cc\n"                    # ch12 +10 us
                + "\n"                      # keep HUD limits
                + "q\n" "\n")
        cal, _, out = self.run_tool(keys)
        f = cal["shoulder"].servos[1]
        self.assertEqual(f.trim_us, 10, out)
        self.assertAlmostEqual(f.pulse_for(0), 1490)

    def test_out_of_limits_second_angle_refused(self):
        keys = ("2\n" "n\n" "\n"             # shoulder, skip horns, plug ch0
                "\n" "90\n" "45\n" "\n" "n\n"  # home, 90 refused (limit 73), 45
                "\n" "\n" "\n" "\n" "\n" "\n" "q\n" "\n")
        cal, _, out = self.run_tool(keys)
        self.assertIn("outside this joint's limits", out)
        self.assertEqual([d for d, _ in cal["shoulder"].servos[0].points], [0, 45])

    def test_keeps_hud_limits_by_default(self):
        keys = "1\n" "\n" "45\n" "\n" "n\n" "\n" "q\n" "\n"   # base: home, 45, keep
        cal, _, out = self.run_tool(keys)
        self.assertTrue(cal["base"].calibrated, out)
        self.assertEqual(cal["base"].limits, (-135, 111))

    def test_power_off_for_plug_changes_and_shoulder_rehold(self):
        cal = default_calibration()
        cal.mark_calibrated("shoulder")
        power = FakePower()
        keys = ("3\n"            # elbow
                "\n"             # hold shoulder: yes
                "n\n"            # skip horn fitting
                "\n" "\n"        # plug ch1 (power off), hold shoulder again
                "\n" "45\n" "\n" "n\n"
                "\n" "\n"        # plug ch2, hold shoulder
                "\n" "\n"
                "\n" "\n"        # plug both, hold shoulder
                "\n"             # quiet
                "\n"             # keep limits
                "q\n" "\n")
        saved, drv, out = self.run_tool(keys, cal=cal, power=power)
        self.assertTrue(saved["elbow"].calibrated, out)
        self.assertEqual(power.log.count(False), 3)      # off for each plug change
        self.assertTrue(power.is_on)
        self.assertAlmostEqual(drv.pulses[0], 1500)      # shoulder holding again at the end
        self.assertAlmostEqual(drv.pulses[1], 1500)      # elbow home


if __name__ == "__main__":
    unittest.main()
