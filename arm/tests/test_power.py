"""Run from the project root:  python3 -m unittest discover -s arm/tests -t ."""
import unittest

from arm.calibration import default_calibration
from arm.motion import Arm
from arm.power import FakePower, FakeSwitch, power_up, shutdown
from arm.pwm import FakeDriver


class Ordered:
    """Records driver and power calls in one list, to check their order."""

    def __init__(self):
        self.events = []
        drv, pwr = FakeDriver(), FakePower()
        self.driver, self.power = drv, pwr
        for obj, names in ((drv, ("set_us", "release", "release_all")), (pwr, ("on", "off"))):
            for n in names:
                orig = getattr(obj, n)
                setattr(obj, n, self._wrap(n, orig))

    def _wrap(self, name, fn):
        def w(*a):
            self.events.append(name)
            return fn(*a)
        return w


class PowerOrder(unittest.TestCase):
    def test_outputs_released_before_power_on(self):
        o = Ordered()
        o.driver.set_us(1, 1700)                 # a stale pulse from before
        power_up(o.driver, o.power, sleep=lambda s: None)
        self.assertLess(o.events.index("release_all"), o.events.index("on"))
        self.assertTrue(all(v is None for v in o.driver.pulses.values()))
        self.assertTrue(o.power.is_on)

    def test_shutdown_cuts_power_first(self):
        o = Ordered()
        power_up(o.driver, o.power, sleep=lambda s: None)
        o.events.clear()
        shutdown(o.driver, o.power)
        self.assertEqual(o.events[0], "off")
        self.assertFalse(o.power.is_on)

    def test_shutdown_releases_even_if_relay_fails(self):
        drv, pwr = FakeDriver(), FakePower()
        drv.set_us(3, 1500)

        def broken():
            raise OSError("gpio")
        pwr.off = broken
        with self.assertRaises(OSError):
            shutdown(drv, pwr)
        self.assertIsNone(drv.pulses[3])


class Grab(unittest.TestCase):
    def setUp(self):
        self.drv = FakeDriver()
        self.switch = FakeSwitch()
        self.arm = Arm(self.drv, default_calibration(), sleep=self._tick)
        self.press_at = None

    def _tick(self, s):
        g = self.arm.angles["grip"]
        if self.press_at is not None and g is not None and g >= self.press_at:
            self.switch.is_pressed = True

    def test_stops_at_contact_plus_squeeze(self):
        self.press_at = 120
        self.assertEqual(self.arm.grab(self.switch), 125)
        self.assertEqual(self.arm.angles["grip"], 125)

    def test_nothing_there_opens_again(self):
        self.assertIsNone(self.arm.grab(self.switch))
        self.assertEqual(self.arm.angles["grip"], 0)

    def test_already_touching(self):
        self.switch.is_pressed = True
        self.assertEqual(self.arm.grab(self.switch), 5)


if __name__ == "__main__":
    unittest.main()
