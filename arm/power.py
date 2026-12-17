"""Servo power relays and the palm switch."""
from __future__ import annotations

import signal
import time

from . import config


class FakePower:
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.is_on = False
        self.log: list[bool] = []

    def on(self):
        self.is_on = True
        self.log.append(True)
        if self.verbose:
            print("  [fake] servo power ON")

    def off(self):
        if self.is_on and self.verbose:
            print("  [fake] servo power OFF")
        self.is_on = False
        self.log.append(False)

    def close(self):
        self.off()


class RelayPower:
    def __init__(self, pins=config.RELAY_PINS, active_high=config.RELAY_ACTIVE_HIGH):
        from gpiozero import OutputDevice      # only on the Pi
        self._relays = [OutputDevice(p, active_high=active_high, initial_value=False)
                        for p in pins]

    @property
    def is_on(self) -> bool:
        return all(r.is_active for r in self._relays)

    def on(self):
        for r in self._relays:
            r.on()

    def off(self):
        for r in self._relays:
            r.off()

    def close(self):
        self.off()
        for r in self._relays:
            r.close()


class FakeSwitch:
    def __init__(self):
        self.is_pressed = False


class PalmSwitch:
    def __init__(self, pin=config.SWITCH_PIN):
        from gpiozero import Button
        self._b = Button(pin, pull_up=True, bounce_time=0.02)

    @property
    def is_pressed(self) -> bool:
        return self._b.is_pressed

    def close(self):
        self._b.close()


def make_power(fake: bool, verbose: bool = False):
    return FakePower(verbose) if fake else RelayPower()


def make_switch(fake: bool):
    return FakeSwitch() if fake else PalmSwitch()


def power_up(driver, power, settle_s: float = 0.3, sleep=time.sleep):
    """Release every output, then switch the servo power on."""
    driver.release_all()
    sleep(0.05)
    power.on()
    sleep(settle_s)


def shutdown(driver, power):
    """Cut power first (stops everything at once), then release the outputs."""
    try:
        power.off()
    finally:
        driver.release_all()


def sigterm_as_interrupt():
    """Make `kill` behave like Ctrl-C, so the cleanup code still runs."""
    def handler(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, handler)
