"""Moving joints through the calibration, with paired servos kept in step."""
from __future__ import annotations

import time

from .calibration import Calibration
from .ik import HOME_POSE


class Stopped(Exception):
    pass


class Arm:
    def __init__(self, driver, cal: Calibration, step_deg: float = 1.0,
                 step_delay_s: float = 0.02, sleep=time.sleep):
        self.driver = driver
        self.cal = cal
        self.step_deg = step_deg
        self.step_delay_s = step_delay_s
        self.sleep = sleep
        # None = unknown, so the next move jumps instead of ramping
        self.angles: dict[str, float | None] = {jid: None for jid in cal.joints}
        self.should_stop = None             # callable: True = stop moving now

    def _check(self):
        if self.should_stop is not None and self.should_stop():
            raise Stopped("stopped")

    def _send(self, jid: str, deg: float, check_limits: bool = True):
        # both servos of a pair in the same step
        for ch, us in self.cal[jid].pulses_for(deg, check_limits=check_limits):
            self.driver.set_us(ch, us)
        self.angles[jid] = deg

    def move(self, jid: str, deg: float, check_limits: bool = True):
        """Move gradually to `deg`. Raises LimitError before moving if out of range."""
        joint = self.cal[jid]
        joint.pulses_for(deg, check_limits=check_limits)    # check before moving
        cur = self.angles[jid]
        if cur is None:
            self._send(jid, deg, check_limits)
            self.sleep(0.5)
            return
        n = max(1, int(abs(deg - cur) / self.step_deg))
        for i in range(1, n + 1):
            self._check()
            self._send(jid, cur + (deg - cur) * i / n, check_limits)
            self.sleep(self.step_delay_s)

    def move_together(self, goal: dict[str, float]):
        """Move several joints at once so they all arrive at the same time."""
        for j, deg in goal.items():
            self.cal[j].pulses_for(deg)                     # check before moving
        cur = {j: self.angles[j] for j in goal}
        if any(a is None for a in cur.values()):
            for j, deg in goal.items():
                self.move(j, deg)
            return
        n = max(1, int(max(abs(goal[j] - cur[j]) for j in goal) / self.step_deg))
        for i in range(1, n + 1):
            self._check()
            for j in goal:
                if goal[j] != cur[j]:
                    self._send(j, cur[j] + (goal[j] - cur[j]) * i / n)
            self.sleep(self.step_delay_s)

    def grab(self, switch, step_deg: float = 1.0, extra_deg: float = 5.0,
             step_delay_s: float = 0.03) -> float | None:
        """Close until the palm switch is pressed, then squeeze a bit more.
        Returns the angle, or None (and reopens) if nothing was touched."""
        grip = self.cal["grip"]
        lo, hi = grip.limits
        if self.angles["grip"] is None:
            self.move("grip", lo)
        deg = self.angles["grip"]
        while not switch.is_pressed:
            self._check()
            if deg >= hi:
                self.move("grip", lo)
                return None
            deg = min(hi, deg + step_deg)
            self._send("grip", deg)
            self.sleep(step_delay_s)
        deg = min(hi, deg + extra_deg)
        self.move("grip", deg)
        return deg

    def home(self, jid: str):
        self.move(jid, self.cal[jid].clamp(HOME_POSE.get(jid, 0.0)))

    def release(self, jid: str):
        for s in self.cal[jid].servos:
            self.driver.release(s.channel)
        self.angles[jid] = None

    def release_all(self):
        for jid in self.cal.joints:
            self.release(jid)
