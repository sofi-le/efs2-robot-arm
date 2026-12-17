#!/usr/bin/env python3
"""Drive the real arm from the keyboard, with the same keys as the simulator.

    python3 jog.py           # starts at home
    python3 jog.py --fake    # no hardware

Each key press moves a joint one step. Hold a key to keep moving.
"""
import argparse
import os
import select
import sys
import termios
import time
import tty

from arm import config, ik
from arm.calibration import DEFAULT_PATH, Calibration
from arm.motion import Arm
from arm.power import make_power, power_up, shutdown, sigterm_as_interrupt
from arm.pwm import make_driver

# Same keys as the HUD: (+ key, - key)
KEYS = {"base": ("q", "a"), "shoulder": ("w", "s"), "elbow": ("e", "d"),
        "wrist": ("r", "f"), "roll": ("t", "g"), "grip": ("y", "h")}
STEPS = (0.5, 1, 2, 5, 10)
ARROWS = {"\x1b[A": 1, "\x1b[C": 1, "\x1b[B": -1, "\x1b[D": -1}

HELP = """
  Base      Q left   A right       1-6      pick a joint, then arrow keys
  Shoulder  W up     S down        Shift    fine (0.5 deg)
  Elbow     E up     D down        [ ]      smaller / bigger step
  Wrist     R up     F down        Space    open / close hand
  Roll      T        G             0        all joints home
  Grip      Y close  H open        ?        this help
                                   X        quit (power off)
"""


def read_keys(fd, timeout):
    """All keys pressed since last time; arrow keys come back as one string."""
    if not select.select([fd], [], [], timeout)[0]:
        return []
    data = os.read(fd, 1024).decode(errors="ignore")
    keys, i = [], 0
    while i < len(data):
        if data[i] == "\x1b" and data[i + 1:i + 2] == "[":
            keys.append(data[i:i + 3])
            i += 3
        else:
            keys.append(data[i])
            i += 1
    return keys


class Jog:
    def __init__(self, arm, cal):
        self.arm, self.cal = arm, cal
        self.step = 2.0
        self.sel = "base"
        self.msg = ""

    def angle(self, jid):
        return self.arm.angles[jid] or 0.0

    def nudge(self, jid, delta):
        """Move by delta degrees, stopping at the limits and before a collision."""
        cur = self.angle(jid)
        want = self.cal[jid].clamp(cur + delta)
        if want == cur:
            self.msg = f"{jid} at its limit"
            return
        pose = {j: self.angle(j) for j in ("base", "shoulder", "elbow", "wrist")}
        if jid in pose:
            pose[jid] = want
            if ik.hits_something(pose):
                self.msg = f"{jid}: would hit the bench or camera post"
                return
        self.arm.move(jid, want)
        self.sel, self.msg = jid, ""

    def home_all(self):
        for jid in ("roll", "wrist", "elbow", "shoulder", "base", "grip"):
            self.arm.home(jid)
        self.msg = "home"

    def handle(self, k):
        """One key. Returns False to quit."""
        low = k.lower()
        fine = k != low                      # capital letter = Shift held
        for jid, (up, down) in KEYS.items():
            if low in (up, down):
                size = 0.5 if fine else self.step
                if jid == "grip":
                    size *= 3                # the grip servo has a long travel
                self.nudge(jid, size if low == up else -size)
                return True
        if k in ARROWS:
            size = self.step * (3 if self.sel == "grip" else 1)
            self.nudge(self.sel, ARROWS[k] * size)
        elif len(k) == 1 and k in "123456":
            self.sel = config.JOINT_IDS[int(k) - 1]
            self.msg = f"selected {self.sel}"
        elif k == " ":
            lo, hi = self.cal["grip"].limits
            self.arm.move("grip", lo if self.angle("grip") > (lo + hi) / 2 else hi)
            self.sel = "grip"
        elif k == "0":
            self.home_all()
        elif len(k) == 1 and k in "[]":
            i = STEPS.index(self.step) + (1 if k == "]" else -1)
            self.step = float(STEPS[max(0, min(len(STEPS) - 1, i))])
            self.msg = f"step {self.step:g} deg"
        elif len(k) == 1 and k in "?/":
            print("\r\n" + HELP.replace("\n", "\r\n"))
        elif low in ("x", "\x04"):
            return False
        return True

    def status(self):
        parts = [(f"[{j[:5]} {self.angle(j):6.1f}]" if j == self.sel else f" {j[:5]} {self.angle(j):6.1f} ")
                 for j in config.JOINT_IDS]
        return "".join(parts) + f"  step {self.step:g}  {self.msg}"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fake", action="store_true", help="no hardware")
    p.add_argument("--file", default=DEFAULT_PATH, help="calibration file")
    args = p.parse_args()

    sigterm_as_interrupt()
    cal = Calibration.load(args.file)
    todo = [j for j in config.JOINT_IDS if not cal[j].calibrated]
    if todo:
        print("warning: not calibrated yet: " + ", ".join(todo) + " (angles are rough)")
    driver = make_driver(args.fake, verbose=False)
    power = make_power(args.fake, verbose=False)
    arm = Arm(driver, cal)
    jog = Jog(arm, cal)
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        input("The arm will power on and go home. Clear the area, then press Enter.")
        power_up(driver, power)
        jog.home_all()
        print(HELP)
        tty.setcbreak(fd)
        termios.tcflush(fd, termios.TCIFLUSH)    # drop keys pressed while homing
        line = ""
        while True:
            for k in read_keys(fd, 0.1):
                if not jog.handle(k):
                    raise KeyboardInterrupt
            new = jog.status()
            if new != line:
                sys.stdout.write("\r" + new.ljust(len(line)))
                sys.stdout.flush()
                line = new
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        shutdown(driver, power)
        power.close()
        driver.close()
        print("\nPower off, servos released.")


if __name__ == "__main__":
    main()
