#!/usr/bin/env python3
"""Servo calibration tool: jog each joint to known angles and record the pulses.

    python3 calibrate.py           # on the Pi
    python3 calibrate.py --fake    # no hardware
    python3 calibrate.py --import ~/arm_code/servos.yaml   # use the prof's calibration
"""
from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager

from arm import config, ik
from arm.calibration import (DEFAULT_PATH, Calibration, CalibrationError, JointCal,
                             LimitError, ServoCal, from_servos_yaml)
from arm.motion import Arm
from arm.power import make_power, power_up, shutdown, sigterm_as_interrupt
from arm.pwm import make_driver

LIMIT_MARGIN = 3          # deg kept back from each measured limit

JOG_KEYS = """\
  a / d  or  <- / ->   nudge down / up
  A / D                big nudge
  z / c                fine nudge
  Enter                record this position
  r                    release (servo goes limp) / re-engage
  q                    abandon this joint (nothing saved)"""


class Abort(Exception):
    """The user abandoned the current joint."""


@contextmanager
def raw_keys():
    """Yield an iterator of single key presses ('a', '\\n', 'LEFT', ...)."""
    if not sys.stdin.isatty():
        def piped():
            for ch in sys.stdin.read():
                yield ch
        yield piped()
        return
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)

    def keys():
        while True:
            ch = sys.stdin.read(1)
            if ch == "\x1b":
                seq = sys.stdin.read(2)
                yield {"[D": "LEFT", "[C": "RIGHT", "[A": "UP", "[B": "DOWN"}.get(seq, "ESC")
            elif ch == "\x03":
                raise KeyboardInterrupt
            else:
                yield ch
    try:
        tty.setcbreak(fd)
        yield keys()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


class Calibrator:
    def __init__(self, cal: Calibration, driver, keys, out=print, path=DEFAULT_PATH,
                 power=None):
        self.cal = cal
        self.driver = driver
        self.done: set[str] = set()     # joints calibrated in this run
        self.power = power              # relays.( None = no software power control)
        self.arm = Arm(driver, cal)
        self.keys = keys
        self.out = out
        self.path = path

    # input helpers

    def key(self) -> str:
        try:
            return next(self.keys)
        except StopIteration:
            raise Abort("input ended") from None

    def line(self, prompt: str) -> str:
        self.out(prompt, end="", flush=True)
        buf = ""
        while True:
            k = self.key()
            if k in ("\n", "\r"):
                self.out("")
                return buf.strip()
            if k in ("\x7f", "\b"):
                buf = buf[:-1]
            elif len(k) == 1:
                buf += k
                self.out(k, end="", flush=True)

    def confirm(self, prompt: str, default: bool = False) -> bool:
        ans = self.line(f"{prompt} [{'Y/n' if default else 'y/N'}] ").lower()
        return default if not ans else ans.startswith("y")

    def number(self, prompt: str, default: float) -> float:
        while True:
            ans = self.line(f"{prompt} [{default:g}]: ")
            if not ans:
                return default
            try:
                return float(ans)
            except ValueError:
                self.out("  Please type a number.")

    def wait_enter(self, prompt: str):
        self.line(prompt + " (Enter) ")

    # jogging

    def jog(self, title: str, value: float, steps: tuple[float, float, float], unit: str,
            apply, release, describe=lambda v: "") -> float:
        """Nudge a value with the keyboard, applying it live. Returns it on Enter."""
        fine, normal, big = steps
        self.out(f"\n{title}\n{JOG_KEYS}")
        engaged = True
        apply(value)
        self.out(f"  {value:8.2f} {unit}  {describe(value)}")
        while True:
            k = self.key()
            delta = {"z": -fine, "c": fine, "a": -normal, "d": normal, "LEFT": -normal,
                     "RIGHT": normal, "A": -big, "D": big}.get(k)
            if k in ("\n", "\r"):
                if not engaged:
                    apply(value)
                return value
            if k == "q":
                raise Abort("abandoned")
            if k == "r":
                engaged = not engaged
                if engaged:
                    apply(value)
                else:
                    release()
                self.out("  engaged" if engaged else "  released (limp)")
                continue
            if delta is None:
                continue
            try:
                apply(value + delta)
            except LimitError as e:
                self.out(f"  can't go further: {e}")
                continue
            value += delta
            engaged = True
            self.out(f"  {value:8.2f} {unit}  {describe(value)}")

    def jog_pulse(self, title: str, channel: int, start_us: float, servo: ServoCal) -> float:
        def apply(us):
            if not servo.min_us <= us <= servo.max_us:
                raise LimitError(f"{us:.0f} us is outside {servo.min_us:.0f}..{servo.max_us:.0f}")
            self.driver.set_us(channel, us)
        start_us = min(max(start_us, servo.min_us), servo.max_us)
        return self.jog(title, round(start_us), (5, 10, 50), "us", apply,
                        lambda: self.driver.release(channel))

    def jog_angle(self, title: str, joint: JointCal, start_deg: float) -> float:
        def apply(deg):
            for ch, us in joint.pulses_for(deg, check_limits=False):
                self.driver.set_us(ch, us)

        def describe(deg):
            return "  ".join(f"ch{ch}={us:.0f}us"
                             for ch, us in joint.pulses_for(deg, check_limits=False))
        return self.jog(title, start_deg, (0.25, 1, 5), "deg", apply,
                        lambda: self.arm.release(joint.id), describe)

    # the procedure

    def calibrate_joint(self, jid: str):
        """Paired joints: horns at 1500 us, each servo alone, then a quiet check."""
        joint = self.cal[jid]
        spec = next(j for j in config.JOINTS if j["id"] == jid)
        grip = spec.get("grip", False)
        servos = joint.servos
        paired = len(servos) > 1
        chans = ", ".join(str(s.channel) for s in servos)
        self.arm.release(jid)
        self.hold_others(jid)

        self.out(f"\n=== {spec['name']} (channel{'s' if paired else ''} {chans}) ===")

        # 0. paired joints: fit the horns with both servos centred
        if paired:
            self.out(f"This joint has {len(servos)} servos (channels {chans}). Each is "
                     f"calibrated on its own, with the other unplugged.")
            if self.confirm("Fit the horns first? Both servos go to 1500 us (centre) so the "
                            "horns can go on at the same angle. Only if the horns are off or slipping.", False):
                self.wait_enter("Take the horns off both servos.")
                for s in servos:
                    self.driver.set_us(s.channel, config.SERVO_MID_US)
                self.wait_enter(f"Both servos are at 1500 us. Fit each horn on the tooth that "
                                f"puts the link closest to: {config.HORN_POSE[jid]}, "
                                f"the same on both sides, and screw them in.")
                for s in servos:
                    self.driver.release(s.channel)

        # 1. each servo on its own, at the same angles
        angles: list[float] | None = None
        new_servos = []
        for s in servos:
            if paired:
                others = [o.channel for o in servos if o is not s]
                self.swap_plugs(jid, plug=[s.channel], unplug=others)
            if angles is None:
                points = self.measure_first(jid, joint, s, grip)
                angles = [d for d, _ in points]
            else:
                points = []
                for deg in angles:
                    what = ("Open the fingers fully." if grip and deg == 0 else
                            "Close the fingers fully." if grip else
                            self.pose(jid, deg))
                    us = self.jog_pulse(f"Channel {s.channel} alone. {what}", s.channel,
                                        s.pulse_for(deg), s)
                    points.append((deg, us))
            ns = ServoCal(s.channel, points, 0.0, s.min_us, s.max_us)
            try:
                ns.validate()
            except CalibrationError as e:
                self.out(f"  That doesn't work: {e}. Starting this joint again is best.")
                raise Abort(str(e)) from None
            self.out(f"  channel {s.channel}: {self.summary(ns)}")
            if not grip and not 0.8 < ns.us_per_deg / s.us_per_deg < 1.25:
                self.out(f"  WARNING: expected about {s.us_per_deg:.1f} us/deg. One of the two angles "
                         f"was probably off.")
                if not self.confirm("Keep it anyway?", False):
                    raise Abort("angles didn't add up")
            self.driver.release(s.channel)
            new_servos.append(ns)

        trial = JointCal(jid, new_servos, joint.limits)
        last_deg = angles[-1]                     # where the joint was left

        # 2. paired joints: all plugged in, holding the first pose together. Quiet?
        if paired:
            self.swap_plugs(jid, plug=[s.channel for s in servos], unplug=[])
            last_deg = first = config.CAL_POSES[jid][0][0]
            for ch, us in trial.pulses_for(first, check_limits=False):
                self.driver.set_us(ch, us)
            if not self.confirm("Both servos are holding together. Is it quiet (no "
                                "buzzing, servos not getting warm)?", True):
                for f in new_servos[1:]:
                    home = f.pulse_for(first)
                    us = self.jog_pulse(f"Nudge channel {f.channel} in small steps (z/c) until "
                                        f"the buzzing stops.", f.channel, home, f)
                    f.trim_us = us - home
                    self.out(f"  channel {f.channel}: trim {f.trim_us:+.0f} us")

        # 3. limits (default: the HUD's)
        if not grip and not self.confirm("Keep the limits "
                                         f"{joint.limits[0]:g}..{joint.limits[1]:g} deg? "
                                         "(n = measure your own)", True):
            self.out(f"Limits are recorded {LIMIT_MARGIN} deg inside where you stop, as in "
                     f"the HUD. Go slowly and stop before anything touches.")
            lo = self.jog_angle("Move DOWN/LEFT to the lowest safe angle.", trial,
                                last_deg)
            hi = self.jog_angle("Move UP/RIGHT to the highest safe angle.", trial, lo)
            last_deg = hi
            lo, hi = sorted((lo, hi))
            lo, hi = lo + LIMIT_MARGIN, hi - LIMIT_MARGIN
            if not lo <= ik.HOME_POSE[jid] <= hi:
                self.out("  Home has to sit between the limits; keeping the old ones.")
            else:
                trial.limits = (lo, hi)

        # 4. check and save
        (lo, hi), (rlo, rhi) = trial.limits, trial.reach()
        if rlo > lo or rhi < hi:
            trial.limits = (max(lo, rlo), min(hi, rhi))
            self.out("  The servos can't reach the whole range: limits cut to "
                     f"{trial.limits[0]:.0f}..{trial.limits[1]:.0f} deg.")
        try:
            trial.validate()
        except CalibrationError as e:
            self.out(f"  Not saved: {e}")
            raise Abort(str(e)) from None
        self.cal.joints[jid] = trial
        self.cal.mark_calibrated(jid)
        self.done.add(jid)
        self.cal.save(self.path)
        self.out(f"\nSaved {spec['name']} to {self.path} "
                 f"(limits {trial.limits[0]:g}..{trial.limits[1]:g} deg).")
        self.out(f"Moving {spec['name']} back to home; it stays there while you do the "
                 f"next joint.")
        self.arm.angles[jid] = last_deg
        self.arm.move(jid, trial.clamp(ik.HOME_POSE[jid]), check_limits=False)

    def measure_first(self, jid, joint, s: ServoCal, grip: bool) -> list[tuple[float, float]]:
        """The joint's first servo: two easy poses, then any the user adds."""
        points = []
        if grip:
            us = self.jog_pulse("Open the fingers fully (just before the spool slackens).",
                                s.channel, s.pulse_for(0), s)
            points.append((0.0, us))
            closed = joint.limits[1]
            us = self.jog_pulse("Close the fingers fully (fingertips just touching).",
                                s.channel, s.pulse_for(closed), s)
            points.append((closed, us))
            return points
        for deg, _ in config.CAL_POSES[jid]:
            points.append((deg, self.jog_pulse(f"Channel {s.channel}. {self.pose(jid, deg)}",
                                               s.channel, s.pulse_for(deg), s)))
        lo, hi = joint.limits
        while self.confirm("Record another angle (only if this servo seems non-linear)?"):
            ref = self.number("Which angle (deg)?", (lo + hi) / 2)
            if any(abs(ref - d) < 10 for d, _ in points):
                self.out("  Pick an angle at least 10 deg from the ones already recorded.")
                continue
            if not lo <= ref <= hi:
                self.out(f"  That's outside this joint's limits ({lo:g}..{hi:g}). "
                         f"Pick one inside them.")
                continue
            points.append((ref, self.jog_pulse(self.pose(jid, ref), s.channel, s.pulse_for(ref), s)))
        return points

    @staticmethod
    def pose(jid: str, deg: float) -> str:
        what = dict(config.CAL_POSES[jid]).get(deg)
        return f"Move to {deg:g} deg" + (f": {what}." if what else ".")

    def swap_plugs(self, jid: str, plug: list[int], unplug: list[int]):
        """Power off, let the user change which servos are plugged in, power on."""
        what = []
        if unplug:
            what.append(f"UNPLUG channel{'s' if len(unplug) > 1 else ''} "
                        f"{', '.join(map(str, unplug))}")
        what.append(f"plug in channel{'s' if len(plug) > 1 else ''} {', '.join(map(str, plug))}")
        if self.power is not None:
            if any(a is not None for a in self.arm.angles.values()):
                self.out("  Support the arm: servo power goes off while you change plugs.")
            shutdown(self.driver, self.power)
            self.arm.release_all()                # every joint is limp now
            self.wait_enter(f"Power is off. {', '.join(what).capitalize()} on the PCA board.")
            power_up(self.driver, self.power)
            self.hold_others(jid)
        else:
            self.wait_enter(f"With the servo power off, {', '.join(what)}.")

    def hold_others(self, jid: str):
        """Hold the other calibrated joints at home; uncalibrated ones stay limp."""
        others = [j["id"] for j in config.JOINTS
                  if j["id"] != jid and self.cal[j["id"]].calibrated
                  and (j["id"] in self.done or not self.done)]
        loose = [o for o in others if self.arm.angles[o] is None]
        if not loose:
            return
        names, old = ", ".join(loose), not self.done
        if self.confirm(f"Hold {names} at home while you work? They move there now, so keep clear."
                        + (" This uses the OLD calibration: say no after rewiring." if old else ""), not old):
            for o in loose:                       # base first, out along the arm
                self.arm.home(o)
        else:
            self.out("  They stay limp: support the arm by hand.")

    @staticmethod
    def summary(s: ServoCal) -> str:
        home = s.pulse_for(0)
        return (f"0 deg {home:.0f} us ({home - config.SERVO_MID_US:+.0f} us from centre), "
                f"{s.us_per_deg:.2f} us/deg, direction {s.direction:+d}")

    def test_joint(self, jid: str):
        """Drive a joint in degrees through the saved calibration, within its limits."""
        joint = self.cal[jid]
        self.hold_others(jid)

        def apply(deg):
            self.arm.move(jid, deg)

        def describe(deg):
            return "  ".join(f"ch{ch}={us:.0f}us" for ch, us in joint.pulses_for(deg))
        self.jog(f"Testing {jid}: the joint should match the angle shown. Enter to finish.",
                 joint.clamp(ik.HOME_POSE[jid]), (0.25, 1, 5), "deg", apply, lambda: self.arm.release(jid), describe)
        self.arm.home(jid)                        # leave it holding home, not limp

    def menu(self):
        while True:
            self.out("\nJoints:")
            for i, j in enumerate(config.JOINTS, 1):
                jc = self.cal[j["id"]]
                status = f"calibrated {jc.calibrated_on}" if jc.calibrated else "DEFAULTS"
                self.out(f"  {i}  {j['name']:<12} ch {','.join(str(s.channel) for s in jc.servos):<5}"
                         f" {status}")
            ans = self.line("Number to calibrate, t<number> to test, q to quit: ").lower()
            if ans in ("q", "quit"):
                if any(a is not None for a in self.arm.angles.values()):
                    try:
                        self.wait_enter("Support the arm: power goes off and every joint "
                                        "goes limp.")
                    except Abort:
                        pass
                return
            test = ans.startswith("t")
            try:
                jid = config.JOINTS[int(ans.lstrip("t")) - 1]["id"]
            except (ValueError, IndexError):
                continue
            try:
                self.test_joint(jid) if test else self.calibrate_joint(jid)
            except Abort as e:
                self.arm.release(jid)                 # other joints keep holding
                self.out(f"  Stopped ({e}). Nothing changed for this joint.")
                if str(e) == "input ended":
                    return


def import_yaml(src, dest):
    cal, warnings = from_servos_yaml(src)
    for jid, j in cal.joints.items():
        lo, hi = j.limits
        print(f"{jid:9s} {lo:7.1f} to {hi:6.1f} deg   " + "   ".join(
            f"ch{s.channel}: {Calibrator.summary(s)}" for s in j.servos))
    for w in warnings:
        print("WARNING:", w)
    cal.save(dest)
    print(f"Saved {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fake", action="store_true",
                        help="no hardware: print the pulses instead of sending them")
    parser.add_argument("--file", default=DEFAULT_PATH, help="calibration file")
    parser.add_argument("--import", dest="yaml", metavar="SERVOS_YAML",
                        help="convert the prof's servos.yaml into the calibration file")
    args = parser.parse_args()
    if args.yaml:
        import_yaml(args.yaml, args.file)
        return

    sigterm_as_interrupt()
    cal = Calibration.load(args.file)
    driver = make_driver(args.fake, verbose=args.fake)
    power = make_power(args.fake, verbose=args.fake)
    print("Servo calibration. Every servo is limp until you start jogging it.")
    print("Have the arm clear of anything it could hit, and the power switch in reach.")
    try:
        power_up(driver, power)          # outputs released first, so nothing jumps
        with raw_keys() as keys:
            Calibrator(cal, driver, keys, path=args.file, power=power).menu()
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        shutdown(driver, power)
        power.close()
        driver.close()
        print("Power off, all servos released.")


if __name__ == "__main__":
    main()
