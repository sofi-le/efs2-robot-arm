"""Calibration: joint angle <-> servo pulse for each servo."""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from . import config

FORMAT_VERSION = 1
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "calibration.json"


class CalibrationError(ValueError):
    """The calibration data is unusable (too few points, not monotonic...)."""


class LimitError(ValueError):
    """A requested angle or pulse is outside the allowed range."""


@dataclass
class ServoCal:
    channel: int
    points: list[tuple[float, float]]          # (joint_deg, pulse_us), sorted by deg
    trim_us: float = 0.0                        # fine offset added after the table
    min_us: float = config.SERVO_MIN_US
    max_us: float = config.SERVO_MAX_US

    def __post_init__(self):
        self.points = sorted((float(d), float(u)) for d, u in self.points)

    def validate(self):
        if len(self.points) < 2:
            raise CalibrationError(f"channel {self.channel}: needs at least 2 points")
        degs = [d for d, _ in self.points]
        if len(set(degs)) != len(degs):
            raise CalibrationError(f"channel {self.channel}: two points at the same angle")
        steps = [b[1] - a[1] for a, b in zip(self.points, self.points[1:])]
        if not (all(s > 0 for s in steps) or all(s < 0 for s in steps)):
            raise CalibrationError(
                f"channel {self.channel}: pulses must all rise or all fall with angle "
                f"(got {self.points})")
        if not self.min_us < self.max_us:
            raise CalibrationError(f"channel {self.channel}: min_us must be below max_us")

    @property
    def direction(self) -> int:
        """+1 if a longer pulse moves the joint to a larger angle, else -1."""
        return 1 if self.points[-1][1] > self.points[0][1] else -1

    @property
    def us_per_deg(self) -> float:
        (d0, u0), (d1, u1) = self.points[0], self.points[-1]
        return abs(u1 - u0) / (d1 - d0)

    def _segment(self, i):
        (d0, u0), (d1, u1) = self.points[i], self.points[i + 1]
        return d0, u0, (u1 - u0) / (d1 - d0)

    def pulse_for(self, deg: float) -> float:
        """Pulse (us) for a joint angle, before the absolute limit check."""
        pts = self.points
        i = 0
        while i < len(pts) - 2 and deg > pts[i + 1][0]:
            i += 1
        d0, u0, slope = self._segment(i)
        return u0 + (deg - d0) * slope + self.trim_us

    def angle_for(self, us: float) -> float:
        """Joint angle for a pulse: the inverse of pulse_for."""
        target = us - self.trim_us
        pts = self.points
        sign = self.direction
        i = 0
        while i < len(pts) - 2 and (target - pts[i + 1][1]) * sign > 0:
            i += 1
        d0, u0, slope = self._segment(i)
        return d0 + (target - u0) / slope

    def to_json(self):
        return dict(channel=self.channel, points=[list(p) for p in self.points],
                    trim_us=self.trim_us, min_us=self.min_us, max_us=self.max_us)

    @classmethod
    def from_json(cls, d):
        return cls(channel=int(d["channel"]), points=[tuple(p) for p in d["points"]],
                   trim_us=float(d.get("trim_us", 0.0)),
                   min_us=float(d.get("min_us", config.SERVO_MIN_US)),
                   max_us=float(d.get("max_us", config.SERVO_MAX_US)))


@dataclass
class JointCal:
    id: str
    servos: list[ServoCal]                     # first is the leader
    limits: tuple[float, float]
    calibrated_on: str | None = None           # ISO date, None = still the defaults

    @property
    def calibrated(self) -> bool:
        return self.calibrated_on is not None

    @property
    def leader(self) -> ServoCal:
        return self.servos[0]

    def validate(self):
        if not self.servos:
            raise CalibrationError(f"{self.id}: no servos")
        lo, hi = self.limits
        if not lo < hi:
            raise CalibrationError(f"{self.id}: limits must be (low, high)")
        for s in self.servos:
            s.validate()
        for deg in (lo, hi):
            try:
                self.pulses_for(deg)
            except LimitError as e:
                raise CalibrationError(f"{self.id}: soft limit {deg} deg is unreachable: {e}")

    def pulses_for(self, deg: float, *, check_limits: bool = True) -> list[tuple[int, float]]:
        """[(channel, pulse_us)] that put this joint at `deg`, one per servo."""
        lo, hi = self.limits
        if check_limits and not lo <= deg <= hi:
            raise LimitError(f"{self.id}: {deg:g} deg is outside the limits {lo:g}..{hi:g}")
        out = []
        for s in self.servos:
            us = s.pulse_for(deg)
            if not s.min_us - 1e-6 <= us <= s.max_us + 1e-6:   # float slack at the ends
                raise LimitError(f"{self.id}: {deg:g} deg needs {us:.0f} us on channel "
                                 f"{s.channel}, outside {s.min_us:.0f}..{s.max_us:.0f}")
            out.append((s.channel, us))
        return out

    def reach(self) -> tuple[float, float]:
        """Angles every servo can get to, ignoring the limits."""
        ends = [sorted((s.angle_for(s.min_us), s.angle_for(s.max_us))) for s in self.servos]
        return max(e[0] for e in ends), min(e[1] for e in ends)

    def rezero(self, now: float, deg: float, flip: bool = False):
        """Call the pose now at angle `now` `deg` instead; flip reverses the direction. No pulse changes."""
        for s in self.servos:
            us, slope = s.pulse_for(now), s.us_per_deg * s.direction * (-1 if flip else 1)
            s.points, s.trim_us = [(deg, us), (deg + 10.0, us + 10.0 * slope)], 0.0

    def clamp(self, deg: float) -> float:
        lo, hi = self.limits
        return min(max(deg, lo), hi)

    def to_json(self):
        return dict(limits=list(self.limits), calibrated_on=self.calibrated_on,
                    servos=[s.to_json() for s in self.servos])

    @classmethod
    def from_json(cls, jid, d):
        return cls(id=jid, servos=[ServoCal.from_json(s) for s in d["servos"]],
                   limits=tuple(d["limits"]), calibrated_on=d.get("calibrated_on"))


@dataclass
class Calibration:
    joints: dict[str, JointCal] = field(default_factory=dict)
    pwm_hz: int = config.PWM_HZ

    def __getitem__(self, jid) -> JointCal:
        if jid not in self.joints:
            raise KeyError(f"unknown joint {jid!r}; joints are {', '.join(self.joints)}")
        return self.joints[jid]

    def validate(self):
        seen = {}
        for j in self.joints.values():
            j.validate()
            for s in j.servos:
                if s.channel in seen:
                    raise CalibrationError(
                        f"channel {s.channel} is used by both {seen[s.channel]} and {j.id}")
                seen[s.channel] = j.id

    def mark_calibrated(self, jid):
        self[jid].calibrated_on = date.today().isoformat()

    def to_json(self):
        return dict(
            version=FORMAT_VERSION,
            pwm_hz=self.pwm_hz,
            note="points are [joint_deg, pulse_us]. Recalibrate after changing a servo or horn.",
            joints={jid: j.to_json() for jid, j in self.joints.items()},
        )

    @classmethod
    def from_json(cls, d):
        if d.get("version") != FORMAT_VERSION:
            raise CalibrationError(f"unsupported calibration version {d.get('version')!r}")
        cal = cls(joints={jid: JointCal.from_json(jid, j) for jid, j in d["joints"].items()},
                  pwm_hz=int(d.get("pwm_hz", config.PWM_HZ)))
        cal.validate()
        return cal

    def save(self, path: Path | str = DEFAULT_PATH):
        self.validate()
        path = Path(path)
        text = json.dumps(self.to_json(), indent=2) + "\n"
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                f.write(text)
            os.replace(tmp, path)
        except BaseException:
            os.unlink(tmp)
            raise

    @classmethod
    def load(cls, path: Path | str = DEFAULT_PATH) -> "Calibration":
        """Load the file, or the uncalibrated defaults if it doesn't exist."""
        path = Path(path)
        if not path.exists():
            return default_calibration()
        return cls.from_json(json.loads(path.read_text()))


def default_servo(channel: int, travel_deg: float, direction: int, grip: bool,
                  centre_deg: float = 0.0) -> ServoCal:
    """Datasheet guess: 500-2500 us over the full travel, mid pulse at centre_deg."""
    span = config.SERVO_MAX_US - config.SERVO_MIN_US
    if grip:
        lo, hi = config.SERVO_MIN_US, config.SERVO_MAX_US
        if direction < 0:
            lo, hi = hi, lo
        return ServoCal(channel, [(0, lo), (travel_deg, hi)])
    mid = config.SERVO_MID_US
    return ServoCal(channel, [(centre_deg, mid),
                              (centre_deg + travel_deg / 2, mid + direction * span / 2)])


def default_calibration() -> Calibration:
    """Uncalibrated starting point. Followers are assumed mirrored (direction -1)."""
    joints = {}
    for j in config.JOINTS:
        grip = j.get("grip", False)
        servos = [default_servo(ch, j["range"], 1 if i == 0 else -1, grip, sum(j["limits"]) / 2)
                  for i, ch in enumerate(j["channels"])]
        joints[j["id"]] = JointCal(j["id"], servos, tuple(j["limits"]))
    cal = Calibration(joints)
    cal.validate()
    return cal


def from_servos_yaml(path: Path | str) -> tuple[Calibration, list[str]]:
    """Read the prof's servos.yaml (pulse = zero_us + dir * us_per_deg * angle).

    Returns the calibration and a list of warnings. Board B channels 16-19 move
    to sockets 12-15, as the prof's hw.py does for one board.
    """
    import yaml
    servos = yaml.safe_load(Path(path).read_text())["servos"]
    warnings = []
    joints = {}
    for spec in config.JOINTS:
        jid = spec["id"]
        theirs = "hand" if jid == "grip" else jid
        names = sorted((n for n, s in servos.items() if s["joint"] == theirs),
                       key=lambda n: n.endswith("_l"))          # right-hand servo first
        if not names:
            raise CalibrationError(f"servos.yaml has no servo for {theirs}")
        cals, lo, hi, done = [], -1e9, 1e9, True
        for n in names:
            s = servos[n]
            ch = int(s["channel"])
            if ch >= 16 and all(c < 16 for j in config.JOINTS for c in j["channels"]):
                ch -= 4
            zero, k, d = float(s["zero_us"]), float(s["us_per_deg"]), int(s["dir"])
            cals.append(ServoCal(ch, [(0.0, zero), (10.0, zero + d * k * 10.0)]))
            lo, hi = max(lo, float(s["lo_deg"])), min(hi, float(s["hi_deg"]))
            done = done and bool(s.get("calibrated"))
        if [c.channel for c in cals] != spec["channels"]:
            warnings.append(f"{jid}: channels {[c.channel for c in cals]} in servos.yaml, "
                            f"{spec['channels']} in arm/config.py")
        if not done:
            warnings.append(f"{jid}: not calibrated in servos.yaml")
        joints[jid] = JointCal(jid, cals, (lo, hi),
                               date.today().isoformat() if done else None)
    cal = Calibration(joints)
    cal.validate()
    return cal, warnings
