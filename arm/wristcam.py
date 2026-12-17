"""Wrist camera: aim it at a fruit and correct the fruit's position from what it sees."""
from __future__ import annotations

import math

from . import ik

CAM_ALONG_MM = -7.5     # lens from the wrist pivot, along the hand (CAD)
CAM_UP_MM = 42.5        # lens above the hand's centre line (CAD)
LOOK_MM = (300.0, 260.0, 350.0, 400.0)   # lens to fruit when looking, tried in order (tips are at 220)
FLIPPED = False         # True if the camera is mounted upside down
TOL_PX = 10.0
TRIES = 3


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _add(a, b, s=1.0):
    return tuple(x + s * y for x, y in zip(a, b))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _axes(base_deg, pitch_deg):
    b, p = math.radians(base_deg), math.radians(pitch_deg)
    fwd = (math.cos(b) * math.cos(p), math.sin(b) * math.cos(p), math.sin(p))
    up = (-math.cos(b) * math.sin(p), -math.sin(b) * math.sin(p), math.cos(p))
    left = (-math.sin(b), math.cos(b), 0.0)
    return fwd, up, left


def _hand_pitch(angles):
    return ik.HOME_A2 + angles.get("shoulder", 0.0) + angles.get("elbow", 0.0) \
        - ik.HOME_A2 + angles.get("wrist", 0.0)


def cam_pose(angles):
    """Lens position and its (right, down, forward) axes in the arm frame."""
    pitch = _hand_pitch(angles)
    fwd, up, left = _axes(angles.get("base", 0.0), pitch)
    grab = ik.forward(angles)
    o = _add(_add(grab, fwd, CAM_ALONG_MM - ik.L3), up, CAM_UP_MM)
    right, down = tuple(-v for v in left), tuple(-v for v in up)
    if FLIPPED:
        right, down = left, up
    return o, right, down, fwd


def project(p, angles, intr):
    """Pixel (u, v) where the point p shows up, or None if behind the lens."""
    o, right, down, fwd = cam_pose(angles)
    d = _sub(p, o)
    z = _dot(d, fwd)
    if z <= 1e-6:
        return None
    return intr.cx + intr.fx * _dot(d, right) / z, intr.cy + intr.fy * _dot(d, down) / z


def look_pose(target, pitch=None, limits=None):
    """Joint angles that put the fruit on the camera's centre line, one of LOOK_MM away."""
    limits = limits or ik.default_limits()
    base = math.degrees(math.atan2(target[1], target[0]))
    reasons = []
    pitches = [pitch] if pitch is not None else ik.PITCHES
    for dist in LOOK_MM:
        for p in pitches:
            fwd, up, _ = _axes(base, p)
            grab = _add(_add(target, fwd, ik.L3 - CAM_ALONG_MM - dist), up, -CAM_UP_MM)
            try:
                return ik.solve(*grab, pitch=p, limits=limits)[0]
            except ik.Unreachable as e:
                reasons.append(str(e))
    raise ik.Unreachable("no pose lets the wrist camera see it: " + reasons[0])


def corrected(target, angles, pixel, intr):
    """Where the fruit really is, from the pixel it shows up at (same distance as target)."""
    o, right, down, fwd = cam_pose(angles)
    u, v = pixel
    ray = _add(_add(fwd, right, (u - intr.cx) / intr.fx), down, (v - intr.cy) / intr.fy)
    t = _dot(_sub(target, o), fwd) / _dot(ray, fwd)
    return _add(o, ray, t)
