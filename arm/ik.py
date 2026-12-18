"""Inverse kinematics: a point for the grab point -> joint angles."""
from __future__ import annotations

import math

from . import config

# Pivots in the side view (x out, z up), from hud/arm-data.js
SHOULDER = (0.0, 106.0)
ELBOW = (139.45, 194.2)
WRIST = (228.0, 106.0)
GRASP_X = 415.0                 # between the finger pads at home (HUD tip marker)

L1 = math.dist(SHOULDER, ELBOW)                 # upper arm, ~165 mm
L2 = math.dist(ELBOW, WRIST)                    # forearm, ~125 mm
L3 = GRASP_X - WRIST[0]                         # wrist pivot to grab point, 187 mm
# Joint zeros as in the prof's servos.yaml: shoulder 0 = upper arm level, elbow 0 =
# forearm in line with the upper arm, wrist 0 = hand in line with the forearm.
HUD_A1 = math.degrees(math.atan2(ELBOW[1] - SHOULDER[1], ELBOW[0] - SHOULDER[0]))    # ~32.3
HUD_A2 = math.degrees(math.atan2(WRIST[1] - ELBOW[1], WRIST[0] - ELBOW[0]))          # ~-45
# Resting pose: the arm as drawn in the HUD (hand level, grab point at GRASP_X).
HOME_POSE = {"base": 0.0, "shoulder": HUD_A1, "elbow": HUD_A2 - HUD_A1, "wrist": -HUD_A2,
             "roll": 0.0, "grip": 0.0}

BENCH_Z = -144.0
RISER = (-134.0, 80.0, 106.0, 6.0)      # x from, x to, half width, top z (with the base plate)
CLEARANCE = 10.0
# Camera pillar on the turret, behind the arm (side view, turns with the base):
# (front x, bottom z) for the post, then for the camera head.
PILLAR = [(-111.0, 84.0), (-85.0, 519.0)]
LINK_RADIUS = {"upper": 30.0, "fore": 40.0}   # how far each link reaches below its centre line
# Lowest outline of the hand, fingers open: (mm along the hand from the wrist
# pivot, mm below its centre line), measured in the HUD.
HAND_LOW = [(-20, -40), (80, -40), (100, -56), (120, -73), (150, -86), (200, -83)]

# Hand angles tried in order when none is given: level first, then tilting down.
PITCHES = list(range(0, -91, -5)) + list(range(5, 46, 5))


class Unreachable(ValueError):
    pass


def default_limits(cal=None) -> dict[str, tuple[float, float]]:
    """Limits from arm/config.py, narrowed to the calibration's if one is given."""
    lims = {j["id"]: tuple(j["limits"]) for j in config.JOINTS}
    if cal is not None:
        for jid, (lo, hi) in lims.items():
            clo, chi = cal[jid].limits
            lims[jid] = (max(lo, clo), min(hi, chi))
    return lims


def forward(angles: dict[str, float]) -> tuple[float, float, float]:
    """Joint angles -> grab point (x, y, z)."""
    a1 = angles.get("shoulder", 0.0)
    a2 = a1 + angles.get("elbow", 0.0)
    a3 = a2 + angles.get("wrist", 0.0)          # hand angle from horizontal
    r = (SHOULDER[0] + L1 * math.cos(math.radians(a1)) + L2 * math.cos(math.radians(a2))
         + L3 * math.cos(math.radians(a3)))
    h = (SHOULDER[1] + L1 * math.sin(math.radians(a1)) + L2 * math.sin(math.radians(a2))
         + L3 * math.sin(math.radians(a3)))
    b = math.radians(angles.get("base", 0.0))
    return r * math.cos(b), r * math.sin(b), h


def solve_pitch(x: float, y: float, z: float, pitch: float) -> dict[str, float]:
    """Joint angles for one hand angle (deg from horizontal, - = down). No limit check."""
    base = math.degrees(math.atan2(y, x))
    r = math.hypot(x, y) - SHOULDER[0]
    h = z - SHOULDER[1]
    p = math.radians(pitch)
    rw, hw = r - L3 * math.cos(p), h - L3 * math.sin(p)      # wrist pivot
    d = math.hypot(rw, hw)
    if d > L1 + L2 or d < abs(L1 - L2):
        raise Unreachable(f"wrist would be {d:.0f} mm from the shoulder "
                          f"(reach {abs(L1 - L2):.0f}-{L1 + L2:.0f})")
    alpha = math.atan2(hw, rw)
    gamma = math.acos((L1**2 + d**2 - L2**2) / (2 * L1 * d))     # law of cosines
    eps = math.acos((L1**2 + L2**2 - d**2) / (2 * L1 * L2))
    a1 = math.degrees(alpha + gamma)                              # elbow up
    a2 = a1 - (180.0 - math.degrees(eps))
    return {"base": base,
            "shoulder": a1,
            "elbow": a2 - a1,
            "wrist": pitch - a2}


def low_points(angles: dict[str, float]) -> list[tuple[float, float]]:
    """(out, z) of the arm's underside in the side view: links and open hand."""
    a1 = math.radians(angles.get("shoulder", 0.0))
    a2 = a1 + math.radians(angles.get("elbow", 0.0))
    p = a2 + math.radians(angles.get("wrist", 0.0))
    ex, ez = SHOULDER[0] + L1 * math.cos(a1), SHOULDER[1] + L1 * math.sin(a1)
    wx, wz = ex + L2 * math.cos(a2), ez + L2 * math.sin(a2)
    pts = []
    for (x0, z0), (x1, z1), rad in (((SHOULDER[0], SHOULDER[1]), (ex, ez), LINK_RADIUS["upper"]),
                                     ((ex, ez), (wx, wz), LINK_RADIUS["fore"])):
        for i in range(9):
            t = i / 8
            pts.append((x0 + (x1 - x0) * t, z0 + (z1 - z0) * t - rad))
    pts += [(wx + u * math.cos(p) - w * math.sin(p), wz + u * math.sin(p) + w * math.cos(p))
            for u, w in HAND_LOW]
    return pts


def floor_z(x: float, y: float) -> float:
    """Height of whatever is under (x, y): the riser near the base, else the bench."""
    x0, x1, half, top = RISER
    pad = LINK_RADIUS["fore"]            # links are a few cm wide
    return top if x0 - pad <= x <= x1 + pad and abs(y) <= half + pad else BENCH_Z


def centre_points(angles: dict[str, float]) -> list[tuple[float, float]]:
    """(out, z) along the arm's centre line, elbow to grab point."""
    a1 = math.radians(angles.get("shoulder", 0.0))
    a2 = a1 + math.radians(angles.get("elbow", 0.0))
    p = a2 + math.radians(angles.get("wrist", 0.0))
    ex, ez = SHOULDER[0] + L1 * math.cos(a1), SHOULDER[1] + L1 * math.sin(a1)
    wx, wz = ex + L2 * math.cos(a2), ez + L2 * math.sin(a2)
    pts = [(ex + (wx - ex) * i / 8, ez + (wz - ez) * i / 8) for i in range(9)]
    return pts + [(wx + u * math.cos(p), wz + u * math.sin(p)) for u in range(0, 201, 25)]


def hits_pillar(angles: dict[str, float]) -> bool:
    pad = 20.0                          # matches the HUD: 25 mm gap is clear
    return any(r < front + pad and z > bottom - pad
               for r, z in centre_points(angles) for front, bottom in PILLAR)


def hits_something(angles: dict[str, float]) -> bool:
    """True if the arm would come within CLEARANCE of the riser, bench or camera pillar."""
    b = math.radians(angles.get("base", 0.0))
    return hits_pillar(angles) or any(z < floor_z(r * math.cos(b), r * math.sin(b)) + CLEARANCE
                                      for r, z in low_points(angles))


def within(angles: dict[str, float], limits) -> bool:
    return all(limits[j][0] <= a <= limits[j][1] for j, a in angles.items())


def solve(x: float, y: float, z: float, pitch: float | None = None,
          limits=None) -> tuple[dict[str, float], float]:
    """Joint angles that put the grab point at (x, y, z), and the hand angle used.

    With no pitch, tries PITCHES in order and returns the first one inside the limits.
    """
    limits = limits or default_limits()
    reasons = []
    for p in ([pitch] if pitch is not None else PITCHES):
        try:
            angles = solve_pitch(x, y, z, p)
        except Unreachable as e:
            reasons.append(str(e))
            continue
        bad = [j for j, a in angles.items() if not limits[j][0] <= a <= limits[j][1]]
        if bad:
            reasons.append(f"hand {p:g} deg: {', '.join(bad)} out of limits")
        elif hits_something(angles):
            reasons.append(f"hand {p:g} deg: arm would hit the riser, bench or camera")
        else:
            return angles, p
    raise Unreachable(f"can't reach ({x:.0f}, {y:.0f}, {z:.0f}): "
                      + (reasons[0] if len(reasons) == 1 else "no hand angle works"))
