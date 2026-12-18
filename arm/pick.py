"""Planning a pick: approach path, lift, and a safe order to move the joints."""
from __future__ import annotations

import itertools
import math

from . import ik

# Arm folded up and back so the turret camera can see the bench (hides the
# least of the work area of all safe poses; checked in the simulator).
LOOK_POSE = {"base": 0.0, "shoulder": 98.3, "elbow": -137.2, "wrist": -15.1}
# The look pose still hides a strip straight ahead, 180-300 mm out, so look
# again with the base turned.
LOOK_BASES = (0.0, -30.0, 30.0)

APPROACH_MM = 80.0      # start up to this far back along the hand
MIN_APPROACH_MM = 40.0  # at least this much straight run-in
PUSH_PAST_MM = 25.0     # keep pushing past the centre until the palm switch trips
LIFT_MM = 80.0
STEP_MM = 10.0
ARM_JOINTS = ("base", "shoulder", "elbow", "wrist")


def _along(p, d, s):
    return tuple(p[i] + s * d[i] for i in range(3))


def hand_dir(x: float, y: float, pitch: float) -> tuple[float, float, float]:
    """Unit vector the hand points along, toward (x, y) at this pitch."""
    b = math.atan2(y, x)
    p = math.radians(pitch)
    return (math.cos(b) * math.cos(p), math.sin(b) * math.cos(p), math.sin(p))


def plan_grasp(x: float, y: float, z: float, limits=None, pitch=None) -> dict:
    """Waypoints (joint angles) to grab a fruit centred at (x, y, z).

    The hand slides in along its own axis, so the fingers close around the
    fruit. Returns {pitch, approach: [...], lift}; approach[i_target] is the
    fruit centre. Raises ik.Unreachable if no hand angle works for the whole path.
    """
    limits = limits or ik.default_limits()
    target = (x, y, z)
    lift = (x, y, z + LIFT_MM)
    offsets = [-APPROACH_MM + i * STEP_MM for i in range(int((APPROACH_MM + PUSH_PAST_MM) / STEP_MM) + 1)]
    order = ([pitch] if pitch is not None else []) + [q for q in ik.PITCHES if q != pitch]
    for p in order:
        d = hand_dir(x, y, p)
        sol = {}
        for off in offsets:
            try:
                sol[off] = ik.solve(*_along(target, d, off), pitch=p, limits=limits)[0]
            except ik.Unreachable:
                pass
        if any(off not in sol for off in offsets if -MIN_APPROACH_MM <= off <= 0):
            continue
        try:
            lift_a = ik.solve(*lift, pitch=p, limits=limits)[0]
        except ik.Unreachable:
            continue
        i0 = offsets.index(0.0)          # longest unbroken run through the centre
        lo = i0
        while lo > 0 and offsets[lo - 1] in sol:
            lo -= 1
        hi = i0
        while hi + 1 < len(offsets) and offsets[hi + 1] in sol:
            hi += 1
        path = [sol[o] for o in offsets[lo:hi + 1]]
        return {"pitch": p, "approach": path, "i_target": i0 - lo, "lift": lift_a}
    raise ik.Unreachable(f"no hand angle reaches ({x:.0f}, {y:.0f}, {z:.0f}) "
                         "along a straight approach")


def _safe(pose, limits) -> bool:
    return ik.within({j: pose[j] for j in ARM_JOINTS}, limits) and not ik.hits_something(pose)


def safe_order(cur: dict, goal: dict, limits=None, step_deg: float = 5.0) -> list[str]:
    """Order to move the joints one at a time from cur to goal without hitting anything."""
    limits = limits or ik.default_limits()
    moving = [j for j in ARM_JOINTS if abs(goal[j] - cur[j]) > 1e-6]
    for order in itertools.permutations(moving):
        pose = {j: cur[j] for j in ARM_JOINTS}
        ok = True
        for j in order:
            start = pose[j]
            n = max(1, math.ceil(abs(goal[j] - start) / step_deg))
            for i in range(1, n + 1):
                pose[j] = start + (goal[j] - start) * i / n
                if not _safe(pose, limits):
                    ok = False
                    break
            if not ok:
                break
        if ok:
            return list(order)
    raise ik.Unreachable("no joint order gets there without hitting the riser, bench or camera")
