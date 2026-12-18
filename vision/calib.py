"""Turret camera position: from tape-measure numbers, or fitted to fruit at known spots."""
from __future__ import annotations

import numpy as np

from .geometry import (CAMERA_ABOVE_TURRET_MM, CAMERA_BEHIND_MM, TURRET_TOP_Z_MM,
                       TILT_DOWN_DEG, AIM_POINT_MM, CameraToArm, rot_z)

NAMES = ("behind", "side", "height", "tilt", "yaw", "roll")
UNITS = ("mm", "mm", "mm", "deg", "deg", "deg")
# how far each can drift from the tape-measure guess before the fit pays for it
SPREAD = np.array([40.0, 30.0, 40.0, 25.0, 15.0, 10.0])


def default_params() -> np.ndarray:
    eye = np.array([-CAMERA_BEHIND_MM, 0.0, TURRET_TOP_Z_MM + CAMERA_ABOVE_TURRET_MM])
    d = AIM_POINT_MM - eye
    tilt = (TILT_DOWN_DEG if TILT_DOWN_DEG is not None
            else np.degrees(np.arctan2(-d[2], np.hypot(d[0], d[1]))))
    return np.array([CAMERA_BEHIND_MM, 0.0, CAMERA_ABOVE_TURRET_MM, tilt, 0.0, 0.0])


def params_from(cam2arm: CameraToArm) -> np.ndarray:
    T = cam2arm.T
    right, down, fwd = T[:3, 0], T[:3, 1], T[:3, 2]
    tilt = np.degrees(np.arcsin(np.clip(-fwd[2], -1, 1)))
    yaw = np.degrees(np.arctan2(fwd[1], fwd[0]))
    r0 = np.cross(fwd, [0.0, 0.0, 1.0])
    r0 /= np.linalg.norm(r0)
    roll = np.degrees(np.arctan2(np.dot(np.cross(r0, right), fwd), np.dot(r0, right)))
    return np.array([-T[0, 3], T[1, 3], T[2, 3] - TURRET_TOP_Z_MM, tilt, yaw, roll])


def mount(params) -> CameraToArm:
    """CameraToArm from (behind, side, height, tilt down, yaw left, roll)."""
    behind, side, height, tilt, yaw, roll = params
    t, y, r = np.radians([tilt, yaw, roll])
    fwd = np.array([np.cos(t) * np.cos(y), np.cos(t) * np.sin(y), -np.sin(t)])
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    right, down = np.cos(r) * right + np.sin(r) * down, np.cos(r) * down - np.sin(r) * right
    T = np.eye(4)
    T[:3, :3] = np.column_stack([right, down, fwd])
    T[:3, 3] = [-behind, side, TURRET_TOP_Z_MM + height]
    return CameraToArm(T, measured=True)


def pixel_of(params, p_arm, base_deg, intr):
    T = mount(params).T
    p = T[:3, :3].T @ (rot_z(-base_deg) @ np.asarray(p_arm, float) - T[:3, 3])
    if p[2] <= 1e-6:
        return None
    return np.array([intr.fx * p[0] / p[2] + intr.cx, intr.fy * p[1] / p[2] + intr.cy])


def _residuals(params, samples, prior):
    out = []
    for s in samples:
        uv = pixel_of(params, s["arm"], s["base"], s["intr"])
        out.extend((uv - s["pixel"]) if uv is not None else (1e3, 1e3))
    out.extend((params - prior) / SPREAD * 10.0)     # 10 px per SPREAD of drift
    return np.array(out)


def fit(samples, prior=None, iters=50):
    """Best camera position for samples of {pixel, arm (x, y, z), base, intr}.

    Few samples are fine: anything they don't pin down stays near `prior`.
    Returns (params, mean pixel error, mean position error in mm on each fruit's height).
    """
    prior = default_params() if prior is None else np.asarray(prior, float)
    p = prior.copy()
    lam = 1e-2
    cost = np.sum(_residuals(p, samples, prior) ** 2)
    for _ in range(iters):
        r = _residuals(p, samples, prior)
        J = np.empty((len(r), len(p)))
        for k in range(len(p)):
            dp = np.zeros_like(p)
            dp[k] = 1e-4 * max(1.0, abs(p[k]))
            J[:, k] = (_residuals(p + dp, samples, prior) - r) / dp[k]
        A = J.T @ J
        step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -J.T @ r)
        new = p + step
        new_cost = np.sum(_residuals(new, samples, prior) ** 2)
        if new_cost < cost:
            p, cost, lam = new, new_cost, lam / 3
            if np.max(np.abs(step)) < 1e-6:
                break
        else:
            lam *= 5
    return p, *errors(p, samples)


def errors(params, samples):
    """(mean pixel error, mean mm error) of a camera position on the samples."""
    from .geometry import on_plane
    if not samples:
        return 0.0, 0.0
    cam = mount(params)
    px, mm = [], []
    for s in samples:
        uv = pixel_of(params, s["arm"], s["base"], s["intr"])
        px.append(np.linalg.norm(uv - s["pixel"]) if uv is not None else 1e3)
        q = on_plane(*s["pixel"], s["intr"], cam, s["arm"][2], s["base"])
        mm.append(np.linalg.norm(q - np.asarray(s["arm"])) if q is not None else 1e3)
    return float(np.mean(px)), float(np.mean(mm))


def describe(params) -> dict:
    return {n: round(float(v), 1) for n, v in zip(NAMES, params)}
