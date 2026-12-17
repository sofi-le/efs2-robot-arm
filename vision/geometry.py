"""Pixel + depth -> point in the camera -> point in the arm's coordinates.

Camera coordinates (RealSense optical frame): x right, y down, z out of the
lens, metres. Arm coordinates: the HUD/CAD frame, millimetres, z up, x along
the arm's home direction, origin at the base pivot.

The D455 sits on a pillar on the TURRET, centred behind the arm, so it turns
with the base. Its transform is therefore stored in the turret frame (the arm
frame with the base at 0): once measured, it stays right whatever the base
angle. To get a point in the fixed arm frame, rotate by the base angle.

The numbers below are a PLACEHOLDER built from rough measurements:
  - lens 19 in (483 mm) above the turret top,
  - 85 mm behind the base axis (new CAD: post behind the electronics mast),
  - centred left-right,
  - tilt: NOT MEASURED YET (aimed at the bench 250 mm in front of the base).
Put the real tilt in TILT_DOWN_DEG, and later replace the whole thing with a
measured camera_extrinsics.json (camera-to-arm calibration).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .camera import Intrinsics

EXTRINSICS_PATH = Path(__file__).resolve().parent.parent / "camera_extrinsics.json"

TURRET_TOP_Z_MM = 78.0          # top of turret_deck in the CAD (arm frame)
CAMERA_ABOVE_TURRET_MM = 483.0  # 19 in, measured on the arm
CAMERA_BEHIND_MM = 85.0         # behind the base axis: from the CAD, check on the arm
TILT_DOWN_DEG = None            # degrees below horizontal: MEASURE IT (None = aim at AIM_POINT_MM)
AIM_POINT_MM = np.array([250.0, 0.0, -144.0])   # on the bench in front of the arm


def turret_mount(above_turret_mm=CAMERA_ABOVE_TURRET_MM, behind_mm=CAMERA_BEHIND_MM,
                 tilt_down_deg=TILT_DOWN_DEG) -> np.ndarray:
    """4x4 turret<-camera transform for a camera centred behind the arm, looking forward."""
    eye = np.array([-behind_mm, 0.0, TURRET_TOP_Z_MM + above_turret_mm])
    if tilt_down_deg is None:
        target = AIM_POINT_MM
    else:
        t = np.radians(tilt_down_deg)
        target = eye + np.array([np.cos(t), 0.0, -np.sin(t)])
    return look_at(eye, target)


def rot_z(deg: float) -> np.ndarray:
    """Rotation about the base axis (z up), counter-clockwise seen from above."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def base_angle_to(p_arm_mm) -> float:
    """Base angle (deg, same sign as rot_z) that points the arm at this point."""
    return float(np.degrees(np.arctan2(p_arm_mm[1], p_arm_mm[0])))


def deproject(u: float, v: float, depth_m: float, intr: Intrinsics) -> np.ndarray:
    """Pixel (u, v) at depth z -> (x, y, z) in camera coordinates, metres."""
    return np.array([(u - intr.cx) / intr.fx * depth_m,
                     (v - intr.cy) / intr.fy * depth_m,
                     depth_m])


def project(p_cam_m: np.ndarray, intr: Intrinsics) -> tuple[float, float]:
    x, y, z = p_cam_m
    return intr.fx * x / z + intr.cx, intr.fy * y / z + intr.cy


BENCH_Z_MM = -144.0             # bench top in the arm frame


def on_plane(u: float, v: float, intr: Intrinsics, cam2arm: "CameraToArm",
             plane_z_mm: float, base_deg: float = 0.0) -> np.ndarray | None:
    """No depth: where the pixel's sight line meets the height plane_z_mm (arm frame, mm).

    Works when the fruit sits at a known height, e.g. plane_z = table + half the fruit.
    None if the line never comes down to that height (pixel above the horizon).
    """
    ray = np.array([(u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, 1.0])
    origin = cam2arm.T[:3, 3]
    d = cam2arm.T[:3, :3] @ ray
    if d[2] >= -1e-9:
        return None
    t = (plane_z_mm - origin[2]) / d[2]
    if t <= 0:
        return None
    return rot_z(base_deg) @ (origin + t * d)


def look_at(eye_mm, target_mm, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """4x4 arm<-camera transform for a camera at `eye` looking at `target`."""
    eye, target, up = (np.asarray(a, float) for a in (eye_mm, target_mm, up))
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([right, down, fwd])   # columns: camera x, y, z in arm frame
    T[:3, 3] = eye
    return T


class CameraToArm:
    """Camera on the turret: T maps camera points to the TURRET frame (base at 0)."""

    def __init__(self, T_turret_cam: np.ndarray, measured: bool):
        self.T = np.asarray(T_turret_cam, float)
        self.measured = measured

    @classmethod
    def load(cls, path: Path | str = EXTRINSICS_PATH) -> "CameraToArm":
        path = Path(path)
        if path.exists():
            d = json.loads(path.read_text())
            return cls(np.array(d["T_turret_cam"]), measured=True)
        return cls(turret_mount(), measured=False)

    def save(self, path: Path | str = EXTRINSICS_PATH):
        Path(path).write_text(json.dumps(
            {"note": "4x4 transform, camera optical frame (m, scaled to mm) -> turret frame "
                     "(arm frame with the base at 0 deg, mm). The camera turns with the base.",
             "T_turret_cam": self.T.round(6).tolist()}, indent=2) + "\n")

    def to_turret(self, p_cam_m: np.ndarray) -> np.ndarray:
        """Camera point in metres -> turret-frame point in millimetres."""
        return self.T[:3, :3] @ (np.asarray(p_cam_m) * 1000.0) + self.T[:3, 3]

    def to_arm(self, p_cam_m: np.ndarray, base_deg: float = 0.0) -> np.ndarray:
        """Camera point in metres -> fixed arm-frame point in mm, with the base at base_deg."""
        return rot_z(base_deg) @ self.to_turret(p_cam_m)
