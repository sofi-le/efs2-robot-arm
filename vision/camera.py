"""Frames from the D455, the wrist Pi camera, a USB/laptop webcam, or image files."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Intrinsics:
    """Pinhole model of the colour camera (pixels)."""
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def d455_default(cls, width=1280, height=720):
        # Typical D455 colour intrinsics at 1280x720 (~90 deg horizontal FOV),
        # scaled for other sizes. Only for files without their own intrinsics:
        # the real camera reports its exact values.
        s = width / 1280
        return cls(width, height, 640 * s, 640 * s, width / 2, height / 2)

    @classmethod
    def from_hfov(cls, width, height, hfov_deg):
        """Rough intrinsics from the horizontal field of view (no lens calibration)."""
        f = (width / 2) / np.tan(np.radians(hfov_deg) / 2)
        return cls(width, height, f, f, width / 2, height / 2)


@dataclass
class Frame:
    color: np.ndarray                 # HxWx3 uint8, BGR (OpenCV order)
    depth_m: np.ndarray | None        # HxW float32 metres, aligned to color; 0 = no reading
    intrinsics: Intrinsics


class FileCamera:
    """Loads a colour image, plus optionally a depth .npy (metres or millimetres).

    Use it with photos or with frames saved from the real camera by
    `detect_peppers.py --realsense --save DIR`.
    """

    def __init__(self, color_path, depth_path=None, intrinsics_path=None):
        import cv2
        self.color = cv2.imread(str(color_path))
        if self.color is None:
            raise FileNotFoundError(color_path)
        h, w = self.color.shape[:2]
        self.depth = None
        if depth_path:
            d = np.load(depth_path)
            if d.shape != (h, w):
                raise ValueError(f"depth is {d.shape}, colour is {(h, w)}")
            # uint16 from the camera is millimetres; floats are already metres.
            self.depth = (d.astype(np.float32) / 1000) if d.dtype == np.uint16 else d.astype(np.float32)
        if intrinsics_path:
            self.intr = Intrinsics(**json.loads(Path(intrinsics_path).read_text()))
        else:
            self.intr = Intrinsics.d455_default(w, h)

    def read(self) -> Frame:
        return Frame(self.color.copy(), None if self.depth is None else self.depth.copy(), self.intr)

    def close(self):
        pass


class RealSenseCamera:
    """Live D455: colour and depth, with depth aligned to the colour image."""

    def __init__(self, width=1280, height=720, fps=30):
        import pyrealsense2 as rs   # only needed on the machine with the camera
        self.rs = rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        profile = self.pipe.start(cfg)
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)
        # Smooths holes and noise in the depth image.
        self.filters = [rs.spatial_filter(), rs.temporal_filter(), rs.hole_filling_filter()]
        i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.intr = Intrinsics(i.width, i.height, i.fx, i.fy, i.ppx, i.ppy)
        for _ in range(30):          # let auto-exposure settle
            self.pipe.wait_for_frames()

    def read(self) -> Frame:
        frames = self.align.process(self.pipe.wait_for_frames())
        depth = frames.get_depth_frame()
        for f in self.filters:
            depth = f.process(depth)
        color = np.asanyarray(frames.get_color_frame().get_data()).copy()
        depth_m = np.asanyarray(depth.get_data()).astype(np.float32) * self.depth_scale
        return Frame(color, depth_m, self.intr)

    def close(self):
        self.pipe.stop()


class PiCamera:
    """The wrist camera (Pi Camera / Arducam on the ribbon), through picamera2.

    picamera2 comes with Raspberry Pi OS; the venv must be made with
    --system-site-packages to see it. Colour only, no depth.
    """

    def __init__(self, width=1280, height=720, hfov_deg=66.0):
        from picamera2 import Picamera2   # only on the Pi
        # picamera2 also lists USB webcams: pick the ribbon camera.
        cams = Picamera2.global_camera_info()
        ribbon = [i for i, c in enumerate(cams) if "usb" not in c.get("Id", "").lower()]
        if not ribbon:
            found = ", ".join(c.get("Model", "?") for c in cams) or "none"
            raise RuntimeError(f"no ribbon camera found (cameras seen: {found}). "
                               "Check the ribbon cable and run: rpicam-hello --list-cameras")
        self.cam = Picamera2(ribbon[0])
        # "RGB888" in picamera2 is stored B, G, R: the order OpenCV expects.
        cfg = self.cam.create_video_configuration(main={"size": (width, height), "format": "RGB888"})
        self.cam.configure(cfg)
        self.cam.start()
        # Field of view: ~66 deg for Camera Module 3, ~62 for v2. Rough, not calibrated.
        self.intr = Intrinsics.from_hfov(width, height, hfov_deg)
        for _ in range(10):          # let auto-exposure settle
            self.cam.capture_array()

    def read(self) -> Frame:
        return Frame(self.cam.capture_array("main")[:, :, :3].copy(), None, self.intr)

    def close(self):
        self.cam.stop()
        self.cam.close()


class WebCamera:
    """Any camera OpenCV can open (USB webcam, laptop camera). Colour only."""

    def __init__(self, index=0, width=640, height=480, hfov_deg=70.0):
        import sys
        import cv2
        backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            raise RuntimeError(f"could not open camera {index}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3):     # V4L2: 3 = auto
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)      # other backends
        img = None
        for _ in range(90):          # up to ~3 s for auto-exposure to settle
            ok, img = self.cap.read()
            if not ok:
                raise RuntimeError(f"camera {index} gave no picture")
            if img.mean() > 15:
                break
        else:
            print(f"warning: camera {index} is still dark (mean {img.mean():.0f}/255). "
                  "Unplug and replug it, or try another --webcam number.")
        h, w = img.shape[:2]
        self.intr = Intrinsics.from_hfov(w, h, hfov_deg)

    def read(self) -> Frame:
        ok, img = self.cap.read()
        if not ok:
            raise RuntimeError("camera gave no picture")
        return Frame(img, None, self.intr)

    def close(self):
        self.cap.release()
