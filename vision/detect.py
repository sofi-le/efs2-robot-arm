"""Find peppers by colour, then measure how far away each one is.

Two detectors with the same output: colour thresholds (below, no training,
red/orange/yellow only) and a trained YOLO model (vision/yolo.py, any colour
including green). Colour version: thresholds in HSV. Red, orange and yellow peppers stand
out well from leaves and a plain background. Green peppers look like leaves to
a colour threshold; they're off by default and need a trained model (YOLO or
similar) to be reliable. detect() returns the same Detection objects either
way, so a model can replace the colour step later without changing the rest.

Tune the thresholds on photos from the real setup (lighting changes them most):
    python3 detect_peppers.py --image photo.png --show-mask
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# OpenCV HSV: hue 0-179, saturation and value 0-255. Red wraps round 0.
COLOR_RANGES = {
    "red":    [((0, 120, 70), (8, 255, 255)), ((165, 120, 70), (179, 255, 255))],
    "orange": [((9, 120, 90), (20, 255, 255))],
    "yellow": [((21, 100, 100), (34, 255, 255))],
    "green":  [((35, 80, 50), (85, 255, 255))],
}


@dataclass
class Config:
    colors: tuple[str, ...] = ("red", "orange", "yellow")
    min_area_px: int = 800           # smaller blobs are noise or far away
    max_area_frac: float = 0.5       # bigger than half the image: not a pepper
    min_solidity: float = 0.75       # area / convex hull area; leaves and stems score low
    max_aspect: float = 3.0          # long thin blobs are stems or edges
    depth_range_m: tuple[float, float] = (0.15, 1.5)   # ignore readings outside this
    blur: int = 5
    ranges: dict = field(default_factory=lambda: COLOR_RANGES)


@dataclass
class Detection:
    color: str                           # colour name, or the YOLO class name
    bbox: tuple[int, int, int, int]      # x, y, w, h in pixels
    center_px: tuple[float, float]       # mask centroid (u, v)
    area_px: int
    solidity: float
    depth_m: float | None = None         # median depth over the pepper, None = no reading
    contour: np.ndarray | None = field(default=None, repr=False)
    conf: float | None = None            # model confidence (YOLO); None for colour

    @property
    def score(self) -> float:
        """Confidence 0-1: the model's, or for colour, solid large blobs score higher."""
        if self.conf is not None:
            return float(self.conf)
        return float(min(1.0, self.solidity * min(1.0, self.area_px / 5000) ** 0.25))


def color_mask(bgr: np.ndarray, color: str, cfg: Config) -> np.ndarray:
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (cfg.blur, cfg.blur), 0), cv2.COLOR_BGR2HSV)
    mask = np.zeros(bgr.shape[:2], np.uint8)
    for lo, hi in cfg.ranges[color]:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)              # remove specks
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)  # fill highlights
    return mask


def median_depth(depth_m: np.ndarray, contour: np.ndarray, cfg: Config) -> float | None:
    """Median depth inside the pepper, shrunk a little to avoid its edges."""
    mask = np.zeros(depth_m.shape, np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    mask = cv2.erode(mask, np.ones((9, 9), np.uint8))
    d = depth_m[mask > 0]
    lo, hi = cfg.depth_range_m
    d = d[(d > lo) & (d < hi)]
    return float(np.median(d)) if d.size >= 20 else None


def detect(frame_bgr: np.ndarray, depth_m: np.ndarray | None = None,
           cfg: Config | None = None) -> list[Detection]:
    """All peppers in the image, best first."""
    cfg = cfg or Config()
    h, w = frame_bgr.shape[:2]
    out = []
    for color in cfg.colors:
        contours, _ = cv2.findContours(color_mask(frame_bgr, color, cfg),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < cfg.min_area_px or area > cfg.max_area_frac * w * h:
                continue
            hull = cv2.contourArea(cv2.convexHull(c))
            solidity = area / hull if hull else 0
            x, y, bw, bh = cv2.boundingRect(c)
            if solidity < cfg.min_solidity or max(bw, bh) / max(1, min(bw, bh)) > cfg.max_aspect:
                continue
            m = cv2.moments(c)
            det = Detection(color, (x, y, bw, bh), (m["m10"] / m["m00"], m["m01"] / m["m00"]),
                            int(area), float(solidity), contour=c)
            if depth_m is not None:
                det.depth_m = median_depth(depth_m, c, cfg)
                if det.depth_m is None:
                    continue          # no usable depth: can't be reached, skip it
            out.append(det)
    out.sort(key=lambda d: d.score, reverse=True)
    return out


def draw(frame_bgr: np.ndarray, dets: list[Detection], labels: list[str] | None = None):
    img = frame_bgr.copy()
    for i, d in enumerate(dets):
        x, y, w, h = d.bbox
        cv2.drawContours(img, [d.contour], -1, (255, 255, 0), 2)
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        u, v = map(int, d.center_px)
        cv2.drawMarker(img, (u, v), (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
        text = labels[i] if labels else f"{d.color} {d.score:.2f}"
        cv2.putText(img, text, (x, max(15, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(img, text, (x, max(15, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img
