"""Pepper detection with a trained YOLO model (Ultralytics).

Gives the same Detection objects as the colour detector, so depth, arm
coordinates and drawing work unchanged. Works with box models (yolo11n.pt)
and segmentation models (yolo11n-seg.pt); with segmentation the pepper's
outline is used for its centre and depth, which is more accurate.

Train it first: see vision/YOLO.md. Then:
    python3 detect_peppers.py --image photo.jpg --yolo peppers.pt

On the Pi 5, export to NCNN for speed and pass the exported folder instead:
    yolo export model=peppers.pt format=ncnn      ->  peppers_ncnn_model/
"""
from __future__ import annotations

import cv2
import numpy as np

from .detect import Config, Detection, median_depth


def _np(x):
    """Tensor or array -> numpy array."""
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


class YoloDetector:
    def __init__(self, model, conf: float = 0.4, imgsz: int = 640, classes=None):
        """`model` is a path (.pt, or an exported folder) or a loaded model.

        `classes`: only keep these class names (None = all).
        """
        if isinstance(model, str) or hasattr(model, "__fspath__"):
            from ultralytics import YOLO    # pip install ultralytics
            model = YOLO(str(model))
        self.model = model
        self.conf = conf
        self.imgsz = imgsz
        self.classes = set(classes) if classes else None
        known = getattr(model, "names", None)          # {0: "person", ...} on YOLO models
        if self.classes and known:
            known = set(known.values() if isinstance(known, dict) else known)
            if self.classes - known:
                raise ValueError(f"model doesn't know {sorted(self.classes - known)}; "
                                 f"its classes are: {', '.join(sorted(known))}")

    def detect(self, frame_bgr: np.ndarray, depth_m: np.ndarray | None = None,
               cfg: Config | None = None) -> list[Detection]:
        cfg = cfg or Config()
        h, w = frame_bgr.shape[:2]
        res = self.model.predict(frame_bgr, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        names = res.names
        boxes = _np(res.boxes.xyxy) if len(res.boxes) else np.zeros((0, 4))
        confs = _np(res.boxes.conf) if len(res.boxes) else np.zeros(0)
        clss = _np(res.boxes.cls).astype(int) if len(res.boxes) else np.zeros(0, int)
        polys = res.masks.xy if getattr(res, "masks", None) is not None else None

        out = []
        for i, ((x1, y1, x2, y2), c, k) in enumerate(zip(boxes, confs, clss)):
            label = names[int(k)]
            if self.classes and label not in self.classes:
                continue
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(w, int(round(x2))), min(h, int(round(y2)))
            if x2 <= x1 or y2 <= y1:
                continue
            if polys is not None and len(polys[i]) >= 3:
                contour = np.asarray(polys[i], np.int32).reshape(-1, 1, 2)
                m = cv2.moments(contour)
                area = cv2.contourArea(contour)
                center = ((m["m10"] / m["m00"], m["m01"] / m["m00"]) if m["m00"]
                          else ((x1 + x2) / 2, (y1 + y2) / 2))
                depth_contour = contour
            else:
                contour = np.array([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], np.int32)
                area = (x2 - x1) * (y2 - y1)
                center = ((x1 + x2) / 2, (y1 + y2) / 2)
                # A box includes background at its corners: use its middle half for depth.
                qx, qy = (x2 - x1) // 4, (y2 - y1) // 4
                depth_contour = np.array([[[x1 + qx, y1 + qy]], [[x2 - qx, y1 + qy]],
                                          [[x2 - qx, y2 - qy]], [[x1 + qx, y2 - qy]]], np.int32)
            det = Detection(label, (x1, y1, x2 - x1, y2 - y1), center, int(area), 1.0,
                            contour=contour, conf=float(c))
            if depth_m is not None:
                det.depth_m = median_depth(depth_m, depth_contour, cfg)
                if det.depth_m is None:
                    continue           # no usable depth: can't be reached, skip it
            out.append(det)
        out.sort(key=lambda d: d.score, reverse=True)
        return out
