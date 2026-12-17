"""YOLO wrapper, tested with a stand-in model (no ultralytics needed)."""
import unittest
from types import SimpleNamespace

import numpy as np

from vision.yolo import YoloDetector


class Boxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = np.array(xyxy, float), np.array(conf), np.array(cls)

    def __len__(self):
        return len(self.conf)


class FakeModel:
    """Mimics ultralytics YOLO.predict()[0]."""

    def __init__(self, xyxy, conf, cls, masks=None, names=None):
        self.res = SimpleNamespace(boxes=Boxes(xyxy, conf, cls),
                                   names=names or {0: "pepper", 1: "leaf"},
                                   masks=SimpleNamespace(xy=masks) if masks else None)
        self.calls = []

    def predict(self, img, conf, imgsz, verbose):
        self.calls.append(conf)
        return [self.res]


IMG = np.zeros((480, 640, 3), np.uint8)


class Yolo(unittest.TestCase):
    def test_boxes_become_detections(self):
        m = FakeModel([[100, 100, 200, 220], [300, 50, 360, 120]], [0.6, 0.9], [0, 0])
        dets = YoloDetector(m, conf=0.3).detect(IMG)
        self.assertEqual(m.calls, [0.3])
        self.assertEqual([d.score for d in dets], [0.9, 0.6])          # best first
        self.assertEqual(dets[1].center_px, (150, 160))
        self.assertEqual(dets[1].bbox, (100, 100, 100, 120))
        self.assertEqual(dets[0].color, "pepper")

    def test_class_filter(self):
        m = FakeModel([[0, 0, 50, 50], [100, 100, 150, 150]], [0.9, 0.9], [0, 1])
        self.assertEqual([d.color for d in YoloDetector(m, classes=["pepper"]).detect(IMG)],
                         ["pepper"])

    def test_depth_from_middle_of_box(self):
        depth = np.full(IMG.shape[:2], 1.2, np.float32)   # background
        depth[100:220, 100:200] = 0.9                       # box area, corners included
        depth[140:180, 125:175] = 0.6                       # the pepper itself
        (d,) = YoloDetector(FakeModel([[100, 100, 200, 220]], [0.8], [0])).detect(IMG, depth)
        self.assertAlmostEqual(d.depth_m, 0.6, places=3)

    def test_segmentation_outline_used(self):
        poly = [np.array([[100, 100], [200, 100], [200, 200], [100, 200]], float)]
        (d,) = YoloDetector(FakeModel([[90, 90, 210, 210]], [0.7], [0], masks=poly)).detect(IMG)
        self.assertAlmostEqual(d.center_px[0], 150)
        self.assertEqual(d.area_px, 10000)

    def test_unknown_class_name_is_an_error(self):
        m = FakeModel([[0, 0, 50, 50]], [0.9], [0])
        m.names = {0: "pepper", 1: "leaf"}
        with self.assertRaises(ValueError):
            YoloDetector(m, classes=["orang"])
        YoloDetector(m, classes=["leaf"])                    # known: fine

    def test_no_detections(self):
        self.assertEqual(YoloDetector(FakeModel(np.zeros((0, 4)), [], [])).detect(IMG), [])


if __name__ == "__main__":
    unittest.main()
