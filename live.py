#!/usr/bin/env python3
"""Watch the cameras live from your laptop: detections, depth and positions.

    python3 live.py --webcam 0 --wrist --oranges     # then open the printed address
    python3 live.py --realsense --wrist --oranges
    python3 live.py --demo                           # no cameras
"""
import argparse
import time

from vision import detect as det
from vision.camera import PiCamera, RealSenseCamera, WebCamera
from vision.geometry import BENCH_Z_MM, CameraToArm
from vision.live import LiveView, annotate, depth_image


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--webcam", type=int, metavar="N", help="turret camera as a plain webcam")
    p.add_argument("--realsense", action="store_true", help="D455 with depth")
    p.add_argument("--wrist", action="store_true", help="wrist Pi camera")
    p.add_argument("--demo", action="store_true", help="made-up scene, no cameras")
    p.add_argument("--oranges", action="store_true", help="stock YOLO: oranges and apples")
    p.add_argument("--yolo", metavar="MODEL", help="trained YOLO model")
    p.add_argument("--colors", default="red,orange,yellow", help="colour detector colours")
    p.add_argument("--base", type=float, default=0.0, help="base angle the turret camera is at")
    p.add_argument("--stand", type=float, default=80.0, help="stand height above the bench, mm")
    p.add_argument("--fruit", type=float, default=70.0, help="fruit height, mm")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    if not (args.webcam is not None or args.realsense or args.wrist or args.demo):
        p.error("pick at least one camera: --webcam N, --realsense, --wrist or --demo")

    cfg = det.Config(colors=tuple(c.strip() for c in args.colors.split(",")))
    if args.oranges or args.yolo:
        from vision.yolo import YoloDetector
        detector = YoloDetector(args.yolo or "yolo11n.pt",
                                classes=["orange", "apple"] if args.oranges else None).detect
    else:
        detector = det.detect
    cam2arm = CameraToArm.load()
    centre_z = BENCH_Z_MM + args.stand + args.fruit / 2

    cams = []
    if args.realsense:
        cams.append(("turret (D455)", RealSenseCamera(), True))
    elif args.webcam is not None:
        cams.append(("turret (webcam)", WebCamera(args.webcam), True))
    if args.wrist:
        cams.append(("wrist", PiCamera(), False))
    if args.demo:
        from detect_peppers import demo_frame

        class Demo:
            def read(self):
                time.sleep(0.2)
                return demo_frame()

            def close(self):
                pass
        cams.append(("demo", Demo(), True))

    view = LiveView(args.port)
    view.set(mode="watching cameras", base=args.base, **({"stand mm": args.stand} if not args.realsense else {}))
    view.say("started: " + ", ".join(n for n, _, _ in cams))
    try:
        while True:
            for name, cam, turret in cams:
                frame = cam.read()
                dets = detector(frame.color, frame.depth_m, cfg)
                img, rows = annotate(frame, dets, cam2arm if turret else None, args.base,
                                     centre_z if turret else None, crosshair=not turret)
                view.show(name, img, rows)
                if frame.depth_m is not None:
                    view.show(name + " depth", depth_image(frame.depth_m))
    except KeyboardInterrupt:
        pass
    finally:
        for _, cam, _ in cams:
            cam.close()
        view.close()


if __name__ == "__main__":
    main()
