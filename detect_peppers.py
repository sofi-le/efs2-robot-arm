#!/usr/bin/env python3
"""Find peppers and print where they are in the arm's coordinates.

Usage:
    python3 detect_peppers.py --image photo.png                  # colour only: pixels
    python3 detect_peppers.py --image c.png --depth d.npy        # + distance and 3D position
    python3 detect_peppers.py --image photo.png --show-mask      # see what each colour catches
    python3 detect_peppers.py --realsense                        # live D455, one frame
    python3 detect_peppers.py --realsense --live                 # live window, q to quit
    python3 detect_peppers.py --realsense --save frames/         # save colour+depth for testing
    python3 detect_peppers.py --demo                             # made-up test scene
    python3 detect_peppers.py --wrist --live                     # wrist Pi camera (no depth)
    python3 detect_peppers.py --webcam 0 --live                  # laptop/USB camera (no depth)
    python3 detect_peppers.py --realsense --base 30              # base turned to 30 deg
    python3 detect_peppers.py --image photo.png --yolo peppers.pt   # trained YOLO model
    python3 detect_peppers.py --realsense --oranges              # stock YOLO, oranges + apples
    python3 detect_peppers.py --image p.jpg --yolo yolo11n.pt --classes orange,banana

Without --yolo it finds peppers by colour (red/orange/yellow, no training).
With --yolo it uses a trained model (see vision/YOLO.md); green works too.
--oranges uses the standard yolo11n model, which already knows oranges and
apples (downloaded automatically the first time), to test the whole pipeline
before a pepper model is trained.

The D455 rides on the turret, so arm positions depend on the base angle:
pass it with --base (default 0 = home). Each detection also prints aim_deg,
how far left/right and up/down it is from the picture's centre; with the
wrist camera (no depth) that is what the arm steers by.

Writes an annotated copy of the image (default: detections.png).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from vision import detect as det
from vision.camera import FileCamera, Frame, Intrinsics, PiCamera, RealSenseCamera, WebCamera
from vision.geometry import CameraToArm, base_angle_to, deproject


def demo_frame() -> Frame:
    """A fake scene: dark-green leaves, a red, a yellow and a green pepper, flat depth."""
    h, w = 720, 1280
    img = np.full((h, w, 3), (40, 90, 40), np.uint8)
    rng = np.random.default_rng(0)
    for _ in range(40):          # leaves
        c = tuple(int(x) for x in rng.integers([0, 0], [w, h]))
        cv2.ellipse(img, c, (60, 25), int(rng.integers(0, 180)), 0, 360, (30, 140, 50), -1)
    cv2.ellipse(img, (400, 380), (70, 90), 10, 0, 360, (30, 30, 200), -1)       # red
    cv2.ellipse(img, (850, 300), (60, 75), -15, 0, 360, (40, 210, 230), -1)     # yellow
    cv2.ellipse(img, (1050, 520), (55, 70), 0, 0, 360, (40, 160, 60), -1)       # green
    depth = np.full((h, w), 0.80, np.float32)
    depth[300:470, 330:470] = 0.55            # red pepper is closer
    return Frame(img, depth, Intrinsics.d455_default(w, h))


def aim_deg(u: float, v: float, intr: Intrinsics) -> tuple[float, float]:
    """Degrees right and down of the picture's centre (negative = left / up)."""
    return (float(np.degrees(np.arctan2(u - intr.cx, intr.fx))),
            float(np.degrees(np.arctan2(v - intr.cy, intr.fy))))


def describe(frame: Frame, dets, cam2arm: CameraToArm, base_deg: float = 0.0):
    rows, labels = [], []
    for i, d in enumerate(dets, 1):
        right, down = aim_deg(*d.center_px, frame.intrinsics)
        row = dict(n=i, color=d.color, score=round(d.score, 2),
                   pixel=[round(d.center_px[0]), round(d.center_px[1])], area_px=d.area_px,
                   aim_deg=[round(right, 1), round(down, 1)])
        label = f"#{i} {d.color}"
        if d.depth_m is not None:
            p_cam = deproject(*d.center_px, d.depth_m, frame.intrinsics)
            p_arm = cam2arm.to_arm(p_cam, base_deg)
            row.update(depth_m=round(d.depth_m, 3), arm_mm=[round(float(v)) for v in p_arm],
                       base_to_deg=round(base_angle_to(p_arm), 1))
            label += f" {d.depth_m:.2f}m"
        rows.append(row)
        labels.append(label)
    return rows, labels


def run_once(frame: Frame, cfg, cam2arm, out_path, show_mask, detector, base_deg=0.0):
    dets = detector(frame.color, frame.depth_m, cfg)
    rows, labels = describe(frame, dets, cam2arm, base_deg)
    if not dets:
        print("No peppers found.")
    for r in rows:
        print(json.dumps(r))
    if any("arm_mm" in r for r in rows) and not cam2arm.measured:
        print("note: arm_mm uses the placeholder camera position (no camera_extrinsics.json); "
              "expect it to be a few cm off.", file=sys.stderr)
    img = det.draw(frame.color, dets, labels)
    if show_mask and detector is det.detect:
        masks = [cv2.cvtColor(det.color_mask(frame.color, c, cfg), cv2.COLOR_GRAY2BGR)
                 for c in cfg.colors]
        for m, c in zip(masks, cfg.colors):
            cv2.putText(m, c, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        img = np.vstack([img, cv2.resize(np.hstack(masks), (img.shape[1], img.shape[0] // 2))])
    cv2.imwrite(str(out_path), img)
    print(f"Annotated image: {out_path}")
    return dets


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", help="colour image file")
    src.add_argument("--realsense", action="store_true", help="use the D455")
    src.add_argument("--demo", action="store_true", help="made-up test scene")
    src.add_argument("--wrist", action="store_true", help="wrist Pi camera (colour only)")
    src.add_argument("--webcam", type=int, metavar="N", help="USB/laptop camera number (colour only)")
    p.add_argument("--base", type=float, default=0.0, help="current base angle in degrees (D455)")
    p.add_argument("--depth", help="depth .npy aligned to --image (uint16 mm or float m)")
    p.add_argument("--intrinsics", help="JSON with width, height, fx, fy, cx, cy")
    p.add_argument("--colors", default="red,orange,yellow",
                   help="pepper colours to look for (add 'green' to try it)")
    p.add_argument("--yolo", metavar="MODEL", help="trained YOLO model (.pt or exported folder)")
    p.add_argument("--classes", help="with --yolo: only these class names, comma-separated")
    p.add_argument("--oranges", action="store_true",
                   help="no training: standard yolo11n.pt, looking for oranges and apples")
    p.add_argument("--conf", type=float, default=0.4, help="YOLO minimum confidence (0-1)")
    p.add_argument("--out", default="detections.png", help="annotated output image")
    p.add_argument("--show-mask", action="store_true", help="add the colour masks below")
    p.add_argument("--live", action="store_true", help="with a camera: live window")
    p.add_argument("--save", help="with a camera: save color.png (+ depth.npy), intrinsics.json here")
    args = p.parse_args()

    cfg = det.Config(colors=tuple(c.strip() for c in args.colors.split(",")))
    cam2arm = CameraToArm.load()
    if args.oranges:
        args.yolo = args.yolo or "yolo11n.pt"
        args.classes = args.classes or "orange,apple"
    if args.classes and not args.yolo:
        p.error("--classes needs --yolo (or use --oranges)")
    if args.yolo:
        from vision.yolo import YoloDetector
        classes = [c.strip() for c in args.classes.split(",")] if args.classes else None
        detector = YoloDetector(args.yolo, conf=args.conf, classes=classes).detect
    else:
        detector = det.detect

    if args.demo:
        run_once(demo_frame(), cfg, cam2arm, args.out, args.show_mask, detector, args.base)
        return
    if args.image:
        cam = FileCamera(args.image, args.depth, args.intrinsics)
        run_once(cam.read(), cfg, cam2arm, args.out, args.show_mask, detector, args.base)
        return

    if args.wrist:
        cam = PiCamera()
    elif args.webcam is not None:
        cam = WebCamera(args.webcam)
    else:
        cam = RealSenseCamera()
    try:
        if args.save:
            d = Path(args.save)
            d.mkdir(parents=True, exist_ok=True)
            f = cam.read()
            cv2.imwrite(str(d / "color.png"), f.color)
            if f.depth_m is not None:
                np.save(d / "depth.npy", (f.depth_m * 1000).astype(np.uint16))
            (d / "intrinsics.json").write_text(json.dumps(vars(f.intrinsics)))
            print(f"Saved to {d}/")
        elif args.live:
            while True:
                f = cam.read()
                dets = detector(f.color, f.depth_m, cfg)
                _, labels = describe(f, dets, cam2arm, args.base)
                img = det.draw(f.color, dets, labels)
                h, w = img.shape[:2]       # crosshair: the arm steers to put the target here
                cv2.drawMarker(img, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 40, 2)
                cv2.imshow("peppers (q to quit)", img)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        else:
            run_once(cam.read(), cfg, cam2arm, args.out, args.show_mask, detector, args.base)
    finally:
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
