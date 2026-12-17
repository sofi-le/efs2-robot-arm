#!/usr/bin/env python3
"""Find a fruit with the turret camera and pick it.

    python3 pick.py --webcam 0 --oranges --stand 80          # D455 as a plain webcam
    python3 pick.py --realsense --oranges                     # D455 with depth
    python3 pick.py --image photo.png --base 0 --plan-only    # test on a saved photo
    add --fake to run without hardware, --plan-only to detect and plan without moving

Without depth, the fruit is assumed to sit at --stand mm above the bench, its
centre --fruit/2 above that. Use a narrow stand so the fingers fit around it.
"""
import argparse
import sys
import time

from arm import ik, pick
from arm.calibration import DEFAULT_PATH, Calibration, LimitError
from arm.motion import Arm
from arm.power import make_power, make_switch, power_up, shutdown, sigterm_as_interrupt
from arm.pwm import make_driver
from vision import detect as det
from vision.camera import FileCamera, RealSenseCamera, WebCamera
from vision.geometry import BENCH_Z_MM, CameraToArm, deproject, on_plane


def fruit_points(frame, dets, cam2arm, base_deg, centre_z):
    """(score, (x, y, z), detection) for each detection, best first."""
    out = []
    for d in dets:
        if d.depth_m is not None:
            p = cam2arm.to_arm(deproject(*d.center_px, d.depth_m, frame.intrinsics), base_deg)
        else:
            p = on_plane(*d.center_px, frame.intrinsics, cam2arm, centre_z, base_deg)
        if p is not None:
            out.append((d.score, tuple(float(v) for v in p), d))
    return sorted(out, key=lambda t: -t[0])


def go(arm, goal, limits):
    """Move the arm joints to goal in an order that hits nothing."""
    cur = {j: arm.angles[j] for j in pick.ARM_JOINTS}
    for j in pick.safe_order(cur, goal, limits):
        arm.move(j, goal[j])


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--webcam", type=int, metavar="N", help="turret camera as a plain webcam")
    src.add_argument("--realsense", action="store_true", help="D455 with depth (pyrealsense2)")
    src.add_argument("--image", help="saved turret-camera photo (plan only, unless --fake)")
    p.add_argument("--base", type=float, default=0.0, help="with --image: base angle it was taken at")
    p.add_argument("--stand", type=float, default=80.0, help="stand height above the bench, mm")
    p.add_argument("--fruit", type=float, default=70.0, help="fruit height, mm")
    p.add_argument("--oranges", action="store_true", help="stock YOLO: oranges and apples")
    p.add_argument("--yolo", metavar="MODEL", help="trained YOLO model")
    p.add_argument("--colors", default="red,orange,yellow", help="colour detector colours")
    p.add_argument("--plan-only", action="store_true", help="detect and plan, don't move")
    p.add_argument("--fake", action="store_true", help="no hardware: print instead")
    p.add_argument("--yes", action="store_true", help="don't ask before picking")
    p.add_argument("--file", default=DEFAULT_PATH, help="calibration file")
    args = p.parse_args()
    plan_only = args.plan_only or (args.image and not args.fake)

    cfg = det.Config(colors=tuple(c.strip() for c in args.colors.split(",")))
    if args.oranges or args.yolo:
        from vision.yolo import YoloDetector
        detector = YoloDetector(args.yolo or "yolo11n.pt",
                                classes=["orange", "apple"] if args.oranges else None).detect
    else:
        detector = det.detect
    cam2arm = CameraToArm.load()
    if not cam2arm.measured:
        print("note: camera position is a placeholder; expect a few cm of error", file=sys.stderr)
    centre_z = BENCH_Z_MM + args.stand + args.fruit / 2
    limits = ik.default_limits()

    cam = (FileCamera(args.image) if args.image else
           RealSenseCamera() if args.realsense else WebCamera(args.webcam))
    arm = power = switch = driver = None
    if not plan_only:
        sigterm_as_interrupt()
        driver = make_driver(args.fake, verbose=False)
        power = make_power(args.fake, verbose=args.fake)
        switch = make_switch(args.fake)
        arm = Arm(driver, Calibration.load(args.file))
    failed = False
    try:
        if arm:
            power_up(driver, power)
            print("Home, then look pose...")
            for j in ("grip", "roll", "wrist", "elbow", "shoulder", "base"):
                arm.home(j)
        plan = target = None
        for b in ([args.base] if args.image else pick.LOOK_BASES):
            if arm:
                go(arm, dict(pick.LOOK_POSE, base=b), limits)
                time.sleep(0.5)                    # let the arm stop shaking
            frame = cam.read()
            found = fruit_points(frame, detector(frame.color, frame.depth_m, cfg), cam2arm, b, centre_z)
            print(f"base {b:+.0f}: {len(found)} fruit seen")
            for score, pt, d in found:
                try:
                    plan = pick.plan_grasp(*pt, limits=limits)
                    target = pt
                    print(f"  {d.color} ({score:.2f}) at x {pt[0]:.0f}, y {pt[1]:.0f}, "
                          f"z {pt[2]:.0f} mm, hand {plan['pitch']} deg")
                    break
                except ik.Unreachable as e:
                    print(f"  {d.color} at ({pt[0]:.0f}, {pt[1]:.0f}, {pt[2]:.0f}): {e}")
            if plan:
                break
        if not plan:
            print("Nothing reachable found.")
            failed = True
            return
        print(f"Simulator check: open hud/index.html#reach={target[0]:.0f},{target[1]:.0f},{target[2]:.0f}")
        if plan_only:
            return
        if not (args.yes or args.fake) and input("Pick it? [y/N] ").strip().lower() != "y":
            return

        approach = plan["approach"]
        print("Approaching...")
        go(arm, approach[0], limits)
        arm.move("grip", arm.cal["grip"].limits[0])            # open
        for i, pose in enumerate(approach[1:], 1):
            for j in pick.ARM_JOINTS:                          # small steps: joint by joint is fine
                arm.move(j, pose[j])
            if args.fake and i >= plan["i_target"]:
                switch.is_pressed = True                       # pretend the palm touched it
            if switch.is_pressed:
                break
        deg = arm.grab(switch)
        if deg is None:
            print("Missed: nothing touched the palm. Backing out.")
            for pose in reversed(approach[:i]):
                for j in pick.ARM_JOINTS:
                    arm.move(j, pose[j])
            failed = True
            return
        print(f"Gripped at {deg:g} deg. Lifting.")
        for j in ("shoulder", "elbow", "wrist"):
            arm.move(j, plan["lift"][j])
        if not args.fake:
            input("Holding. Put something under it and press Enter to let go.")
        arm.move("grip", arm.cal["grip"].limits[0])
    except (LimitError, ik.Unreachable) as e:
        print(f"error: {e}", file=sys.stderr)
        failed = True
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()
        if arm:
            shutdown(driver, power)
            power.close()
            driver.close()
            if hasattr(switch, "close"):
                switch.close()
            print("Power off, servos released.")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
