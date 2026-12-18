#!/usr/bin/env python3
"""Find a fruit with the turret camera and pick it.

    python3 pick.py --webcam 0 --oranges --stand 80          # D455 as a plain webcam
    python3 pick.py --realsense --oranges                     # D455 with depth
    python3 pick.py --image photo.png --base 0 --plan-only    # test on a saved photo
    add --fake to run without hardware, --plan-only to detect and plan without moving
"""
import argparse
import sys
import time

from arm import ik, pick, wristcam
from arm.calibration import DEFAULT_PATH, Calibration, LimitError
from arm.motion import Arm
from arm.power import make_power, make_switch, power_up, shutdown, sigterm_as_interrupt
from arm.pwm import make_driver
from vision import detect as det
from vision.camera import FileCamera, PiCamera, RealSenseCamera, WebCamera
from vision.geometry import BENCH_Z_MM, CameraToArm, deproject, on_plane


class NoView:
    def show(self, *a, **k):
        pass

    def set(self, **k):
        pass

    def say(self, msg):
        print(msg)

    def close(self):
        pass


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


def wrist_centre(arm, wcam, detector, cfg, target, limits, view):
    """Aim the wrist camera at the fruit and correct its position. Returns (target, pitch)."""
    pitch = None
    for i in range(wristcam.TRIES):
        try:
            look = wristcam.look_pose(target, pitch, limits)
        except ik.Unreachable as e:
            view.say(f"  wrist camera can't look at it ({e}); keeping the turret estimate")
            return target, pitch
        pitch = round(wristcam._hand_pitch(look), 6)
        go(arm, look, limits)
        time.sleep(0.3)
        frame = wcam.read()
        dets = detector(frame.color, None, cfg)
        from vision.live import annotate
        view.show("wrist", *annotate(frame, dets, crosshair=True))
        if not dets:
            view.say("  wrist camera: no fruit in view, keeping the turret estimate")
            break
        intr = frame.intrinsics
        d = min(dets, key=lambda d: (d.center_px[0] - intr.cx) ** 2 + (d.center_px[1] - intr.cy) ** 2)
        err = ((d.center_px[0] - intr.cx) ** 2 + (d.center_px[1] - intr.cy) ** 2) ** 0.5
        target = tuple(float(v) for v in wristcam.corrected(target, look, d.center_px, intr))
        view.say(f"  wrist camera: {err:.0f} px off, now x {target[0]:.0f}, y {target[1]:.0f}, z {target[2]:.0f}")
        view.set(target=[round(v) for v in target])
        if err < wristcam.TOL_PX:
            break
    return target, pitch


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
    p.add_argument("--no-wrist", action="store_true", help="skip the wrist camera check")
    p.add_argument("--view", action="store_true", help="live view in your laptop's browser")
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
    limits = ik.default_limits(Calibration.load(args.file))

    cam = (FileCamera(args.image) if args.image else
           RealSenseCamera() if args.realsense else WebCamera(args.webcam))
    view = NoView()
    if args.view:
        from vision.live import LiveView
        view = LiveView()
    arm = power = switch = driver = None
    if not plan_only:
        sigterm_as_interrupt()
        driver = make_driver(args.fake, verbose=False)
        power = make_power(args.fake, verbose=args.fake)
        switch = make_switch(args.fake)
        arm = Arm(driver, Calibration.load(args.file))
        view.watch = lambda: {"joints": dict(arm.angles),
                              "palm switch": "pressed" if switch.is_pressed else "open"}
    failed = False
    try:
        if arm:
            power_up(driver, power)
            view.set(stage="home, then look")
            view.say("Home, then look pose...")
            for j in ("grip", "roll", "wrist", "elbow", "shoulder", "base"):
                arm.home(j)
        plan = target = None
        for b in ([args.base] if args.image else pick.LOOK_BASES):
            if arm:
                go(arm, dict(pick.LOOK_POSE, base=b), limits)
                time.sleep(0.5)                    # let the arm stop shaking
            frame = cam.read()
            dets = detector(frame.color, frame.depth_m, cfg)
            found = fruit_points(frame, dets, cam2arm, b, centre_z)
            from vision.live import annotate, depth_image
            view.show("turret", *annotate(frame, dets, cam2arm, b, centre_z))
            if frame.depth_m is not None:
                view.show("turret depth", depth_image(frame.depth_m))
            view.set(stage="looking", base=b)
            view.say(f"base {b:+.0f}: {len(found)} fruit seen")
            for score, pt, d in found:
                try:
                    plan = pick.plan_grasp(*pt, limits=limits)
                    target = pt
                    view.say(f"  {d.color} ({score:.2f}) at x {pt[0]:.0f}, y {pt[1]:.0f}, "
                             f"z {pt[2]:.0f} mm, hand {plan['pitch']} deg")
                    view.set(target=[round(v) for v in pt], hand=plan["pitch"])
                    break
                except ik.Unreachable as e:
                    view.say(f"  {d.color} at ({pt[0]:.0f}, {pt[1]:.0f}, {pt[2]:.0f}): {e}")
            if plan:
                break
        if not plan:
            view.say("Nothing reachable found.")
            view.set(stage="nothing reachable")
            failed = True
            return
        print(f"Simulator check: open hud/index.html#reach={target[0]:.0f},{target[1]:.0f},{target[2]:.0f}")
        if plan_only:
            if args.view:
                view.set(stage="planned (plan only)")
                input("Plan only: live view stays up. Press Enter to quit.")
            return
        if not (args.yes or args.fake) and input("Pick it? [y/N] ").strip().lower() != "y":
            return

        wcam = None
        if not (args.no_wrist or args.fake):
            try:
                wcam = PiCamera()
            except Exception as e:
                print(f"wrist camera not available ({e}); going on the turret estimate")
        if wcam:
            view.set(stage="wrist camera check")
            view.say("Checking with the wrist camera...")
            arm.move("grip", arm.cal["grip"].limits[0])
            try:
                target, pitch = wrist_centre(arm, wcam, detector, cfg, target, limits, view)
                plan = pick.plan_grasp(*target, limits=limits, pitch=pitch)
            finally:
                wcam.close()

        approach = plan["approach"]
        view.set(stage="approaching")
        view.say("Approaching...")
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
            view.set(stage="missed, backing out")
            view.say("Missed: nothing touched the palm. Backing out.")
            for pose in reversed(approach[:i]):
                for j in pick.ARM_JOINTS:
                    arm.move(j, pose[j])
            failed = True
            return
        view.set(stage="gripped, lifting", grip=deg)
        view.say(f"Gripped at {deg:g} deg. Lifting.")
        for j in ("shoulder", "elbow", "wrist"):
            arm.move(j, plan["lift"][j])
        view.set(stage="holding")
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
        view.close()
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
