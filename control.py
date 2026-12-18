#!/usr/bin/env python3
"""Control the arm from your laptop's browser: live cameras, pick buttons, keyboard driving.

    python3 control.py --webcam 0 --wrist --oranges     # then open the printed address
    python3 control.py --realsense --wrist --oranges
    python3 control.py --demo --fake                    # no hardware at all
"""
import argparse
import math
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from arm import config, ik, pick, wristcam
from arm.calibration import DEFAULT_PATH, Calibration, LimitError
from arm.motion import Arm, Stopped
from arm.power import make_power, make_switch, power_up, shutdown, sigterm_as_interrupt
from arm.pwm import make_driver
from pick import fruit_points, wrist_centre
from vision import calib, detect as det
from vision.camera import Frame, Intrinsics, PiCamera, RealSenseCamera, WebCamera
from vision.geometry import BENCH_Z_MM, CameraToArm
from vision.live import LiveView, annotate, depth_image

KEYS = {"base": ("q", "a"), "shoulder": ("w", "s"), "elbow": ("e", "d"),
        "wrist": ("r", "f"), "roll": ("t", "g"), "grip": ("y", "h")}
HOME_ORDER = ("grip", "roll", "wrist", "elbow", "shoulder", "base")
SETUP_SPEED = 10.0      # deg/s in setup mode, where nothing stops a collision
PHOTOS = Path(__file__).resolve().parent / "photos"


class CamLoop:
    """Reads one camera nonstop, runs the detector, and shows it in the browser."""

    def __init__(self, name, cam, turret, robot):
        self.name, self.cam, self.turret, self.robot = name, cam, turret, robot
        self.latest = None
        self.cond = threading.Condition()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        r = self.robot
        while True:
            try:
                frame = self.cam.read()
                t = time.time()
                dets = r.detector(frame.color, frame.depth_m, r.cfg) if r.settings["detect"] else []
                base = r.arm.angles["base"] or 0.0
                img, rows = annotate(frame, dets, r.cam2arm if self.turret else None, base,
                                     r.centre_z() if self.turret else None, crosshair=not self.turret)
                r.view.show(self.name, img, rows)
                if frame.depth_m is not None:
                    r.view.show(self.name + " depth", depth_image(frame.depth_m))
                with self.cond:
                    self.latest = (frame, dets, t)
                    self.cond.notify_all()
            except Exception as e:
                r.view.say(f"{self.name} camera: {e}")
                time.sleep(1)

    def fresh(self, after=None, timeout=8.0):
        """First frame taken after `after` (default: now + a moment for the arm to settle)."""
        after = time.time() + 0.3 if after is None else after
        with self.cond:
            if not self.cond.wait_for(lambda: self.latest and self.latest[2] > after, timeout):
                raise RuntimeError(f"{self.name} camera sent no new picture")
            return self.latest


class FreshCam:
    def __init__(self, loop):
        self.loop = loop

    def read(self):
        return self.loop.fresh()[0]

    def close(self):
        pass


class SimWristCam:
    """Fake wrist camera: draws the fruit where the real one would appear."""

    def __init__(self, robot):
        self.robot = robot
        self.intr = Intrinsics.from_hfov(640, 360, 66.0)

    def read(self):
        time.sleep(0.15)
        img = np.full((360, 640, 3), (70, 75, 80), np.uint8)
        p = self.robot.sim_fruit
        angles = {j: (a or 0.0) for j, a in self.robot.arm.angles.items()}
        if p is not None:
            uv = wristcam.project(p, angles, self.intr)
            if uv is not None:
                o = wristcam.cam_pose(angles)[0]
                r = self.intr.fx * 35.0 / max(1.0, math.dist(o, p))
                if -r < uv[0] < 640 + r and -r < uv[1] < 360 + r:
                    cv2.circle(img, (int(uv[0]), int(uv[1])), int(r), (0, 140, 255), -1)
        return Frame(img, None, self.intr)

    def close(self):
        pass


class DemoTurret:
    def read(self):
        from detect_peppers import demo_frame
        time.sleep(0.25)
        return demo_frame()

    def close(self):
        pass


class Robot:
    def __init__(self, args, view):
        self.args, self.view = args, view
        self.fake = args.fake
        self.cal = Calibration.load(args.file)
        self.driver = make_driver(args.fake)
        self.power = make_power(args.fake)
        self.switch = make_switch(args.fake)
        self.arm = Arm(self.driver, self.cal)
        self.stop_evt = threading.Event()
        self.arm.should_stop = self.stop_evt.is_set
        self.limits = ik.default_limits(self.cal)
        self.cam2arm = CameraToArm.load()
        self.cfg = det.Config(colors=tuple(c.strip() for c in args.colors.split(",")))
        if args.oranges or args.yolo:
            from vision.yolo import YoloDetector
            self.detector = YoloDetector(args.yolo or "yolo11n.pt",
                                         classes=["orange", "apple"] if args.oranges else None).detect
        else:
            self.detector = det.detect
        self.settings = {"stand": args.stand, "fruit": args.fruit, "twist_deg": 60.0, "twist": True,
                         "wrist_check": True, "speed": 40.0, "detect": True,
                         "basket": [0.0, 300.0, 50.0]}
        self.powered = False
        self.busy = None
        self.target = self.plan = self.sim_fruit = None
        self.motion = threading.RLock()
        self.setup = None                   # setup mode: {"old": calibration, "marks": {joint: {lo, hi}}}
        self.jog_keys, self.jog_fine, self.jog_t = {}, False, 0.0
        self.turret = self.wrist = None
        self.samples = []
        self.photos = 0
        self.calib_note = "not measured: using the guess in vision/geometry.py" if not self.cam2arm.measured \
            else "loaded from camera_extrinsics.json"
        threading.Thread(target=self._jog_loop, daemon=True).start()

    def centre_z(self):
        return BENCH_Z_MM + self.settings["stand"] + self.settings["fruit"] / 2

    def swapped(self):
        """Where each two-servo joint would really be if its two plugs were swapped."""
        out = {}
        for j, deg in self.arm.angles.items():
            s = self.cal[j].servos
            if len(s) == 2:
                out[j] = s[0].angle_for(s[1].pulse_for(ik.HOME_POSE[j] if deg is None else deg))
        return out

    def status(self):
        return {"limits": {j: self.cal[j].reach() if self.setup else self.cal[j].limits
                           for j in self.arm.angles},
                "setup": self.setup["marks"] if self.setup else None, "swapped": self.swapped(),
                "joints": dict(self.arm.angles), "powered": self.powered, "busy": self.busy,
                "palm switch": "pressed" if self.switch.is_pressed else "open",
                "target": [round(v) for v in self.target] if self.target else None,
                "hand": self.plan["pitch"] if self.plan else None, "settings": self.settings,
                "cams": {"turret": self.turret is not None, "wrist": self.wrist is not None},
                "camera": self.cam_status(), "photos": self.photos,
                "fake": self.fake}

    # ---- running actions -------------------------------------------------
    def start(self, name, fn, *a):
        if self.busy:
            return {"error": f"busy: {self.busy}"}
        needs_power = name not in ("find", "power on", "power off")
        if needs_power and not self.powered:
            return {"error": "power is off"}
        if self.setup and name not in ("power on", "power off"):
            return {"error": "finish setup first: Save or Cancel"}
        self.busy = name
        self.stop_evt.clear()

        def run():
            try:
                with self.motion:
                    fn(*a)
            except Stopped:
                self.view.say(f"{name}: STOPPED")
            except (ik.Unreachable, LimitError, RuntimeError, ValueError) as e:
                self.view.say(f"{name}: {e}")
            except Exception as e:
                self.view.say(f"{name}: unexpected error: {e!r}")
            finally:
                self.busy = None
        threading.Thread(target=run, daemon=True).start()
        return {"ok": name}

    def stop(self):
        self.stop_evt.set()
        self.jog_keys = {}
        self.view.say("STOP pressed")

    def go(self, goal):
        for j in pick.ARM_JOINTS:           # setup can leave a joint past its new limits
            cur = self.arm.angles[j]
            if cur is not None and cur != self.cal[j].clamp(cur):
                self.arm.move(j, self.cal[j].clamp(cur), check_limits=False)
        pick.travel(self.arm, goal, self.limits)

    def need(self, what):
        if what == "target" and not self.target:
            raise RuntimeError("no fruit yet: press Find fruit first")
        if what == "turret" and not self.turret:
            raise RuntimeError("no turret camera (start with --webcam, --realsense or --demo)")

    # ---- actions -----------------------------------------------------------
    def a_power_on(self):
        power_up(self.driver, self.power)
        self.powered = True
        self.view.say("Power on. Going home...")
        self.a_home()

    def a_power_off(self):
        shutdown(self.driver, self.power)
        self.powered = False
        for j in self.arm.angles:
            self.arm.angles[j] = None
        self.view.say("Power off, servos limp.")

    def a_home(self):
        if all(self.arm.angles[j] is not None for j in pick.ARM_JOINTS):
            self.arm.move("roll", 0.0)
            self.go({j: self.cal[j].clamp(ik.HOME_POSE[j]) for j in pick.ARM_JOINTS})
            self.arm.home("grip")
        else:
            for j in HOME_ORDER:
                self.arm.home(j)
        self.view.say("Home.")

    def a_look(self, base):
        self.arm.move("roll", 0.0)
        self.go(pick.look_pose(float(base)))
        self.view.say(f"Look pose, base {base:+.0f}.")

    def a_find(self):
        self.need("turret")
        base = self.arm.angles["base"] or 0.0
        frame, dets, _ = self.turret.fresh()
        found = fruit_points(frame, dets, self.cam2arm, base, self.centre_z())
        self.view.say(f"Find (base {base:+.0f}): {len(found)} seen")
        for score, pt, d in found:
            try:
                plan = pick.plan_grasp(*pt, limits=self.limits)
            except ik.Unreachable as e:
                self.view.say(f"  {d.color} at ({pt[0]:.0f}, {pt[1]:.0f}, {pt[2]:.0f}): {e}")
                continue
            self.target, self.plan = pt, plan
            if self.fake:
                self.sim_fruit = (pt[0] + 12.0, pt[1] - 15.0, pt[2])
            self.view.say(f"  target {d.color} at x {pt[0]:.0f}, y {pt[1]:.0f}, z {pt[2]:.0f} mm, "
                          f"hand {plan['pitch']} deg. Simulator: hud/index.html#reach="
                          f"{pt[0]:.0f},{pt[1]:.0f},{pt[2]:.0f}")
            return True
        self.view.say("  nothing reachable")
        return False

    def a_scan(self):
        for b in pick.LOOK_BASES:
            self.a_look(b)
            if self.a_find():
                return True
        return False

    def a_wrist(self):
        self.need("target")
        if not self.wrist:
            raise RuntimeError("no wrist camera (start with --wrist)")
        self.arm.move("grip", self.cal["grip"].limits[0])
        self.arm.move("roll", 0.0)
        tgt, pitch = wrist_centre(self.arm, FreshCam(self.wrist), self.detector, self.cfg,
                                  self.target, self.limits, self.view)
        self.target, self.plan = tgt, pick.plan_grasp(*tgt, limits=self.limits, pitch=pitch)

    def a_grab(self):
        self.need("target")
        approach = self.plan["approach"]
        self.arm.move("roll", 0.0)
        self.arm.move("grip", self.cal["grip"].limits[0])
        self.go(approach[0])
        i = 0
        for i, pose in enumerate(approach[1:], 1):
            self.arm.move_together(pose)
            if self.fake and i >= self.plan["i_target"]:
                self.switch.is_pressed = True
            if self.switch.is_pressed:
                break
        deg = self.arm.grab(self.switch)
        if self.fake:
            self.switch.is_pressed = False
        if deg is None:
            self.view.say("Missed: the palm touched nothing. Backing out.")
            for pose in reversed(approach[:i]):
                self.arm.move_together(pose)
            raise RuntimeError("missed")
        self.view.say(f"Gripped at {deg:g} deg.")

    def a_twist(self):
        tw = float(self.settings["twist_deg"])
        lo, hi = self.cal["roll"].limits
        start = self.arm.angles["roll"] or 0.0
        for k in range(2):
            for a in (start + tw, start - tw):
                self.arm.move("roll", min(hi, max(lo, a)))
        self.arm.move("roll", start)
        self.view.say(f"Twisted ±{tw:g} deg twice.")

    def a_lift(self):
        self.need("target")
        self.arm.move_together(self.plan["lift"])
        self.view.say("Lifted.")

    def a_basket(self):
        x, y, z = self.settings["basket"]
        angles, p = ik.solve(x, y, z, limits=self.limits)
        self.go(angles)
        self.arm.move("grip", self.cal["grip"].limits[0])
        self.view.say(f"Dropped at the basket ({x:.0f}, {y:.0f}, {z:.0f}).")

    def a_pick(self):
        if not self.target:
            if not self.a_scan():
                raise RuntimeError("no fruit found")
        if self.settings["wrist_check"] and self.wrist:
            self.a_wrist()
        self.a_grab()
        if self.settings["twist"]:
            self.a_twist()
        self.a_lift()
        self.target = self.plan = None

    def a_reach(self, x, y, z):
        angles, p = ik.solve(float(x), float(y), float(z), limits=self.limits)
        self.go(angles)
        self.view.say(f"Reached ({x}, {y}, {z}) with the hand at {p} deg.")

    def a_grip(self, how):
        lo, hi = self.cal["grip"].limits
        if how == "grab":
            deg = self.arm.grab(self.switch)
            self.view.say(f"Gripping at {deg:g} deg." if deg is not None else "Closed on nothing.")
        else:
            self.arm.move("grip", lo if how == "open" else hi)

    def save_photo(self):
        """Save the plain picture (no boxes) from every camera, for training the detector."""
        stamp = time.strftime("%Y%m%d-%H%M%S-") + f"{int(time.time() * 1000) % 1000:03d}"
        saved = []
        for loop in (self.turret, self.wrist):
            if loop and loop.latest:
                d = PHOTOS / loop.name.split(" ")[0]
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f"{stamp}.jpg"), loop.latest[0].color)
                saved.append(loop.name)
        if not saved:
            return {"error": "no camera pictures yet"}
        self.photos += 1
        self.view.say(f"Photo {self.photos} saved ({', '.join(saved)}) in photos/")
        return {"ok": True}

    # ---- turret camera position -------------------------------------------
    def cam_status(self):
        p = calib.params_from(self.cam2arm)
        px, mm = calib.errors(p, self.samples)
        return {"params": calib.describe(p), "samples": len(self.samples), "note": self.calib_note,
                "error": [round(px, 1), round(mm, 1)] if self.samples else None,
                "list": [{"#": i + 1, "arm": [round(v) for v in s["arm"]], "base": round(s["base"], 1),
                          "pixel": [round(v) for v in s["pixel"]]} for i, s in enumerate(self.samples)]}

    def add_sample(self, where):
        self.need("turret")
        if where == "hand":
            angles = {j: self.arm.angles[j] for j in pick.ARM_JOINTS}
            if any(v is None for v in angles.values()):
                raise RuntimeError("arm position unknown: power on first")
            arm_pt = ik.forward(angles)
        else:
            arm_pt = tuple(float(v) for v in where)
        frame, dets, _ = self.turret.fresh(after=time.time())
        if not dets:
            raise RuntimeError("the turret camera sees no fruit")
        if len(dets) > 1:
            raise RuntimeError(f"the turret camera sees {len(dets)} fruit: leave just one in view")
        self.samples.append({"pixel": np.array(dets[0].center_px, float), "arm": arm_pt,
                             "base": self.arm.angles["base"] or 0.0, "intr": frame.intrinsics})
        px, mm = calib.errors(calib.params_from(self.cam2arm), self.samples[-1:])
        self.view.say(f"Camera sample {len(self.samples)}: fruit at ({arm_pt[0]:.0f}, {arm_pt[1]:.0f}, "
                      f"{arm_pt[2]:.0f}); the current camera position puts it {mm:.0f} mm off")
        return {"ok": True}

    def cam_post(self, path, data):
        if path == "/api/cam/set":
            p = [float(data[n]) for n in calib.NAMES]
            self.cam2arm = calib.mount(p)
            self.calib_note = "typed in (not saved yet)"
        elif path == "/api/cam/sample":
            return self.add_sample(data.get("where"))
        elif path == "/api/cam/undo":
            self.samples = self.samples[:-1]
        elif path == "/api/cam/clear":
            self.samples = []
        elif path == "/api/cam/fit":
            if not self.samples:
                return {"error": "add at least one fruit first"}
            before = calib.errors(calib.params_from(self.cam2arm), self.samples)
            p, px, mm = calib.fit(self.samples, calib.params_from(self.cam2arm))
            self.cam2arm = calib.mount(p)
            self.calib_note = f"fitted to {len(self.samples)} fruit (not saved yet)"
            self.view.say(f"Camera fit: {before[1]:.0f} mm off before, {mm:.0f} mm after. "
                          + ", ".join(f"{k} {v}" for k, v in calib.describe(p).items()))
        elif path == "/api/cam/save":
            self.cam2arm.save()
            self.calib_note = "saved to camera_extrinsics.json"
            self.view.say("Camera position saved. pick.py and live.py use it too.")
        else:
            return {"error": "unknown"}
        return {"ok": True}

    # ---- keyboard driving --------------------------------------------------
    def _jog_loop(self):
        dt = 0.04
        told = None
        while True:
            time.sleep(dt)
            keys = self.jog_keys
            if not keys or not self.powered or self.busy or time.time() - self.jog_t > 0.35:
                told = None
                continue
            speed = (SETUP_SPEED if self.setup else self.settings["speed"]) * (0.25 if self.jog_fine else 1.0)
            with self.motion:
                for jid, d in keys.items():
                    cur = self.arm.angles.get(jid)
                    if cur is None or d == 0:
                        continue
                    step = d * speed * dt * (3 if jid == "grip" else 1)
                    lo, hi = self.cal[jid].reach() if self.setup else self.cal[jid].limits
                    want = min(cur + step, max(hi, cur)) if d > 0 else max(cur + step, min(lo, cur))
                    if want == cur:
                        if told != jid:
                            self.view.say(f"{jid} is at its limit ({cur:.0f} deg)")
                            told = jid
                        continue
                    pose = {j: self.arm.angles[j] or 0.0 for j in pick.ARM_JOINTS}
                    if jid in pose and not self.setup:
                        pose[jid] = want
                        if ik.hits_something(pose):
                            if told != jid:
                                self.view.say(f"{jid} blocked: the arm would hit the base, bench or "
                                              "camera post. Raise the shoulder or press Home.")
                                told = jid
                            continue
                    self.arm._send(jid, want, check_limits=False)

    def jog(self, keys, fine):
        self.jog_keys = {j: int(np.sign(d)) for j, d in keys.items() if j in KEYS}
        self.jog_fine, self.jog_t = bool(fine), time.time()
        return {"ok": True}

    # ---- setup mode: no limits, mark them by hand ----------------------------
    def setup_post(self, what, jid):
        if self.busy:
            return {"error": f"busy: {self.busy}"}
        with self.motion:
            if what == "start":
                if not self.setup:
                    self.setup = {"old": self.cal.to_json(), "marks": {}}
                    self.view.say("SETUP: limits and collision checks are OFF. Moves are slow.")
                return {"ok": True}
            if not self.setup:
                return {"error": "not in setup mode"}
            if what == "cancel":
                self._use(Calibration.from_json(self.setup["old"]))
                self.setup = None
                self.view.say("Setup cancelled: old limits are back.")
                return {"ok": True}
            if what == "save":
                return self._setup_save()
            if jid not in self.cal.joints:
                return {"error": f"unknown joint {jid}"}
            now, marks = self.arm.angles[jid], self.setup["marks"]
            if now is None:
                return {"error": "power is off"}
            if what in ("lo", "hi"):
                marks.setdefault(jid, {})[what] = round(now, 1)
                self.view.say(f"{jid} {'min' if what == 'lo' else 'max'} marked at {now:.1f} deg")
            elif what in ("home", "flip"):
                new = ik.HOME_POSE[jid] if what == "home" else now
                self.cal[jid].rezero(now, new, flip=what == "flip")
                self.arm.angles[jid] = new
                again = " Mark its min and max again." if marks.pop(jid, None) else ""
                self.view.say((f"{jid}: this spot is now home ({new:.1f} deg)." if what == "home"
                               else f"{jid}: direction flipped.") + again)
            else:
                return {"error": "unknown"}
            return {"ok": True}

    def _use(self, cal):
        """Switch calibration without moving: work the angles out again from the pulses."""
        for j, deg in self.arm.angles.items():
            if deg is not None:
                us = self.cal[j].leader.pulse_for(deg)
                self.arm.angles[j] = cal[j].leader.angle_for(us)
        self.cal = self.arm.cal = cal
        self.limits = ik.default_limits(cal)
        self.target = self.plan = None

    def _setup_save(self):
        new = Calibration.from_json(self.setup["old"])
        for j, jc in self.cal.joints.items():
            new[j].servos = jc.servos
            m, (lo, hi), (rlo, rhi) = self.setup["marks"].get(j, {}), jc.limits, jc.reach()
            lo, hi = max(m.get("lo", lo), rlo), min(m.get("hi", hi), rhi)
            if hi - lo < 5:
                return {"error": f"{j}: min {lo:.0f} and max {hi:.0f} don't make a range. Mark both again."}
            new[j].limits = (lo, hi)
            if m:
                new.mark_calibrated(j)
        path = Path(self.args.file)
        try:
            new.validate()
            if path.exists():
                shutil.copy(path, path.with_suffix(".backup.json"))
            new.save(path)
        except (ValueError, OSError) as e:
            return {"error": f"not saved: {e}"}
        self._use(new)
        self.setup = None
        self.view.say("Setup saved. Limits and collision checks are back on.")
        return {"ok": True}

    # ---- API ---------------------------------------------------------------
    def post(self, path, data):
        if path == "/api/stop":
            self.stop()
            return {"ok": True}
        if path == "/api/jog":
            return self.jog(data.get("keys", {}), data.get("fine", False))
        if path.startswith("/api/setup/"):
            return self.setup_post(path.rsplit("/", 1)[1], data.get("joint"))
        if path == "/api/settings":
            for k, v in data.items():
                if k in self.settings:
                    self.settings[k] = type(self.settings[k])(v) if not isinstance(v, list) else v
            return {"ok": True}
        if path == "/api/photo":
            return self.save_photo()
        if path.startswith("/api/cam/"):
            return self.cam_post(path, data)
        if path == "/api/clear":
            self.target = self.plan = None
            return {"ok": True}
        if path != "/api/action":
            return {"error": "unknown"}
        name, a = data.get("name"), data.get("args", [])
        table = {"power on": self.a_power_on, "power off": self.a_power_off, "home": self.a_home,
                 "look": self.a_look, "find": self.a_find, "scan": self.a_scan, "wrist": self.a_wrist,
                 "grab": self.a_grab, "twist": self.a_twist, "lift": self.a_lift,
                 "basket": self.a_basket, "pick": self.a_pick, "reach": self.a_reach,
                 "grip": self.a_grip}
        if name == "power off":
            self.stop_evt.set()
            time.sleep(0.1)
            self.busy = None
        if name not in table:
            return {"error": f"unknown action {name}"}
        return self.start(name, table[name], *a)

    def close(self):
        self.stop_evt.set()
        shutdown(self.driver, self.power)
        self.power.close()
        self.driver.close()
        if hasattr(self.switch, "close"):
            self.switch.close()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--webcam", type=int, metavar="N", help="turret camera as a plain webcam")
    p.add_argument("--realsense", action="store_true", help="D455 with depth")
    p.add_argument("--wrist", action="store_true", help="wrist Pi camera")
    p.add_argument("--demo", action="store_true", help="made-up turret picture, no camera")
    p.add_argument("--oranges", action="store_true", help="stock YOLO: oranges and apples")
    p.add_argument("--yolo", metavar="MODEL", help="trained YOLO model")
    p.add_argument("--colors", default="red,orange,yellow", help="colour detector colours")
    p.add_argument("--stand", type=float, default=80.0, help="stand height above the bench, mm")
    p.add_argument("--fruit", type=float, default=70.0, help="fruit height, mm")
    p.add_argument("--fake", action="store_true", help="no servos or relays: pretend")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--file", default=DEFAULT_PATH, help="calibration file")
    args = p.parse_args()

    sigterm_as_interrupt()
    page = (Path(__file__).resolve().parent / "vision" / "control.html").read_text()
    view = LiveView(args.port, page=page)
    robot = Robot(args, view)
    view.watch = robot.status
    view.on_post = robot.post
    if args.realsense:
        robot.turret = CamLoop("turret (D455)", RealSenseCamera(), True, robot)
    elif args.webcam is not None:
        robot.turret = CamLoop("turret (webcam)", WebCamera(args.webcam), True, robot)
    elif args.demo:
        robot.turret = CamLoop("turret (demo)", DemoTurret(), True, robot)
    if args.wrist:
        robot.wrist = CamLoop("wrist", PiCamera(), False, robot)
    elif args.fake and args.demo:
        robot.wrist = CamLoop("wrist (simulated)", SimWristCam(robot), False, robot)
    view.say("Ready." + (" FAKE mode: nothing real moves." if args.fake else " Servo power is OFF."))
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        robot.close()
        view.close()
        print("Power off, servos released.")


if __name__ == "__main__":
    main()
