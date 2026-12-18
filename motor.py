#!/usr/bin/env python3
"""Move the arm's joints by angle, through calibration.json.

    python3 motor.py shoulder 30      # degrees from home
    python3 motor.py home | grab
    python3 motor.py --reach 300 0 50 # move the hand to a point (mm) with IK
    python3 motor.py --raw 14 1500    # one channel, uncalibrated (16+ = board B)
    python3 motor.py --switch         # watch the palm switch
    add --fake to run without hardware
"""
import argparse
import sys
import time

from arm import config, ik, pick
from arm.calibration import DEFAULT_PATH, Calibration, LimitError
from arm.motion import Arm
from arm.power import make_power, make_switch, power_up, shutdown, sigterm_as_interrupt
from arm.pwm import make_driver


def hold_forever(msg="Holding. Ctrl-C to release."):
    print(msg)
    while True:
        time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="joints: " + ", ".join(config.JOINT_IDS))
    parser.add_argument("joint", nargs="?", help="joint name, 'home' or 'grab'")
    parser.add_argument("angle", nargs="?", type=float, help="target angle in degrees")
    parser.add_argument("--raw", nargs=2, type=float, metavar=("CHANNEL", "US"),
                        help="send one pulse to one channel, bypassing calibration")
    parser.add_argument("--reach", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        help="move the grab point to (x, y, z) mm from the base, via IK")
    parser.add_argument("--pitch", type=float, help="with --reach: hand angle, - = down")
    parser.add_argument("--relay", choices=["on"], help="power on with no pulses, until Ctrl-C")
    parser.add_argument("--switch", action="store_true", help="watch the palm switch")
    parser.add_argument("--hold", action="store_true", help="hold until Ctrl-C")
    parser.add_argument("--fake", action="store_true", help="no hardware: print instead")
    parser.add_argument("--file", default=DEFAULT_PATH, help="calibration file")
    args = parser.parse_args()

    special = args.raw or args.relay or args.switch or args.reach
    if not special and (args.joint is None or
                        (args.joint not in ("home", "grab") and args.angle is None)):
        parser.error("give a joint and an angle, 'home', 'grab', --raw, --relay or --switch")

    if args.switch:                       # no servos involved
        switch = make_switch(args.fake)
        try:
            last = None
            print("Palm switch (Ctrl-C to stop):")
            while True:
                if switch.is_pressed != last:
                    last = switch.is_pressed
                    print("  PRESSED" if last else "  released")
                time.sleep(0.02)
        except KeyboardInterrupt:
            return
        finally:
            if hasattr(switch, "close"):
                switch.close()

    sigterm_as_interrupt()
    cal = Calibration.load(args.file)
    driver = make_driver(args.fake, verbose=args.fake)
    power = make_power(args.fake, verbose=args.fake)
    arm = Arm(driver, cal)
    switch = None
    failed = False
    try:
        power_up(driver, power)
        if args.relay:
            hold_forever("Servo power ON, no pulses (servos limp). Ctrl-C to switch off.")
        elif args.raw:
            ch, us = int(args.raw[0]), args.raw[1]
            last = config.CHANNELS_PER_BOARD * len(config.BOARD_ADDRESSES) - 1
            if not 0 <= ch <= last or not config.SERVO_MIN_US <= us <= config.SERVO_MAX_US:
                sys.exit(f"channel must be 0-{last} (16+ = board B) and pulse "
                         f"{config.SERVO_MIN_US}-{config.SERVO_MAX_US} us")
            print(f"ch{ch} -> {us:.0f} us (uncalibrated)")
            driver.set_us(ch, us)
        elif args.reach:
            angles, pitch = ik.solve(*args.reach, pitch=args.pitch, limits=ik.default_limits(cal))   # check before moving
            print(f"hand {pitch:g} deg: " + ", ".join(f"{j} {a:.1f}" for j, a in angles.items()))
            for jid in ("roll", "wrist", "elbow", "shoulder", "base"):
                arm.home(jid)                      # start from a known pose
            for jid in pick.safe_order({j: ik.HOME_POSE[j] for j in pick.ARM_JOINTS}, angles):
                print(f"{jid} -> {angles[jid]:.1f}")
                arm.move(jid, angles[jid])
        elif args.joint == "home":
            for jid in config.JOINT_IDS:
                print(f"{jid} -> home")
                arm.home(jid)
        elif args.joint == "grab":
            switch = make_switch(args.fake)
            print("Closing the grip until the palm switch is pressed...")
            deg = arm.grab(switch)
            print(f"Gripping at {deg:g} deg." if deg is not None
                  else "Closed fully without touching anything; opened again.")
        else:
            joint = cal[args.joint]
            if not joint.calibrated:
                print(f"warning: {args.joint} is not calibrated yet; using datasheet defaults")
            pulses = ", ".join(f"ch{ch}={us:.0f}us" for ch, us in joint.pulses_for(args.angle))
            print(f"{args.joint} -> {args.angle:g} deg ({pulses})")
            arm.move(args.joint, args.angle)
        if args.hold:
            hold_forever()
        time.sleep(1)
    except (LimitError, KeyError, ik.Unreachable) as e:
        print(f"error: {e.args[0]}", file=sys.stderr)
        failed = True
    except KeyboardInterrupt:
        pass
    finally:
        shutdown(driver, power)
        power.close()
        driver.close()
        if switch is not None and hasattr(switch, "close"):
            switch.close()
        print("Power off, servos released.")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
