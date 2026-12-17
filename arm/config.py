"""Joints, channels, limits and Pi pins. Pairs list the right-hand servo first."""

PWM_HZ = 50
SERVO_MIN_US = 500
SERVO_MAX_US = 2500
SERVO_MID_US = 1500

# PCA9685 boards. Channels 0-15 are board A, 16-31 are board B (B's A0 jumper
# soldered, so it answers at 0x41). Keep both servos of a pair on one board.
BOARD_ADDRESSES = (0x40, 0x41)
CHANNELS_PER_BOARD = 16

# limits: degrees from home (grip: servo degrees, 0 = open)
JOINTS = [
    dict(id="base", name="Base", channels=[3], range=270, limits=(-135, 111)),
    dict(id="shoulder", name="Shoulder", channels=[0, 12], range=180, limits=(-35, 73)),
    dict(id="elbow", name="Elbow", channels=[1, 2], range=180, limits=(-62, 90)),
    dict(id="wrist", name="Wrist pitch", channels=[14], range=180, limits=(-90, 90)),
    dict(id="roll", name="Wrist roll", channels=[15], range=270, limits=(-135, 135)),
    dict(id="grip", name="Grip", channels=[13], range=270, limits=(0, 270), grip=True),
]

JOINT_IDS = [j["id"] for j in JOINTS]

# Both relays feed the same V+ rail, so they switch together.
RELAY_PINS = (17, 22)            # BCM GPIO numbers
RELAY_ACTIVE_HIGH = True

# Palm switch to GND, internal pull-up: pressed = low.
SWITCH_PIN = 27

HOME_HINT = {
    "base": "arm pointing straight forward along the base plate's long axis",
    "shoulder": "upper arm 32 deg UP from horizontal (shoulder bearing to elbow bearing)",
    "elbow": "forearm 45 deg DOWN from horizontal (elbow bearing to wrist bearing)",
    "wrist": "hand level: horizontal, pointing straight out",
    "roll": "palm facing the same way as in the assembly guide / HUD home",
    "grip": "fingers fully open",
}
