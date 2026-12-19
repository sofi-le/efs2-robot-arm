"""Joints, channels, limits and Pi pins. Pairs list the right-hand servo first."""

PWM_HZ = 50
SERVO_MIN_US = 500
SERVO_MAX_US = 2500
SERVO_MID_US = 1500

# PCA9685 boards. All joints are on board A (0x40, channels 0-15). Board B
# (0x41, channels 16-31) is only opened if a joint is put on it.
BOARD_ADDRESSES = (0x40, 0x41)
CHANNELS_PER_BOARD = 16

# limits: joint degrees, zeros as in the prof's servos.yaml (grip: servo degrees, 0 = open)
JOINTS = [
    dict(id="base", name="Base", channels=[3], range=270, limits=(-135, 111)),
    dict(id="shoulder", name="Shoulder", channels=[0, 12], range=180, limits=(-3, 105)),
    dict(id="elbow", name="Elbow", channels=[1, 2], range=180, limits=(-139, 13)),
    dict(id="wrist", name="Wrist pitch", channels=[14], range=180, limits=(-45, 135)),
    dict(id="roll", name="Wrist roll", channels=[15], range=270, limits=(-135, 135)),
    dict(id="grip", name="Grip", channels=[13], range=270, limits=(0, 270), grip=True),
]

JOINT_IDS = [j["id"] for j in JOINTS]

# Both relays feed the same V+ rail, so they switch together.
RELAY_PINS = (17, 22)            # BCM GPIO numbers
RELAY_ACTIVE_HIGH = True

# Palm switch to GND, internal pull-up: pressed = low.
SWITCH_PIN = 27

# Poses that are easy to check with a phone level or a square: (deg, what it looks like)
CAL_POSES = {
    "base": [(0, "arm pointing straight ahead"), (45, "arm turned 45 deg to the left")],
    "shoulder": [(90, "upper arm straight up"), (45, "upper arm 45 deg up from level")],
    "elbow": [(-90, "forearm and upper arm make a square corner, forearm folded down"),
              (-45, "forearm bent 45 deg down from in line with the upper arm")],
    "wrist": [(0, "hand in line with the forearm"), (45, "hand bent 45 deg up from the forearm")],
    "roll": [(0, "finger C straight down"), (90, "hand rolled a quarter turn")],
}
# Where to fit the horns of a two-servo joint, with both servos centred
HORN_POSE = {"shoulder": "upper arm 45 deg up from level", "elbow": "square corner, forearm folded down"}

HOME_HINT = {
    "base": "arm pointing straight forward along the base plate's long axis",
    "shoulder": "upper arm level (shoulder bearing to elbow bearing horizontal)",
    "elbow": "forearm in line with the upper arm",
    "wrist": "hand in line with the forearm",
    "roll": "finger C straight down",
    "grip": "fingers fully open",
}
