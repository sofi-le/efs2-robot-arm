// Arm geometry, joints and default limits, shared by every page.

// Assembly coordinates are mm with z up, as in the assembly guide.
// Pivots are the bearing centres from the guide.
export const PIV = {
  base: [0, 0, 0],
  shoulder: [0, 0, 106],
  elbow: [139.45, 0, 194.2],
  wrist: [228, 0, 106],
  roll: [0, 0, 106],          // roll axis runs along x through y=0, z=106
};
export const BENCH_Z = -144;          // underside of the riser
export const TIP_X = 440;             // fingertips, assembled pose
export const GRIP_OPEN_DEG = -25;     // finger angle at grip servo 0 (relative to assembled pose)
export const GRIP_CLOSED_DEG = 22;    // finger angle at grip servo 270

// Which parts ride on which joint. Everything not listed is fixed to the bench.
export const MEMBERS = {
  base: ['turret_flange', 'turret_deck', 'electronics_mast', 'pi5_board', 'pca9685_board',
    'shoulder_cheek_R', 'shoulder_cheek_L', 'servo_bridge_J2R', 'servo_bridge_J2L',
    'servo_J2R', 'servo_J2L', 'bearing_shoulder_R', 'bearing_shoulder_L'],
  shoulder: ['upper_arm_plate_R', 'upper_arm_plate_L', 'standoff_upper_1', 'standoff_upper_2',
    'standoff_upper_3', 'standoff_upper_4'],
  elbow: ['forearm_plate_R', 'forearm_plate_L', 'standoff_forearm_1', 'standoff_forearm_2',
    'standoff_forearm_3', 'servo_bridge_J3R', 'servo_bridge_J3L', 'servo_J3R', 'servo_J3L',
    'bearing_elbow_R', 'bearing_elbow_L', 'servo_bridge_J4', 'servo_J4',
    'bearing_wrist_R', 'bearing_wrist_L'],
  wrist: ['wrist_carrier_R', 'wrist_carrier_L', 'camera_mount', 'camera_module', 'servo_J5',
    'hand_yoke', 'bearing_retainer', 'bearing_hand'],
  roll: ['keeper', 'hand_hub', 'hand_frame', 'palm', 'servo_hand', 'distance_sensor', 'micro_switch'],
  grip: ['spool', 'finger_1', 'finger_2', 'finger_3', 'pad_plate_1', 'pad_plate_2', 'pad_plate_3',
    'rocker_1', 'rocker_2', 'rocker_3'],
};


// Arm joints store the angle from the assembled pose (servo centred, 1500 us).
// Grip stores the servo angle directly (0 = open).
// Ranges follow the motor notes; channels are a proposed wiring, not measured.
export const JOINTS = [
  { id: 'base', name: 'Base', note: 'Turns the whole arm left and right', ch: [0], range: 270, keys: ['q', 'a'], dir: ['left', 'right'] },
  { id: 'shoulder', name: 'Shoulder', note: 'Raises and lowers the upper arm (2 servos)', ch: [1, 2], range: 180, keys: ['w', 's'], dir: ['up', 'down'] },
  { id: 'elbow', name: 'Elbow', note: 'Bends the forearm up and down (2 servos)', ch: [3, 4], range: 180, keys: ['e', 'd'], dir: ['up', 'down'] },
  { id: 'wrist', name: 'Wrist pitch', note: 'Tilts the hand up and down', ch: [5], range: 180, keys: ['r', 'f'], dir: ['up', 'down'] },
  { id: 'roll', name: 'Wrist roll', note: 'Twists the hand', ch: [6], range: 270, keys: ['t', 'g'], dir: ['↺', '↻'] },
  { id: 'grip', name: 'Grip', note: 'Opens and closes the three fingers', ch: [7], range: 270, keys: ['y', 'h'], dir: ['close', 'open'], grip: true },
];
// Soft limits: how far the software lets each joint go, inside the servo's
// travel. Defaults are the collision-free ranges measured from the home pose
// with the original CAD (2026-12-02), minus a 3° margin. Arm joints are in
// degrees from home; grip is servo degrees.
export const LIMIT_MARGIN = 3;
export const DEFAULT_LIMITS = {
  base: [-135, 111], shoulder: [-35, 73], elbow: [-62, 90],
  wrist: [-90, 90], roll: [-135, 135], grip: [0, 270],
};

// Sections used in the parts lists, in arm order.
export const SECTIONS = [
  ['fixed', 'Base stand'], ['base', 'Turret'], ['shoulder', 'Upper arm'], ['elbow', 'Forearm'],
  ['wrist', 'Wrist'], ['roll', 'Hand'], ['fingers', 'Fingers'],
];
const groupOf = {};
for (const [jid, names] of Object.entries(MEMBERS)) for (const n of names) groupOf[n] = jid;
export function sectionOf(name) {
  if (/^(finger|pad_plate|rocker)_\d$/.test(name)) return 'fingers';
  const g = groupOf[name] || 'fixed';
  return g === 'grip' ? 'roll' : g;
}
export const pretty = n => n.replace(/_/g, ' ');
