// Arm geometry, joints and default limits

// Assembly coordinates are mm with z up
export const PIV = {
  base: [0, 0, 0],
  shoulder: [0, 0, 106],
  elbow: [139.45, 0, 194.2],
  wrist: [228, 0, 106],
  roll: [0, 0, 106],        
};
export const BENCH_Z = -144;         
export const TIP_X = 440;          
export const GRIP_OPEN_DEG = -25;   
export const GRIP_CLOSED_DEG = 22;  

export const MEMBERS = {
  base: ['turret_flange', 'turret_deck', 'electronics_mast', 'pi5_board', 'pca9685_board',
    'shoulder_cheek_R', 'shoulder_cheek_L', 'servo_bridge_J2R', 'servo_bridge_J2L',
    'servo_J2R', 'servo_J2L', 'bearing_shoulder_R', 'bearing_shoulder_L',
    'camera_post_lower', 'camera_post_upper', 'camera_head', 'd455_camera'],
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


// Joint zeros as in the prof's servos.yaml: base forward, upper arm level, forearm in
// line with the upper arm, hand in line with the forearm, finger C down.
// Grip stores the servo angle directly (0 = open).
// first servo of a pair is the right-hand one (shoulder R = 0, elbow R = 1)
export const JOINTS = [
  { id: 'base', name: 'Base', note: 'Turns the whole arm left and right', ch: [3], range: 270, keys: ['q', 'a'], dir: ['left', 'right'] },
  { id: 'shoulder', name: 'Shoulder', note: 'Raises and lowers the upper arm (2 servos)', ch: [0, 12], range: 180, keys: ['w', 's'], dir: ['up', 'down'] },
  { id: 'elbow', name: 'Elbow', note: 'Bends the forearm up and down (2 servos)', ch: [1, 2], range: 180, keys: ['e', 'd'], dir: ['up', 'down'] },
  { id: 'wrist', name: 'Wrist pitch', note: 'Tilts the hand up and down', ch: [14], range: 180, keys: ['r', 'f'], dir: ['up', 'down'] },
  { id: 'roll', name: 'Wrist roll', note: 'Twists the hand', ch: [15], range: 270, keys: ['t', 'g'], dir: ['↺', '↻'] },
  { id: 'grip', name: 'Grip', note: 'Opens and closes the three fingers', ch: [13], range: 270, keys: ['y', 'h'], dir: ['close', 'open'], grip: true },
];
// Home: the pose drawn in CAD (same as HOME_POSE in arm/ik.py).
const deg = r => r * 180 / Math.PI;
const A1 = deg(Math.atan2(PIV.elbow[2] - PIV.shoulder[2], PIV.elbow[0] - PIV.shoulder[0]));
const A2 = deg(Math.atan2(PIV.wrist[2] - PIV.elbow[2], PIV.wrist[0] - PIV.elbow[0]));
export const HOME = { base: 0, shoulder: A1, elbow: A2 - A1, wrist: -A2, roll: 0, grip: 0 };

// Soft limits: how far the software lets each joint go, inside the servo's travel.
// Defaults are the collision-free ranges measured around the home pose

export const LIMIT_MARGIN = 3;
export const DEFAULT_LIMITS = {
  base: [-135, 111], shoulder: [-3, 105], elbow: [-139, 13],
  wrist: [-45, 135], roll: [-135, 135], grip: [0, 270],
};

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
