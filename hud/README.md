# Arm simulator

Keyboard-driven mockup of the arm. The 3D view is built from the real printed
STLs in `cad/arm/`; bought parts (servos, bearings, Pi, PCA9685, cameras) come
from the meshes embedded in `cad/arm/arm_assembly_guide.html`.

## Run

From the project root:

```bash
python3 -m http.server 8765 --bind 127.0.0.1
```

Then open http://127.0.0.1:8765/hud/ . It needs internet once, to load three.js
from the jsDelivr CDN.

## Keys

| Joint | Keys |
|---|---|
| Base | Q / A |
| Shoulder | W / S |
| Elbow | E / D |
| Wrist pitch | R / F |
| Wrist roll | T / G |
| Grip | Y / H, or Space to open/close |

`1`–`6` select a joint, arrow keys move the selected one, hold Shift for fine
control, `0` sends everything home, `?` shows the key list. Drag/scroll to
orbit and zoom the 3D view. Each joint also has a slider.

## For CAD changes

- **Collisions**: every pose is checked part-against-part on the real meshes.
  Colliding parts turn red with a red dot at the contact, and the side panel
  lists which sections hit (e.g. "upper arm hits turret") and which parts.
  Contact right at a joint (journal in its bearing, horn on its shaft, finger on
  its pin) is expected and ignored.
- **Testing a modified part**: drag an STL from CAD onto the 3D view. Name it
  like the original (`palm_x1.stl`, `palm_x1 (2).stl` and `palm v2.stl` all
  match) and export it in the same position and orientation as the original.
  It replaces every copy of that part, shows the volume/weight change, and the
  collision check runs on it. Revert puts the original back. Nothing is saved;
  reload to start clean.
- **Parts panel (left)**: every part grouped by section (base stand, turret,
  upper arm, forearm, wrist, hand, fingers). Untick to hide; **Only** shows one
  section; click a part's name to see just that part, zoomed in; search by
  name; hover a name to light the part up. Alt-click in 3D also hides a part.
  Hiding is only a view setting; hidden parts still count for collisions.
- **Exploded view**: the slider spreads the visible parts away from their
  centre. Hide what you don't need first to explode one area. Collision checks
  pause while it is open. Reset view zooms to whatever is visible.
- **Hover** a part to see its name, its STL file and which section it moves with.
  Click a part to select the joint that moves it.

## Joint limits

Each joint has a lower and upper limit (the green band under its slider). Keys
and sliders stop there, so the arm can't be driven into itself.

- Defaults are the collision-free ranges measured from the home pose with the
  original CAD, 3° inside where parts first touch: base −135…+111,
  shoulder −35…+73, elbow −62…+90, wrist and roll at servo travel, grip 0…270.
- Type new limits into the boxes, or press **Measure** to sweep that joint from
  the current pose until parts collide. **Measure all limits** does every
  joint from home. Re-measure after testing a modified STL.
- The bench is not used as a limit (the hand has to reach the table); it stays
  a live warning.
- Limits are saved in this browser; **Reset limits** restores the defaults.

## How the model is placed

`tools/register_parts.py` lays each STL (print orientation) onto its position
in the assembly guide with PCA + ICP and writes `hud/model/assembly.json`. All
printed parts land within about 1 mm of the guide's placement. Re-run it if the
STLs or the guide change:

```bash
python3 tools/register_parts.py
```

## Assumptions to check against the real build

- **Home pose = every servo centred (1500 µs)**, as the assembly guide tells
  you to centre each servo before its horn goes on.
- **Channels** CH0 base, CH1+CH2 shoulder (CH2 reversed), CH3+CH4 elbow (CH4
  reversed), CH5 wrist pitch, CH6 roll, CH7 grip are a proposal.
- **Ranges**: base, roll and grip 270°; shoulder, elbow and wrist 180°.
- **Grip mapping**: servo 0° = fingers fully open (about Ø150 mm between pads),
  270° = closed (about Ø40 mm). The real tendon/spool travel needs measuring.
- **Bought parts** (servos, bearings, boards) are the assembly guide's simplified
  shapes, so collisions involving them are approximate.
- Positive angle = up / counter-clockwise in the side view; the real servo
  direction per joint needs confirming on the bench.
