# Coffee-service lab (simulation environment)

A 22 x 42 ft (6.71 x 12.80 m) lab for the Cross-Bot coffee demo. Go2 explores and maps the room, its doors and where
people sit; the bimanual xArm-7 station makes coffee and puts the cup on a tray; G1 (Revo2 hands) gets "coffee ready"
and carries the tray to the guests. Built from NVIDIA SimReady assets, Isaac Sim characters, the repo's xArm-7 work cell,
the Isaac Lab Go2 and the user's G1 + Revo2 USD, in Isaac Sim 6.0.1.

**Layout status: placeholder.** Only the footprint and the scenario come from the user. The real floor plan has not
been supplied; every position lives in one file, `envs/coffee_lab/layout.yaml`, so the plan can be swapped by editing
it and regenerating (below). Nothing else hard-codes coordinates.

![layout](../envs/coffee_lab/maps/coffee_lab_layout.png)

Frame: origin at the south-west interior corner on the floor, +x east along the 22 ft wall, +y north along the 42 ft
wall, z up; metres, yaw in degrees counter-clockwise from +x. The Nav2 `map` frame is this frame.

## Coffee station v2 (2026-11-12, PR `coffee/station-option-a`)

The xArm station in the north-east corner of the lab, as the user specified on 2026-11-11/12. Every number below comes
from the visible Isaac Sim 6.0.1 run `runs/reach_station/layout` on commit `b783cc8` (pre-rebase; identical code as `7d27de5` on this branch) (laptop RTX 5080,
`tools/envs/check_station_reach.py --bird-eye --updates 300`, 699 s wall), raw report:
[docs/assets/coffee_station/b783cc8/report.json](assets/coffee_station/b783cc8/report.json).
That run uses the scene.py work cell with **proxy** tray and mugs (exact footprint boxes and cylinders, static
colliders) and the real D00154 machine mesh; the full lab uses the SimReady tray and mugs. Control is the repo's
damped-least-squares IK on the simulated arms, not cuRobo and not a learned policy; no real robot moved.

| Item | Current value | Source / status |
|---|---|---|
| Arm bases | x = ±0.45 m (0.90 m apart; composed-USD separation measured 0.900 m), y = 0.387, on the table top | user 01:10 (≤ 1.0 m, start 0.9); y puts the 185 x 136 mm UFactory mounting plate flush with the back edge. PROVISIONAL, not measured on the bench |
| Base footprint | the xArm `link_base` geometry reaches 18 mm past the back edge (both arms) | measured in USD; the plate is flush, the base casting overhangs. Open question for the user |
| Coffee machine | (-0.72, -0.036) station frame, front facing +x (option A orientation, 90° anticlockwise from 23:40) | user 23:55 + 00:50 (move allowed for reach); pose from the datagen cuRobo feasibility grid |
| Machine model | PalatialSim D00154 (CC-BY-4.0), scaled to the De'Longhi ESAM3300 envelope 279 x 389 x 367 mm | **stand-in, not a Magnifica**; no exact Magnifica in SimReady |
| Buttons | 6 caps on the vertical front control strip: power, one_cup, two_cups, hot_water_steam, rinse, ground_coffee; radius 7 mm, 6 mm proud, 25.6 mm pitch, centre 0.324 m above the machine base | strip face measured on the mesh (pxr); order/spacing along the strip is an estimate, not the printed icons |
| Button joints | `<machine>/btn_<label>_joint`, prismatic, joint +Z = outward face normal; 0 = rest, −4 mm = fully in, pressed below −3 mm; 800 N/m spring, 1.5 mm preload | `magnifica_features()` gives `buttons[label]` (cap outer surface), `button_normal`, `button_face_point` |
| Spout / cup place | spout 107.9 mm behind the envelope front, 21.4 mm lateral, outlet 0.177 m; cup place on the drip grid at 0.043 m | measured on the mesh (`mesh_geometry()`, pinned by a test) |
| Cups, tray, handover | mug_1 (-0.30, 0.05), mug_2 (-0.32, -0.24), mug_3 (-0.16, -0.30); tray (0.35, -0.15); handover spot (0.0, 0.10) r 0.06 | layout.yaml |
| Bird-eye | TARION TKA01-L on the back edge 0.20 m left of centre, pole and middle joint straight, top segment 50°, camera 0.98 m above the table (product max 1.00 m); D435i intrinsics unchanged | segment lengths and angles are estimates |

### Arm A (left) at the machine, arm B (right) at the tray

| Target | Arm | Reached (pos / rot error) | Base distance | Joint-limit margin | Physical result |
|---|---|---|---|---|---|
| button_power | A | yes, 3.2 mm / 0.5° | 0.52 m | 83° | pressed −4.05 mm, neighbours 0.0 mm, released to 0.0 |
| button_one_cup | A | yes, 2.9 mm / 0.5° | 0.50 m | 79° | pressed −4.01 mm, neighbours 0.0, released 0.0 |
| button_two_cups | A | yes, 2.6 mm / 0.4° | 0.47 m | 73° | pressed −4.03 mm, neighbours 0.0, released 0.0 |
| button_hot_water_steam | A | yes, 2.5 mm / 0.4° | 0.45 m | 68° | pressed −4.03 mm, neighbours 0.0, released 0.0 |
| button_rinse | A | yes, 2.5 mm / 0.4° | 0.42 m | 63° | pressed −4.01 mm, neighbours 0.0, released 0.0 |
| button_ground_coffee | A | yes, 3.1 mm / 0.4° | 0.40 m | 59° | pressed −4.01 mm, neighbours 0.0, released 0.0 |
| cup under spout, straight in along −x | A | **no**, 18.8 mm | 0.48 m | 64° | blocked (the gripper meets the portafilter handle) |
| cup under spout, diagonal approach | A | yes, 6.0 mm / 0.8° | 0.48 m | 42° | pose only, no cup in the gripper |
| handover spot | A / B | yes, 8.9 / 4.7 mm | 0.53 / 0.53 m | 78° / 78° | pose only |
| tray cup slot | B | yes, 8.8 mm / 0.9° | 0.55 m | 82° | pose only |
| mug_1 / mug_2 pick | A | yes, 3.5 / 8.1 mm | 0.37 / 0.64 m | 42° / 67° | pose only |

Presses push horizontally along −`button_normal` with the closed gripper. Before `d7bac6d` (`dfebd53` after rebase) they failed (0.1-1.4 mm):
the D00154 parts kept their own disabled rigid bodies, so their convex hulls were separate static actors and the
control-housing hull, 1.8 mm proud of the visual strip, jammed the caps. The hulls are now colliders of the machine's
Body link; the articulation's disabled self-collision frees the caps while the fingers still collide with the housing.
Datagen's recorded press pilot v3 on `d7bac6d` (= `dfebd53`) independently reports 5/5 presses at 4.01 mm with no neighbour motion
(docs/datagen/EVIDENCE.md on `datagen/pipeline`).

| | |
|---|---|
| ![press](assets/coffee_station/b783cc8/press_one_cup.jpg) | ![face](assets/coffee_station/b783cc8/machine_face.jpg) |
| Arm A pushing one_cup on the vertical control strip (cap hidden by the fingers; measured −4.01 mm). | Front face: the six caps on the black strip, portafilter and steam wand below. |
| ![side](assets/coffee_station/b783cc8/machine_side.jpg) | ![spout](assets/coffee_station/b783cc8/cup_under_spout_diag.jpg) |
| Side view: caps protrude from the vertical face (not lying on top). | Arm A's gripper at the cup pose under the portafilter (diagonal approach; empty gripper, proxy red mug in front). |
| ![top](assets/coffee_station/b783cc8/top.jpg) | ![back edge](assets/coffee_station/b783cc8/side_back_edge.jpg) |
| Top view: machine on the west edge facing the arms, bases on the back edge 0.90 m apart, handover disc (yellow), tray. | Along the back edge from the west: bases on the table top at the edge. |
| ![handover](assets/coffee_station/b783cc8/handover_right.jpg) | ![tray](assets/coffee_station/b783cc8/tray_right.jpg) |
| Arm B at the handover spot. | Arm B at the tray cup slot. |

### Bird-eye D435i

Actual rendered colour and aligned depth from the rig at its render-time pose (camera prim
`/World/d435i_bird_eye/color`, position (-0.109, 0.180, 1.880)): the whole tray is inside the image with a 48.8 px margin,
the handover spot with 77.7 px; depth at the four tray-floor sample points is valid and within 7 mm of the geometric
expectation (1.072/1.000/1.103/1.026 m measured vs 1.077/0.999/1.110/1.033 m); 95.8% of depth pixels valid.

| | |
|---|---|
| ![rgb](assets/coffee_station/b783cc8/bird_eye_rgb.jpg) | ![depth](assets/coffee_station/b783cc8/bird_eye_depth.jpg) |

**Not covered:** the machine's interaction area. The cup under the portafilter is hidden by the group head from above
and the buttons are on a vertical face that faces +x; at ≤ 1.0 m stand height with the unchanged 69° colour FOV the
machine front sits 42-89 px outside the frame (the drip tray corner shows at the left edge). Arm A's wrist D435i covers
those interactions. Including them would need a different stand position (e.g. clamped on the east edge looking back at
the machine face), which differs from the real bench photos, so it is left for the user to decide.

### Doors (v2)

Main entrance: badge-controlled double door (south wall, maple leaves with vision panels, kick plates, closers), active
west leaf with lever trim on both faces, a prismatic latch bolt, card reader at 1.18 m and a key cylinder; inactive
leaf bolted. Physics test `door_20261111_225833` (all 7 checks pass): no badge + 25 N lever + 40 N push → 0.4° (free
play); badge alone → 0°; badge + lever + push → 64.8°; closer returns and relatches in about 3.7 s; inside pull without
lever → 0.4°; inside lever + pull → 57.2°; inactive leaf under 100 N → 0.0°; expired badge → 0.4°. Lever retract
11.1 N at 0.055 m; hinge 11.5 N at the grip to 10°. G1 has not performed the door task yet.

![door outside](assets/coffee_station/door_20261112_001102/door_outside.jpg)

*Corridor side of the main entrance, lab run 20261112_001102.*

### Open questions for the user

- Real table size, arm base coordinates and bird-eye pose (all placeholders until measured or calibrated).
- The xArm base casting overhangs the back edge by 18 mm when the mounting plate is flush: keep, or move the bases
  forward 18 mm?
- Bird-eye: accept that the machine front is out of view, or move the stand?
- The stand-in machine (D00154) versus an exact Magnifica model (needs a Sketchfab account/token).
- Cup insertion straight along −x is blocked by the portafilter handle; datagen's planner uses a slide-in path.

## What is in the scene

| Area | Content |
|---|---|
| Shell | floor (extends 1.5 m into the corridor), 2.7 m walls (0.15 m), ceiling, 10 ceiling light panels (UsdLux RectLight 5000 K) |
| Doors (4) | hinged leaves (0.914 x 2.134 m, 22 kg) on a revolute joint in a fixed-base articulation (frame link fixed to the world). Pull side has a pull bar, push side a push plate; locked doors have a red indicator and hinge limits [0, 0]; unlocked doors open to 100 deg with a door-closer drive. `main_entrance` (south, opens in, push from outside), `side_door` (east, opens out, push from inside), `storage_door` (north, opens in, **locked**), `fire_exit` (west, opens out, **locked**) |
| Kitchenette (north wall) | 5 oak base cabinets with countertop, 4 wall cabinets, refrigerator, kettle, plant, trash bin |
| xArm-7 coffee station | `scene.py` work cell (maple table 1.83 x 0.91 m, two xArm-7 + grippers, UFactory wrist camera stands, 3 D435i camera prims, TARION bird-eye stand) written to `usd/xarm_station.usda` and **referenced**; north-east corner; machine on the west table edge, three mugs, handover spot, tray (see v2 section) |
| Seating | three 0.80 x 1.80 m tables with 4 chairs each, sofa + coffee table (lounge), work desk with monitor and office chair |
| People | 3 seated guests (table A twice, table B), 1 standing visitor near the entrance. Isaac Sim characters, posed statically, invisible capsule colliders |
| Robots | Go2 (Isaac Lab asset) on its dock near the entrance; G1 + Revo2 on its dock by the kitchenette, held by its URDF world joint (a docking gantry) until its controller frees it |
| Docks | coloured floor pads, visual only |

Assets, sources and licenses: [envs/coffee_lab/ASSETS.md](../envs/coffee_lab/ASSETS.md) (SimReady props CC-BY-4.0 with
attribution; Isaac assets referenced, not redistributed).

## Files

| Path | What |
|---|---|
| `envs/coffee_lab/layout.yaml` | the single layout config (room, doors, assets, props, xArm station items, people, deliveries, docks, robots, regions, map settings) |
| `envs/coffee_lab/maps/coffee_lab.pgm`, `.yaml` | Nav2 `map_server` map, 0.05 m, trinary |
| `envs/coffee_lab/maps/coffee_lab_semantic.json` | semantic locations for agent memory and the demo (schema `crossbot.coffee_lab.semantic/v1`) |
| `envs/coffee_lab/maps/coffee_lab_layout.png` | the figure above |
| `envs/coffee_lab/assets.lock.json` | pinned SimReady packages (URL at dataset revision, root USD, ZIP SHA-256) |
| `tools/envs/coffee_layout.py` | layout -> world geometry (shared by USD builder, map exporter and tests) |
| `tools/envs/build_coffee_lab.py` | USD builder (`--proxy` builds box proxies without assets or Isaac) |
| `tools/envs/export_maps.py` | occupancy map + semantic JSON |
| `tools/envs/fetch_assets.py` | downloads the SimReady packages |
| `tools/envs/open_coffee_lab.py` | opens the lab in a visible Isaac window: screenshots, physics checks, Isaac omap cross-check |
| `tools/envs/plot_layout.py` | layout figure (matplotlib) |
| `envs/coffee_lab/tests/` | tests (no Isaac needed) |

Generated, not in git: `envs/coffee_lab/usd/` (the full build references machine-local robot paths), `assets/`, `runs/`.

## Launch

On the laptop (Isaac Sim 6.0.1 at `C:\isaac-sim`, visible window):

```powershell
cd C:\Users\Dhruv\robotics\xarm_bimanual
python tools/envs/fetch_assets.py                     # once: 16 SimReady packages, ~2.2 GB, ~1 min
C:/isaac-sim/python.bat tools/envs/open_coffee_lab.py --rebuild --hold 600   # build + open, watch for 10 min
C:/isaac-sim/python.bat tools/envs/open_coffee_lab.py --shots --check --omap   # screenshots + physics checks + map check
```

Results go to `envs/coffee_lab/runs/<stamp>/report.json` with the screenshots. To use the lab from another script, open
`envs/coffee_lab/usd/coffee_lab.usda` after building it (prim paths: `/World/Robots/{g1,go2}/robot`,
`/World/XArmStation/cell/{left,right}`, `/World/Doors/<id>/{Panel,Hinge}`, `/World/Props/<id>`, `/World/People/<id>`).
Every relevant prim carries `customData` `crossbot:id` and `crossbot:semantic` (doors also `crossbot:locked`,
`crossbot:push_from`, `crossbot:pull_from`) for perception ground truth.

Maps and semantics, anywhere with Python + numpy + PyYAML: `python tools/envs/export_maps.py`. Tests:
`env -u PYTHONPATH .venv_crossbot/bin/python -m pytest -q -p no:cacheprovider envs/coffee_lab/tests`.

**Changing the floor plan:** edit `layout.yaml` (room size, door wall/offset/hinge/swing/locked, prop positions,
station pose, deliveries, docks, regions), then run `export_maps.py`, `plot_layout.py` and
`open_coffee_lab.py --rebuild`. The tests check that doors fit their walls, that G1 can reach the tray pickup and every
delivery pose from its dock and that Go2 can reach >97% of the free room; fix the layout if they fail.

## For the robot workstreams

- **G1 controller:** the G1 starts pinned (`/World/Robots/g1/robot/Physics/root_joint`, enabled). Set
  `physics:jointEnabled = false` on it when the WBC policy starts (Simwright's teleop runtime does the same). Joint
  drive targets/gains are set to the AGILE descriptor defaults (`configs/policies/agile_g1_velocity_height.json`), Revo2
  finger drives to kp 5 Nm/rad, kd 0.5 (the raw asset ships limp fingers). Self-collision off. Pelvis at 0.785 m.
- **Go2:** free base, standing on PD targets from Isaac Lab's `UNITREE_GO2_CFG` (kp 25, kd 0.5); settles at base
  z 0.285 m.
- **Nav2:** `maps/coffee_lab.yaml`. Static map = walls, door frames, locked doors and the projected footprint of every
  static prop in z 0.05-1.80 m (conservative: a chair or table counts as solid). Unlocked doorways are free; the door leaf
  itself is a dynamic obstacle the costmap must see (door closers return it to closed). People, robots, cups, tray are
  not in the static map.
- **Semantics:** `maps/coffee_lab_semantic.json` has doors (centre, hinge, opens into, push_from/pull_from, locked,
  approach poses inside/outside), seats (occupied_by), delivery tables (tray place point and robot pose), kitchenette
  counter, coffee machine and cup-fill point, cups, tray pickup (tray position and G1 pose), docks, spawns, regions.
- **Physics rate:** 200 Hz, TGS, CCD, CPU dynamics with MBP broadphase (see measurements).

## v1 lab baseline (laptop RTX 5080, Isaac Sim 6.0.1, run 2026-11-11 21:49 PST)

Room, kitchenette, seating and robots as verified for v1; the station and main-entrance door sections above supersede
the v1 station layout and door descriptions.

- Stage loads in 5 s once assets are cached (first ever load 44 s); build 4 s.
- Frame rate: 177 fps rendering with the timeline stopped; **110 fps playing, 1.84x real time** (7350 physics steps in
  20 s) with everything active. Collider cooking makes the first ~2 s after Play slower (0.75x real time).
- Profiling showed the default GPU broadphase made this scene step at 10-56 steps/s on this laptop; CPU MBP gives
  ~500 steps/s for G1 + shell. The builder now sets MBP explicitly.
- Settling over 40 s of simulated time: mugs, tray and kettle moved 0.0 mm (mug_1 rests 0.8 deg tilted on its handle),
  nothing fell through a surface; no invalid transforms or physics errors in the log.
- Go2 stands on its dock: base 0.285 m, tilt 0.4 deg, feet at 0.023 m (foot sphere radius); drifted 4 cm while settling.
- G1 held on its dock: pelvis 0.785 m, ankle links at 0.036 m (feet on the floor), no motion.
- Doors: unlocked doors driven open reach 69.9 deg and the closer brings them back to 2.6 deg within 12.8 s; the
  opening direction matches push/pull side (main entrance +, side door -). Locked doors stay at 0.0 deg under the same
  drive.
- Map: Isaac's collider-based occupancy generator (`isaacsim.asset.gen.omap`, slice z 0.3 m) found 1018 obstacle cells
  inside the room; all of them (100%) lie within one cell of an obstacle in the exported map (computed offline from the
  generator's raw buffer of run 20261111_215305; the in-launcher comparison code was updated afterwards and has not been
  re-run).
- Tests: 9 pass (footprint, hinge directions, locked doors in the map, G1 reachability of pickup and all three delivery
  poses with 0.30 m clearance, Go2 coverage, semantic content, committed map up to date, proxy USD door joints and a
  single physics scene).

Screenshots (Mana Storage `crossbot/coffee_lab/`): overview, overview_top, kitchenette_xarm, seating, seating_guests,
guests_closeup, door_main_entrance, door_side, door_storage_locked, door_fire_exit_locked, g1_dock, go2_dock,
after_physics_*, contact_sheet.jpg, layout_plan.png.

## Known gaps

- The layout is a proposal until the real floor plan arrives (door positions, which doors are locked, furniture).
- People are static stand-ins; they do not walk in, sit down or react. Isaac's People animations target a different
  skeleton; animating them needs omni.anim's runtime retargeting (`isaacsim.replicator.agent`) or a rig-matched clip.
- Cabinet, fridge and trash-bin doors/drawers are frozen (static props); only the room doors are articulated.
- No robot controller is part of this environment: G1 is pinned until the WBC workstream frees it, Go2 stands on PD.
- Sensors (lidars, robot cameras) belong to the sensor workstreams; the D435i prims in the station are camera prims
  only (the `d435i_rig.py` observation model is not attached here).
- The xArm station inherits the photo-estimated table and arm placement from `setup.json`.
- Only the main entrance has a latch, lever and badge reader; the other unlocked doors open by push/pull alone.
- Only the laptop has the assets; the Spark can build the proxy USD and maps but not the full scene until assets and the
  G1 USD are copied there.
