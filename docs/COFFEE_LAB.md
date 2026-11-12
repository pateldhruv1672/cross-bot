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

## What is in the scene

| Area | Content |
|---|---|
| Shell | floor (extends 1.5 m into the corridor), 2.7 m walls (0.15 m), ceiling, 10 ceiling light panels (UsdLux RectLight 5000 K) |
| Doors (4) | hinged leaves (0.914 x 2.134 m, 22 kg) on a revolute joint in a fixed-base articulation (frame link fixed to the world). Pull side has a pull bar, push side a push plate; locked doors have a red indicator and hinge limits [0, 0]; unlocked doors open to 100 deg with a door-closer drive. `main_entrance` (south, opens in, push from outside), `side_door` (east, opens out, push from inside), `storage_door` (north, opens in, **locked**), `fire_exit` (west, opens out, **locked**) |
| Kitchenette (north wall) | 5 oak base cabinets with countertop, 4 wall cabinets, refrigerator, kettle, plant, trash bin |
| xArm-7 coffee station | `scene.py` work cell (maple table 1.83 x 0.91 m, two xArm-7 + grippers, UFactory camera stands, 3 D435i camera prims) written to `usd/xarm_station.usda` and **referenced**; espresso machine between the arms, two mugs, serving tray at the south edge (G1 pickup side) |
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

## Verified (laptop RTX 5080, Isaac Sim 6.0.1, run 2026-11-11 21:49 PST)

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
- Door push/pull is modelled by geometry (push plate vs pull bar) and swing direction; there is no latch, so an
  unlocked door can be pushed open without turning a handle.
- Only the laptop has the assets; the Spark can build the proxy USD and maps but not the full scene until assets and the
  G1 USD are copied there.
