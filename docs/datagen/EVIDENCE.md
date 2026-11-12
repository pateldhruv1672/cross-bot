# Datagen evidence (bimanual coffee station)

Real artifacts from the datagen pipeline (branch `datagen/pipeline`, PR #31). Refs #17, #18, #15, #1.
Every image below is an unedited frame grid written by `tools/datagen/contact_sheet.py` from a recorded
episode, or a plot of a measured study. Nothing here is a real-robot result: all of it is Isaac Sim 6.0.1
on the laptop (RTX 5080) with cuRobo 0.9.0 planning on the DGX Spark.

Contact-sheet layout: one row per phase, columns **left wrist D435i | bird-eye D435i | right wrist D435i** (RGB).

## 1. Cup handover spot → tray (pilot v1): 2 of 6 attempts succeeded

Station: main `4af1d0a` (machine at the SW corner, bases ±0.5 m). That layout has since been superseded by
coffee_env's option A (`coffee/station-option-a` 8b8501d), so these episodes must be re-piloted there.
Code: the collector as committed in `eb03c8a`. Run: laptop `runs/datagen/pilot_v1`, indices 0–2, 2 attempts each.

| Episode | Outcome (success.place check) |
|---|---|
| 0000 a0 | failed: planner found no descent (`plan descend: None`) |
| **0000 a1** | **success**: xy error 4.7 mm, z error −10.0 mm against the checker's target height, tilt 0.0°, released |
| 0001 a0 / a1 | failed: no reachable grasp / approach pose (3 frames) |
| 0002 a0 | failed: no reachable grasp |
| **0002 a1** | **success**: xy error 2.0 mm, z error −10.0 mm, tilt 0.0°, released |

![handover_to_tray 0000 a1](../assets/datagen/pilot_v1/handover_to_tray_0000_a1_sheet.jpg)

*Episode 0000 a1 (105 frames, 7.0 s sim). Bird-eye column: the right xArm grasps the green mug at the handover
spot by friction (no attachment), carries it and lowers it into the wooden tray; the right-wrist column shows
the mug held, then standing in the tray. Last row: mug in the tray, gripper retreated. Known defect visible in
row 1: the first bird-eye/right-wrist frame is a stale render buffer (striped noise). Warm-up renders were added
afterwards; QA must still reject such frames. Video: [preview.mp4](../assets/datagen/pilot_v1/handover_to_tray_0000_a1_preview.mp4) (0.5 MB).*

![handover_to_tray 0002 a1](../assets/datagen/pilot_v1/handover_to_tray_0002_a1_sheet.jpg)

*Episode 0002 a1 (106 frames, different table texture and lighting): same task, the mug ends in the tray near its
edge. Same first-frame defect.*

Limits: 3 scenes, one variant, old station layout. 4 of 6 attempts failed in planning, so this is not a
yield estimate for the 800-episode run.

## 2. Button press: SUPERSEDED (wrong button geometry)

![press one_cup SUPERSEDED](../assets/datagen/pilot_v2/press_one_cup_0000_a0_sheet_SUPERSEDED.jpg)

*Pilot v2, `press_button/one_cup` episode 0000 a0, station 8b8501d (machine at (−0.72, −0.036) facing +x),
code `d70b0a4`. The left wrist view approaches a row of black disc buttons lying flat on top of the machine
stand-in and presses one_cup. The checker measured 4.03 mm target travel, no other button moving and the
machine entering the brewing state (2/2 recorded, plus 6/6 unrecorded presses on power, one_cup and rinse).
**This does not count as press evidence.** On 2026-11-12 01:18 the user ruled the buttons must sit on the
machine's vertical front face and be pressed horizontally. The expert now pushes along the button normal
(`crossbot/datagen/world.py` `press_poses`, commit `bf37338`); it will be re-piloted on coffee_env's
face-mounted buttons.*

## 2b. Button press on the vertical front face (pilot v3): 5 of 5 recorded presses succeeded

Station: coffee_env `coffee/station-option-a` d7bac6d (overlaid locally, not committed here): buttons on the D00154
stand-in's vertical control face, bases ±0.45 m, machine (−0.72, −0.036) facing +x. Real D00154 mesh colliders (the
earlier pilots in this worktree used the procedural proxy because the asset folder was missing). Code: this branch,
press along −normal with the closed fingers, push commanded 6 mm past the cap surface.

| Button | Max travel (trigger 3 mm, limit 4 mm) | Other buttons | Machine state after | TCP − commanded push (x, y, z mm) |
|---|---|---|---|---|
| power | 4.01 mm | none moved | power on | 4.2, −2.2, −5.7 |
| one_cup | 4.01 mm | none moved | brewing one_cup | 4.2, −2.3, −5.3 |
| two_cups | 4.01 mm | none moved | brewing two_cups | 4.2, −2.6, −5.4 |
| hot_water_steam | 4.01 mm | none moved | hot water on | 4.2, −4.5, −12.9 |
| rinse | 4.01 mm | none moved | rinsing | 4.2, −3.1, −5.1 |

ground_coffee is not in the dataset task mix and was not run.

![press one_cup pilot v3](../assets/datagen/pilot_v3/press_one_cup_0000_a0_sheet.jpg)

*press_button/one_cup 0000 a0 (81 frames). Left-wrist column: the closed gripper approaches the stainless stand-in and
faces its black control strip, then pushes the one_cup cap horizontally and backs off. Bird-eye column: the left arm
reaches toward the machine, but the machine itself is at the very left edge of the bird-eye image, mostly out of frame,
so the bird-eye camera does not cover the button interaction (reported to coffee_env). Right-wrist column: arm B idle.*

Limits: privileged expert (button pose from the station config, not perception); one episode per button; the TCP sits
5–13 mm low at the press (gravity sag of the simulated drives), which the 7 mm cap radius tolerated here.

Diagnosis of the earlier stall (0.1–1.3 mm travel on c85c41a): cuRobo FK matched Isaac's TCP to 0.0 mm at the same
joints and rays hit the right caps; coffee_env found the stand-in's control-housing hull 1.8 mm proud of the strip,
jamming the caps, and fixed it in d7bac6d.

## 3. Machine placement: cuRobo reach study

![machine placement reach grid](../assets/datagen/reach/option_a_grid.png)

*`tools/datagen/reach_study.py`, left-arm cuRobo IK over candidate machine centres (front facing +x), bases at
±0.5 m: green = all six buttons and the spout reachable, orange = spout only, red = neither. The original SW
corner placement (dashed blue) cannot reach the buttons; the west-edge band around y ≈ −0.08…+0.16 can. This
is IK only (old top-mounted buttons); the selected pose was then checked with full motion plans below.*

Full collision-checked motion plans (home → pre-press → press → retreat for every button; side-grasp
pre-insert → straight insert → retreat at the spout; both arms at the handover spot; arm B over 5 tray points),
station 8b8501d, props held at the same world poses for every spacing. Planned motions only, no physics.

| Base separation | Arm A worst button / spout | Arm B handover / tray far corner | All planned OK |
|---|---|---|---|
| 0.70 m | 0.543 / 0.478 m | 0.453 / 0.654 m | yes |
| 0.85 m | 0.519 / 0.448 m | 0.513 / 0.676 m | yes |
| 0.90 m | 0.513 / 0.441 m | 0.534 / 0.684 m | yes (one tray plan 0.004 rad from a joint limit) |
| 1.00 m | 0.504 / 0.429 m | 0.577 / 0.704 m | yes (same flag) |

These rows also use the superseded top-mounted button positions; rerun once the face-mounted frames land.

## Not shown yet

- Cup into and out of the spout: not working (table → spout 0/4 on 8b8501d: slide-in planning and one tipped cup).
- QA module, render-lag measurement, LeRobot converters (#19): not done.
