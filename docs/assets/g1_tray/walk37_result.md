# walk37: first walk-and-turn with the tray held (training seed 0, simulation, NOT recorded). Result: tray LOST.

Scenario `turn` (existing harness route): straight 1.5 m, turn +90 deg, straight 1.5 m, turn -90 deg, straight 1.0 m, at the
verified carry gait 0.15 m/s, turn rate 0.4 rad/s. Same carry configuration as dev33 (support payload split, layout CoM,
carry-clearance trim 35 mm, no height servo). One robot, seed 0, privileged grasp/carry inputs. Wide run walk37_wide and an
identical hand close-up run walk37_hands (same deterministic trajectory; tray lost at the same moment in both).

| segment | tray tilt median / max | tray above pelvis median (min) | clearance over pick height |
|---|---|---|---|
| leg 1 straight 1.5 m | 2.1 / 4.1 deg | 72 (66) mm | 25 mm |
| turn 1 (+90 deg, left) | 3.2 / 6.4 deg | 72 (63) mm | 23 mm |
| leg 2 straight | 5.3 / 13.7 deg | 69 (61) mm | 22 mm |
| start of turn 2 (-90 deg, right) | 20.0 / 32.9 deg | 67 (61) mm | 19 mm |

- Tray lost at carry t+22.2 s (sim 35.6 s), 0.4 s into the second turn, after 2.5 m walked. It rolled off the robot's right
  side and fell to the floor; all 4 cups tipped/off the tray. Final: tray_held False, cups 0/4 upright, spill proxy 9.96.
- The robot did NOT fall (pelvis 0.731-0.749 m throughout) and finished the route without the tray.
- Tilt grew progressively during leg 2 (after the first turn), before the second turn began; the close-up frames show the hand
  moving toward the tray corner. Most likely: the tray slipped/yawed in the bottom-support grasp during turn 1 and leg 2, and
  the reversed yaw of turn 2 tipped it off. Not yet measured (the trace has no per-hand wrist-in-tray log).
- Only standing holds and short straight carries (0.5 m place runs) were shown before; this is the first turn with the tray.
- No Vulkan / vkGetMemoryFdKHR errors in either log. Spark render slot claimed and released for each run.

Screenshots (wide + hand close-up, incl. the moment of loss): /cloudspace/projects/cross-bot/g1_tray/walk/
(wide_contact_sheet.jpg, hands_contact_sheet.jpg and individual frames). Runs: Spark runs/g1_tray/walk37_wide, walk37_hands.

Next (not done): log wrist-in-tray per tick during carry to confirm the slip; candidate fixes are a lower turn rate
(0.4 -> ~0.15 rad/s), a firmer thumb lock during turns, or yaw-rate feed-forward on the arms. Walking-then-place on a
second table and Nav2 remain blocked behind this.
