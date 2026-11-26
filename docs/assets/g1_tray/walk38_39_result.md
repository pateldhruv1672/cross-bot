# walk38 / walk39: two single fixes for the tray loss in turns (seed 0, same route, training seed, not a result)

In-hand slip CONFIRMED from walk37's per-tick wrist-in-tray log (cumulative change from carry t+1 s):
| segment | right wrist x | right wrist z | left wrist y | tray tilt max |
|---|---|---|---|---|
| straight 1 (1.5 m) | -18.3 mm | -8.8 mm | +10.6 mm | 4.1 deg |
| turn 1 (+90) | -27.2 mm | -23.4 mm | +10.7 mm | 6.4 deg |
| straight 2 | -40.2 mm | -38.9 mm | +22.1 mm | 11.3 deg |
| turn 2 start | lost | | | 33 deg |
The right hand slides back along the tray and drops below it continuously while walking, not only in turns; the turns add to it.
The tray finally pivots off the right hand. (The yaw of the wrist in the tray frame is now logged too.)

| run | change | outcome |
|---|---|---|
| walk37 | baseline (turn 0.4 rad/s, thumb press 2 mm) | lost 0.4 s into turn 2, after 2.5 m |
| walk38 | `--turn-rate 0.15` | WORSE: lost during turn 1 (longer turn, more time slipping), t+21 s |
| walk39 | `--thumb-press-m 0.006` (firmer FK thumb lock, flex 0.6375 -> 0.675) | leg-2 tilt max 6.7 vs 11.3 deg, but still lost in turn 2 at t+23.3 s |
Robot did not fall in any run. Neither fix keeps the tray; 2 more seeds were therefore not run. No Vulkan errors.
Screenshots: /cloudspace/projects/cross-bot/g1_tray/walk/ (walk38_*, walk39_* wide and hands).
