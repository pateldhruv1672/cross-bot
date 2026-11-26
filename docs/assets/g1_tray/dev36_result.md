# dev36: carry height servo (one fix, one dev run, 13 training seeds): clearance improves, spill gets worse. NOT adopted.

Cause found from dev33 traces before the fix: the arms do track the trim (tray above pelvis 44 mm at hold -> 73 mm in carry,
all 13 seeds), but the GR00T Walk policy holds the pelvis ~10 mm lower than Balance for the same 0.74 m height command
(0.747 -> 0.737 m). That 10 mm is the carry-clearance loss (late-carry clearance 25.3-26.1 mm vs 35 target).

Fix: `--carry-height-servo` (default off): bounded (+-25 mm) integral servo of the lower-body height command on the measured
pelvis height during carry, reference = pelvis height when the trim was measured.

| metric (13 seeds) | dev33 (no servo) | dev36 (servo) |
|---|---|---|
| late-carry clearance median (min-max) | 25.8 (25.3-26.1) mm | 32.2 (31.6-34.1) mm |
| carry pelvis median | 0.7374 m | 0.7446 m |
| tray tilt, median of per-seed max | 4.57 deg | 4.58 deg |
| spill proxy max | 0.970 (13/13 < 1) | 1.066 (6/13 < 1; FAIL s0,s1,s17,s18,s21,s22,s23) |
| release R0-R4 | 11/13 | 11/13 (new: s1 unload IK 2.04 mm, s18 hands under tray; s16/s20 now pass) |
| full R0-R6 | 11/13 | 4/13 |
| falls | 0 | 0 |
| placement x median (G3) | 10.1 mm | 4.6 mm, but spread -7.9..+33.1 mm, s20/s24 fail R5 (25.3, 33.1 mm) |

Verdict: clearance closer to target (still below 35 mm), but the full task regresses (spill proxy over 1 on 7 seeds,
placement spread widens). The G3 median 'pass' is a side effect of a different carry and is NOT a placement fix; placement
stays parked for Dhruv's decision and Stage B (seeds 25-34) was NOT run. Default unchanged (servo off). No limit relaxed.
Likely spill mechanism (untested): the integral servo changes the Walk policy's height command during gait, which adds
vertical oscillation of the tray; a rate-limited or feed-forward (constant +10 mm walk offset) version would be the next try.
No Vulkan / vkGetMemoryFdKHR errors in this or earlier G1 run logs.
