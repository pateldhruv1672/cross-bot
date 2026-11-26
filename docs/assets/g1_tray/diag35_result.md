# diag35: release failures s16/s20 are batch-composition dependent, not a squat-lead problem (diagnostic, not gate-eligible)

Two 2-robot runs on seeds 16 and 20, same configuration as dev32/dev33 apart from the squat lead:

| run | squat lead | s16 | s20 |
|---|---|---|---|
| dev33 (13-robot batch) | 10 mm (default) | FAIL: squat drift 10.1 mm > 10 | FAIL: unload IK 2.28 mm > 2 |
| dev34 (2-robot) | 4 mm | FAIL: squat stall (no measured descent 1.5 s) | FAIL: same stall |
| diag35 (2-robot) | 7 mm | PASS full R0-R6 (drift 7.5 mm, unload IK 0.013 mm) | PASS full (drift 8.4 mm, unload IK 0.02 mm) |
| diag35 control (2-robot) | 10 mm (default) | PASS full (drift 7.5 mm) | PASS full (drift 8.5 mm, unload IK 0.02 mm) |

Conclusion: at the default lead both seeds pass when simulated in a 2-robot batch, with numbers nearly identical
to lead 7 mm. The lead is therefore NOT what fixes them; lead 4 mm is harmful (stall). The dev32/dev33 failures
appear only when the same seeds run inside the 13-robot batch. The s20 unload-IK failure happens BEFORE the squat,
so no squat parameter could affect it. Placement also differs by batch: s16 dx 6.0 (13-batch) vs 3.4 mm (2-batch),
s20 dx 10.1 vs 5.2 mm. Candidate causes (not tested): PhysX solver/GPU interaction across many articulations in
one scene, or env-spacing/neighbour effects. This also bears on the parked placement gate: part of the 10.1 mm
median may be a batch artifact. Release work stopped here per coordinator rule; nothing adopted, default unchanged.
