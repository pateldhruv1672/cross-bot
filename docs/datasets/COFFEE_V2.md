# Coffee v2: full-episode reference and acceptance protocol

Status: local diagnostic tools for the existing Isaac Sim station. **Not yet an Isaac Lab environment, a batched cuRobo solver, or a training release.** The public v1 release stays intact. See issues #17 (planning), #19 (loaders), #20 (learning), #27 (evaluation) and #70 (release).

## Use the reference path

Use the existing simulator installation and reviewed station assets. Generate all observations in one process with one table-local world per scene. Run `plan` for a non-simulating inspection, `capture` to run physics on a reserved, idle machine, `export` after the batch finishes. Use a new output directory for every operation. The commands below use a local planner; set `--host` and `--port` to match the actual single-client service. Do not start a duplicate planner or connect a health probe to it.

```bash
python tools/datagen/coffee_v2.py plan --scenes 81001 81002 81003 81004 --out runs/v2/preview
python tools/datagen/coffee_v2.py capture --scenes 81001 81002 81003 81004 --out runs/v2/raw
python tools/datagen/coffee_v2.py export --batch runs/v2/raw/batch_000 --out runs/v2/diagnostic
```

Use the LeRobot 0.7.0 environment for export. Do not train on `diagnostic`.

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ds = LeRobotDataset('local/crossbot-coffee-v2-diagnostic', root='runs/v2/diagnostic')
frame = ds[0]
print(ds.num_episodes, frame['observation.state'].shape, frame['action'].shape)
```

`capture` forwards the North Star `FIX` options to the original `run_make_coffee` expert, `flat_v2` support, open D00864 cup, D00154 machine, CPU PhysX and multiple concurrent cells. The current service changes the obstacle world per request and serializes planning. Simulator ticks and rendering are shared. Do not report this as parallel motion planning, independent lighting or independent resets. Preserve the batch summary and raw RGB-D for every attempt, including failed plans, missing scenes and transport failures. Keep cuRobo privileged object inputs out of the learned policy. A cup payload is not fluid simulation.

## Recording contract

One uninterrupted coffee per episode: approach and place, button press, brew wait, withdrawal and handover, right-arm placement on tray. The `arm_a_clear` stage, if present, must pass too. Preserve frame-level phase and stage spans (half-open) in `meta/coffee_v2.json`. The current reference uses a fixed left-side layout with randomized scenes and the original recorder's diagnostic and exclusion rules. The export refuses a changed collision model or missing machine fixes, a failed stage, dropped clocks, broken indices or omitted brew phase. It is not a new collision validator. The raw manifests, sensor outputs and failure traces remain authoritative.

The RGB export has overhead and both wrists, 15 Hz at 848 × 480; state and action are 16-D, left 7 joints + gripper then right 7 joints + gripper. Original frames contain the last command already applied. This diagnostic pairs measured state/image at t with the commanded endpoint at t+1. The terminal observation remains in raw data, not a fabricated final action. This is a hypothesis to validate by replay; one endpoint does not recover all eight 120 Hz commands. Preserve the full control trace in the Isaac Lab recorder. A matching timestamp alone does not establish sensor freshness. Evaluate landmark projection and lag on moving frames. Before training, replay exported targets through the same controller and compare stage outcomes, tracking, gripper contact and camera timing with the original. Never silently strip exclusion or enable training in the diagnostic loader.

One label per complete coffee; generate skill-conditioned samples from the same recording. Split by source scene before collection and keep retries, perturbations, recoveries, steps and camera views in the same group. Do not count four derived clips as four independent demonstrations. Use new seed groups not used by v1, and keep a final test manifest physically separate from fitting or checkpoint selection. For a K-observation, H-step rollout at stride F, require local start + (K - 1 + H) × F < episode length; for a policy chunk require all chosen target rows within the episode. Compute normalization on training groups only; record absolute targets and derive arm deltas relative to the same chunk-start measurement at training and deployment, grippers absolute.

## What remains before release

1. In Isaac Lab, implement an independent reset and control buffer per station. Verify the installed Isaac Lab / Isaac Sim / PhysX combination, assets and sensor parity against the reference. Compare the same seed list serially and at widths 4 and 8. Report full attempts, infrastructure exclusions, physical failures, accepted episodes/hour, memory peaks and correlated lighting. Do not assume speedup.
2. Verify cuRobo FK, joint order and limits against the loaded articulations. Check station obstacles, the other arm and held-cup swept geometry, including attach and detach. Verify no cross-cell world or carried-object leakage. Compare real native batching, if supported by the installed solver, with serialized calls. Log path, solver and world revisions, selected joint solution, retries and failures. Do not force a single IK solution or drop hard seeds to inflate success.
3. Freeze split and version receipts, inspect pilot video at 1x, audit replay and training eligibility before bulk capture. Keep excluded demonstrations out of every training sampler. Version the resulting LeRobot dataset, verify a clean reload and seek separate approval for Hub publication.
4. Start the shared bimanual π0.5 comparison at 100 eligible training scenes, with nested 50/100/200 subsets and separate validation/test groups. Scale toward 500 only if held-out stage and end-to-end performance warrant it. Log corrective data separately. Keep the scripted expert and learned policy results distinct from live agent-team behavior.
