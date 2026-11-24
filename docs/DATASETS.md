# Datasets: crossbot-episode/v1 -> LeRobot v3 -> Hugging Face -> training

Status 2026-11-12 11:45 PT (branch `dataset/lerobot-export`, workstream `dataset`; PR #64 draft; commits published only by the Spark autopush cron). **Pipeline prepared and measured on existing
diagnostic recordings only. No bulk collection, no upload, no training run has happened.** Every number below comes from
the files in [`docs/assets/datasets/lerobot_diag/`](assets/datasets/lerobot_diag/) unless it is marked *assumed* or
*projected*.

Target repos (public, approved by Dhruv, currently empty, verified via the Hub API 2026-11-12):
`dhruv1672/crossbot-xarm-coffee-rgb`, `dhruv1672/crossbot-xarm-coffee-rgbd` (one xArm recording exported twice, 800
episodes) and `dhruv1672/crossbot-g1-tray-delivery-rgbd` (G1, 400 episodes).

## Decisions in force (Dhruv, 2026-11-12 18:06 PT; canonical `cross-bot/state/decisionApprovals/2026-11-12-1806`)

- Raw storage: network or Spark, conditional on capacity + sustained-transfer checks; no deletion authorized
  ([datasets/STORAGE_AND_TRANSFER.md](datasets/STORAGE_AND_TRANSFER.md)). Failed-attempt retention / per-session cap: **undecided**.
- Licence: CC-BY-4.0 for our contributions, subject to the source-asset audit
  ([datasets/licence_config_v1.json](datasets/licence_config_v1.json), [datasets/ATTRIBUTION.md](datasets/ATTRIBUTION.md)).
- Depth: B1 depth3 primary, B2 metric point map as ablation (no full training authorized).
- Upload: exactly one xArm RGB pilot episode to `dhruv1672/crossbot-xarm-coffee-rgb`, only after QA, export blockers and the
  licence audit clear for that episode ([datasets/pilot_candidate_v1.json](datasets/pilot_candidate_v1.json)). Nothing uploaded.
- Correction (2026-11-12 18:3x PT): multitable `scene` / `machine_pose` / `multitable` meta fields are JSON objects (verified in
  all 107 press metas). An earlier QA note calling them Python repr strings was wrong; `normalize_meta` only parses
  strings and is a no-op for these recordings.

## 0. Skill-first multitask plan (current direction, 2026-11-12)

**Correction (Dhruv, 11:21 PT):** the unit of data is a short, independently verified skill episode. One
instruction-conditioned multitask model is trained for the xArm cell; robot agents compose, verify and retry skills. The
full coffee workflow is NOT a prerequisite for collecting an independently ready skill; it remains required for integrated
serving claims and is evaluated separately. Canonical plan: Firebase `cross-bot/state/datasetPlan/skillCollection`.
Inventory evidence: [assets/datasets/skills/](assets/datasets/skills/) (read-only scan of every recording on the laptop
and the Spark, manifest SHA-256 verified, below-normal priority, nothing modified).

### 0.1 Inventory of existing recordings (exact)

54 unique xArm-cell recordings (51 laptop + 3 Spark-only perception captures; 4 Spark copies match laptop manifests by
SHA-256 and are not counted twice) and 11 G1 recordings (other embodiment, separate dataset/model).

| class | count | which |
|---|---|---|
| usable_for_training (candidate) | 10 recordings = **5 unique scenes** | merged-station presses `coffee-flow/press_v1`: power, one_cup, two_cups, hot_water_steam, rinse; and `datagen/pilot_v3` re-recordings of the SAME 5 scenes (same seeds, identical scene JSON, joint trajectories within 0.008 rad except hot_water_steam) |
| diagnostic_only | 11 | lid_v16 (one verified post-release lid closure, but held-lid planning predates the reviewed held-object checks; unilateral lid, cup not held by the other arm); lift_hold_v1 empty/half/full (D00864 lifts, recorder marked "diagnostic, no task success claim", pre-fix held-object planning); datagen pilot_v1 handover a1/a2 (pre-final station, stale first renders, no target_source); pilot_v2 one_cup x2 (pre-final station); perception_validation_v3, outlet_v3, outlet_phaseA (evaluation-only viewpoint bursts) |
| failure_library | 25 | flow_v1-v5 and serve_v1 (all failed at `to_spout`), lid_v1-v15 (lid trials before the first closure), 4 aborted 3-frame handover attempts |
| unusable | 8 | perception_validation_v1/v2 (0 frames), datagen pilot/pilot_v1 `0000_a0` (older npz layout without camera keys), outlet_v2 (no manifest), 3 `xarm_episodes` v0 demos (no actions) |

Press verification (offline, `skills.verify_press`, from recorded state only): all 10 press recordings pass: target
travel 4.01 mm (pilot_v2 4.03) and back to 0.0 mm, every other button 0.0 mm, machine state equals the recorded
`goal.expect`, precondition true, idle (right) arm moved at most 0.0004 rad, cup moved 0.0 mm (rinse scene has no
object pose), actions on every step, acting-arm target-vs-next-state p95 0.069-0.071 rad. Collision validity is only
proxied (planner world `authored_mesh_boxes`, no unintended button/object/arm motion); recordings carry no contact log.

Provenance findings: (1) `station.setup_sha256` hashes raw bytes, so the laptop's CRLF checkout of the identical
`setup.json` records `5e38f19a…` instead of main's `994cb032…` (LF-normalised hashes are equal); the inventory and
`skills.setup_sha_lf` normalise line endings. (2) No recording stores its code commit; source version is known only by
time window (press_v1 from the coffee-flow worktree around 03:35 PT, pilot_v3 from datagen `d8c655b`).

Held-object recordings (lifts, placements, handovers, lid) are NOT counted as safe successful demonstrations: they were
planned before the reviewed held-object, attach-frame and finger-contact fixes (coffee `8b3ec64`/`1e7f80b`, not yet run in
simulation), whatever their outcome.

**First ready skill: `press_button`** for power, one_cup, two_cups, hot_water_steam and rinse (`ground_coffee` has no
successful recording). It is ready for a small inspected pilot, not for scaling: blockers are (a) every press_v1 episode
is marked `excluded_from_training` by its recorder ("pilot, privileged scripted expert") and needs owner/coordinator
release, (b) one scene per button, all arm A from the home pose, (c) no code commit and no contact log in meta, (d) power
has a stale first frame (trimmed as a segment boundary). Every other skill is **missing** as training data.

Local reuse check (diagnostic, laptop, LeRobot 0.7.0): the 5 press_v1 scenes exported as skill clips (rgb, power
trimmed at source row 1): 5 episodes / 412 frames, LeRobotDataset QA ok, state/action error 0, geometry 6e-8, RGB PSNR
median 42.4 dB (min 39.9), spawn-worker DataLoader full pass, 1.29 MB/episode. `task` = "press the {button} button",
`skill.id` 0, `skill.arg` button index, `aux.action_mask` left arm, `source.frame_index` and `time.sim_s` keep source rows
and simulator time; `label.episode` keeps diagnostic = 1 and excluded = 1.

### 0.2 Skill taxonomy (`crossbot/datasets/skills.py`)

| id | skill | arms | parameters | precondition | verifier (labels only, from recorded sim state) |
|---|---|---|---|---|---|
| 0 | press_button | one (arm A reaches the panel) | button (6) | target released, required machine state (power on for brew buttons) | travel >= 3.5 mm then < 0.5 mm, others < 0.5 mm, machine change == goal.expect, idle arm < 0.01 rad, objects < 2 mm (implemented) |
| 1 | pick_cup | one | fill empty/half/full | cup upright, free, gripper empty | lifted >= 20 mm, tilt < 10 deg, held 1 s, fill unchanged |
| 2 | place_cup_under_outlet | one | fill | cup held upright | on drip tray within 5 mm of the outlet target, upright, released, gripper clear of the wand |
| 3 | remove_cup_from_machine | one | fill | cup on tray, brew finished | held clear of the body, upright, fill unchanged |
| 4 | place_cup_on_handover_table | one | fill | cup held | inside the spot radius, upright, released, stable 1 s |
| 5 | stabilize_cup_and_seat_lid | **both, synchronized** | fill | open cup on the spot, lid staged, both arms free | lid seated (z <= 1 mm, xy <= 1.5 mm, tilt <= 3 deg) after release AND after 1.5 s with grippers away; cup never tipped |
| 6 | place_lidded_cup_in_tray | one | fill | lidded cup on the spot | in a tray slot, upright, lid still seated |
| 7 | wait_for_brew | none (environment) | - | brew started | machine.brewing cleared: deterministic agent/environment logic, not learned |

Verifiers 1-6 are specified, not yet implemented (no valid recordings to test them on).

### 0.3 One xArm-cell model: schema and conditioning

- One model for the xArm cell only (SmolVLA first). No shared action head across xArm, G1 and Go2: G1 (state 51, action
  44, legged base) and Go2 keep their own models/controllers.
- Observation: 3 RGB cameras (+ optional depth3 view, section 7), `observation.state` 16 = both arms 7 joints + gripper.
  Action: 16 absolute joint/gripper targets at 15 Hz for BOTH arms in every skill; the idle arm's target is "hold".
  `aux.action_mask` marks acting arms (one arm: 8 ones; synchronized bimanual: 16) for loss weighting/evaluation; arm
  identity is also explicit in `task.acting_arm`.
- Conditioning: `task` = skill instruction filled only from explicit goal metadata ("press the one cup button", "pick up
  the full cup"); `skill.id` and `skill.arg` (button index or fill code) are recorded for analysis and are not policy inputs
  unless a run declares them. The recorder's own instruction is kept in the sidecar.
- Fill states empty/half/full are separate parameter values with their own payload; the per-frame fill comes only from
  the recorder's per-step `fill` field.
- `stabilize_cup_and_seat_lid` is recorded as ONE synchronized episode with both arms' actions at every step (one arm holds
  the cup, the other seats the lid), never stitched from two unilateral clips.

### 0.4 Segmentation and reuse rules (implemented: `load_item` / `export` segments)

- A clip is `[start, end)` of a source recording: rows and frames untouched, simulator time in `time.sim_s`, source row in
  `source.frame_index`, boundaries + `source_episode_id = <episode>@<manifest sha256[:16]>` in the sidecar. All cameras,
  state and action stay synchronized because a clip is a row range.
- A clip's success label comes from its own skill verifier (`success_source: segment verifier`); the whole recording's
  outcome is kept separately (`episode_manifest_success`). Names never decide labels.
- Start states: each skill also collects starts produced by the preceding skill (e.g. press after a cup was placed,
  pick from the drip tray), plus fill, pose and small disturbance variation.
- Failures and recoveries go to a separate failure library with outcome labels; never mixed into imitation training.
  A recovery clip is labelled with its recovery skill and the failed source clip id.
- Splits are grouped by scene seed (`skills.split_group`): every clip and re-recording of a scene stays on one side;
  held-out = 20 % of groups by salted hash (`assign_split`). Example: pilot_v3 and press_v1 share seeds, so they share groups.
- Privileged simulator values (`privileged.*`, verifier quantities, goal targets) supervise labels and the scripted expert
  and are excluded from policy inputs.

### 0.5 Per-skill gates and proposed budgets

A skill may scale only after: (1) a demonstrator that completes it with independently checked pre/postconditions and
collision validity (contact log or reviewed planner checks at the exact code version), (2) a short inspected pilot
(contact sheets reviewed) with complete synchronized records and loader QA at that version, recording the code commit
and dirty flag in meta, (3) verifier agreement with an independent check on every pilot episode, (4) grouped held-out
scenes, (5) storage/licence approval. No dependency on unrelated G1, Go2, perception or full-serving gates.

| skill | pilot (inspected) | proposed budget (of 800) | status today |
|---|---|---|---|
| press_button (6 buttons, arm A) | 6 buttons x 5 seeds = 30, incl. post-place start states | 120 (20 per button) | first ready: 5 buttons verified, owner release needed |
| pick_cup (empty/half/full) | 3 fills x 5 = 15 | 120 | blocked: held-object fixes not yet run |
| place_cup_under_outlet | 3 x 5 = 15 | 120 | blocked: 0 successes (to_spout fails), coffee round 7 |
| remove_cup_from_machine | 3 x 5 = 15 | 110 | blocked: needs a placed cup first |
| place_cup_on_handover_table | 3 x 5 = 15 | 100 | blocked: only pre-final-station successes |
| stabilize_cup_and_seat_lid (synchronized) | 3 x 5 = 15 | 160 | blocked: 1 unilateral closure, needs bimanual demonstrator |
| place_lidded_cup_in_tray | 3 x 5 = 15 | 70 | blocked: no recordings |

Budgets weight harder and longer skills more; all are proposals for Dhruv. Composed workflows: about 20 held-out scenes
run press -> place -> wait_for_brew -> remove -> handover -> lid -> tray to measure composition, state transitions and
recovery budgets; not a prerequisite for skill collection. At 80-250 frames per clip, 800 clips are about 110-340 GB raw
(1.70 MB/frame), so storage/retention (section 5) still needs a decision.

Agent retries in collection and composed evaluation: verify before retry; at most 2 retries per skill per workflow, then
escalate. Presses are not idempotent (power toggles, brew starts): re-press only after the machine state confirms no
change; an uncertain outcome is reconciled from machine state, never by pressing again; never re-press a brew button while
`brewing` is set or the cup is filling. Retries never compensate a spill, tip or collision. Data collection is driven by
the scripted verifier state machine; the live LLM closed loop is not relied on (e2e D2 0/2, empty plans on repeated
recipe actions).

## 1. Pipeline

```
Isaac collector (laptop: 2 windows, Spark: 1 job)        crossbot/hal/episode.py EpisodeWriter
  -> raw episode: meta.json, steps.jsonl, frames/NNNNNN.npz (RGB uint8, depth_mm + aligned_mm uint16), manifest.json (SHA-256)
  -> ingest (bridge/laptop/push_episodes.ps1 -> bridge/spark/ingest.py: hash-verified, raw/ or quarantine/)
  -> gate_episode()            crossbot/datasets/lerobot_export.py   (dataset-content gate, section 4)
  -> export(variant=rgb|rgbd)  tools/datasets/export_lerobot.py      (LeRobot 0.7.0 LeRobotDataset.create, v3.0)
  -> qa_lerobot.py             real LeRobotDataset load + full iteration + DataLoader pass + exact depth check
  -> (approved step, not done) push to the Hub
  -> lerobot-train (SmolVLA first) on the Spark
```

```bash
# environment (Spark): LeRobot 0.7.0, torch 2.15.0 (cu130, aarch64, CUDA on GB10), torchcodec 0.17, av 15.1, datasets 5.2
~/Dhruv/envs/lerobot/bin/python tools/datasets/export_lerobot.py --gate-only --variant rgb --repo-id x/y --root /tmp/x EP...
~/Dhruv/envs/lerobot/bin/python tools/datasets/export_lerobot.py --variant rgbd --content \
    --repo-id dhruv1672/crossbot-xarm-coffee-rgbd --root /data/lerobot/xarm-rgbd EP...
~/Dhruv/envs/lerobot/bin/python tools/datasets/qa_lerobot.py --root /data/lerobot/xarm-rgbd --repo-id dhruv1672/crossbot-xarm-coffee-rgbd
```
`--diagnostic` (default) records gate failures in the provenance sidecar; `--content` refuses any episode that fails the
gate. Run the tools with `env -u PYTHONPATH` on the Spark (ROS Jazzy's PYTHONPATH breaks pytest plugins in other venvs).

## 2. Schema (LeRobot dataset v3.0, `fps = meta.record_hz`)

LeRobot policy semantics decide the key names: `dataset_to_policy_features` turns every `observation.*` key into a STATE
input and every `action*` key into an ACTION output. So only `observation.state`, `observation.images.*` and `action`
use those prefixes; everything else uses prefixes no policy consumes by accident.

| key | dtype / shape | content |
|---|---|---|
| `observation.images.<cam>` | video (H,W,3) | RGB, AV1 (SVT-AV1, CRF 30, LeRobot default), yuv420p. xArm cams `left_wrist`, `right_wrist`, `bird_eye`; G1 `head_d435`. 848x480 |
| `observation.images.<cam>_depth_raw` | image (H,W,1) uint16 mm, `info.is_depth_map`, `depth_unit: mm` | **RGB-D repos only.** D435i model depth in the DEPTH optical frame (K_depth). Lossless: raw TIFF bytes in parquet, 0 = no return |
| `observation.images.<cam>_depth_aligned` | same | **RGB-D only.** Depth aligned to the colour optical frame (alignment.py, librealsense port) |
| `observation.state` | float32 | xArm (16): per arm q1..q7 [rad] + gripper [0 open..1 closed]. G1 (51): 29 body joints + 22 Revo2 hand joints (names in info.json) |
| `action` | float32 | xArm (16): commanded joint targets + gripper, same layout. G1 (44): 29 joint position targets, 6+6 hand commands, base [vx, vy, wz] |
| `camera.<cam>.T_world_color` | float32 (16) | per-frame 4x4 row-major, colour OPTICAL frame (+Z fwd, +Y down) in world, at capture/render time |
| `camera.<cam>.K_color` | float32 (9) | 3x3 colour intrinsics (per frame, so calibrated real data can vary) |
| `camera.<cam>.T_world_depth`, `.K_depth` | float32 (16), (9) | RGB-D only. `T_world_depth = T_world_color @ T_color_depth`, `T_color_depth` = translation (-0.015, 0, 0) m (d435i_profile.json `rgb_to_depth_offset_m`; alignment.py X_colour = X_depth - tx; unit-tested) |
| `aux.ee_pose_world` (xArm) | float32 (14) | per arm TCP xyz + quaternion **wxyz** (Isaac get_world_poses) |
| `aux.body_qd`, `aux.joint_tau_measured`, `command.tau_ff` (G1) | float32 (29) | joint velocities, measured torques, feed-forward torques |
| `privileged.*` | float32 | simulator ground truth, **evaluation only, never a policy input**: xArm `object_pose` (xyz+wxyz), `buttons` (travel); G1 `pelvis_pos`, `tray_pos`, `cups_pos` (4x3, NaN-padded), `imu_sim` (root-state stand-in) |
| `time.sim_s`, `time.wall_offset_s`, `time.gap_before` | float32, float32, int64 | recorded simulator time; wall time since episode start; 1 when the simulator interval to the previous step is not 1/fps |
| `label.episode` | int64 (7) | `[success, scripted_expert, held_out, privileged_targets, diagnostic, excluded_from_training, full_serving_success]`, -1 = unknown |
| `task.stage` | string | task stage from the recorder's per-step `stage`; `unknown` when not recorded |
| `task.fill_fraction` | float32 | cup fill fraction 0..1 from the per-step `fill.fraction`; NaN = unknown |
| `task.lid_state` | int64 | -1 unknown, 0 absent, 1 staged (off the cup), 2 grasped, 3 aligned, 4 seated, 5 released, 6 verified_closed, 7 failed |
| `task.acting_arm` | int64 | -1 unknown, 0 none, 1 left, 2 right, 3 both |
| `privileged.lid_pose` | float32 (7) | lid xyz + wxyz from the per-step `lid.pose` (simulator truth, evaluation only); NaN = unknown |
| `aux.phase` | string | recorder phase name |
| `task` | string | natural-language instruction (meta.instruction) |

`timestamp` = `frame_index / fps` (LeRobot convention, used for video sync). Sidecars in `meta/`:
`crossbot_episodes.jsonl` (per episode: source dir, meta.json + manifest.json SHA-256, schema, robot, seed, split, task,
variant, instruction, expert, outcome, failure mode, labels, gate result, privileged field list, full scene record),
`crossbot_cameras.json` (K, sizes, T_color_depth and its source, depth conventions), `crossbot_export.json` (converter
version + commit, LeRobot version, variant, diagnostic flag, timings, parquet recompression).


### Task-state fields and the full-serving label (round 2)

The coffee task now fills an OPEN D00864 cup (empty / half / full fill variants, `cross-bot/state/cupAsset`) and the OTHER
arm then places and seats the lid (`datasetPlan.lidWorkflow`). Recorder contract, per step (all optional; the exporter
writes explicit unknown when a key is absent and never derives these values from the scene config, the spawn fill
variant in `meta.cup_asset`, the task name or any file/episode name):

```json
{"stage": "fill|lid_pick|lid_align|lid_seat|lid_release|lid_verify|...",
 "acting_arm": "left|right|both|none",
 "fill": {"fraction": 0.5, "volume_ml": 126.1, "source": "sim_payload_variant"},
 "lid": {"state": "staged|grasped|aligned|seated|released|verified_closed|failed", "pose": {"pos": [..], "quat": [w, x, y, z]}}}
```

Episode level, in `manifest.json` (written by the collector after the post-release check):
`"serving": {"lid_verified_after_release": true, "verification": {"method": "<name>", ...evidence}}`.
`full_serving_success` is 1 only when `manifest.success` is true AND `lid_verified_after_release` is true AND the method
is not one of `spawn_fit, visibility, teleport, scripted_attachment, rim_contact, weld, fixed_joint`; an explicit failure
or a non-verifying method gives 0; no record gives -1. `label.episode[0]` (`success`) is still read only from
`manifest.success`. The spawn configuration (`meta.cup_asset`, e.g. `lid_state: no_lid_in_scene`) is copied to the
provenance sidecar as `cup_asset_spawn_config`, explicitly not as per-frame state. For episodes whose meta declares
`requires_lid: true` or `task` = `make_coffee`/`serve_coffee`, the content gate additionally requires the four per-step
fields on every step and an explicit post-release verification record. Fill-only (uncapped) trials stay separate task
variants with `full_serving_success` 0/-1. The current coffee collector (laptop `coffee-flow`, local) records only
`phase` per step and the spawn `cup_asset` in meta, so today every per-frame task-state field exports as unknown.

**Depth storage.** LeRobot 0.7's depth *video* path quantizes to 12-bit log codes (lossy), so depth is stored as LeRobot
raw-depth images instead (uint16 TIFF, embedded in the data parquet). LeRobot writes that parquet with snappy (hard-coded);
`export()` then rewrites the data files with zstd level 9 row group by row group, keeping cell bytes, schema and the
Hugging Face features metadata (xArm 796 -> 391 MB, G1 241 -> 138 MB). Measured alternative encodings on 54 real depth
images: PNG-6 221/144 KB per image (G1/xArm), TIFF-deflate 217/152 KB, raw TIFF 795 KB; parquet zstd-9 on raw TIFF was
the smallest whole-file result (138 vs 147 MB for PNG-6) with no image re-encoding.

## 3. Loader QA on existing recordings (diagnostic, NOT dataset content)

Five existing episodes, all marked diagnostic (`label.episode[4] = 1`); they will not be uploaded:

| source | robot | frames | why diagnostic |
|---|---|---|---|
| coffee-flow `press_v1/press_button__one_cup__0000__a0` (laptop, copied) | xArm | 81 | `excluded_from_training` in its meta (coffee workstream reproduction) |
| datagen `pilot_v1/cup_place__handover_to_tray__0000__a1` (laptop, copied) | xArm | 105 | no target_source; stale renders at frames 0-1 (new gate check) |
| coffee-flow `flow_v3/cup_place__make_coffee__0001__a0` (laptop, copied) | xArm | 178 | excluded; failed to_spout (xy error 163 mm) |
| datagen `perception_validation_v3/cup_place__table_to_spout__0000__a0` (Spark copy) | xArm | 90 | evaluation only, excluded, 14 viewpoint gaps off the 15 Hz clock |
| g1-tray `perceived_place_dev22/g1_tray_place_after_s0` (Spark) | G1 | 328 | no instruction, target_source or split in meta |

Copies were scp'd read-only from the laptop and verified against their manifests (0 hash mismatches).

Results with the installed LeRobot 0.7.0 `LeRobotDataset` ([qa_*.json](assets/datasets/lerobot_diag/)):

| dataset | eps / frames | codebase | depth exact | RGB PSNR min / median | state, action, geometry max error | full DataLoader pass (4 spawn workers, bs 8) |
|---|---|---|---|---|---|---|
| xArm RGB | 4 / 454 @15 Hz | v3.0 | n/a | 16.6 / 42.5 dB | 0 / 0 / 6e-8 | 57 batches, 5.6 s |
| xArm RGB-D | 4 / 454 | v3.0 | **2724 / 2724** | 16.6 / 42.5 dB | 0 / 0 / 6e-8 | 57 batches, 7.0 s |
| G1 RGB | 1 / 328 @10 Hz | v3.0 | n/a | 39.4 / 39.5 dB | 0 / 0 / 6e-8 | 41 batches, 4.2 s |
| G1 RGB-D | 1 / 328 | v3.0 | **656 / 656** | 39.4 / 39.5 dB | 0 / 0 / 6e-8 | 41 batches, 4.9 s |

Timestamps equal `frame_index / fps` on every frame. ![loader check, xArm](assets/datasets/lerobot_diag/loader_check_xarm.png)

Findings from QA:
- **The only low-PSNR frame is a source problem, not a decoder bug**: handover a1 frame 0 decodes closest to its own
  source (19 dB) and not to the previous episode's last frame (8 dB); the source frames 0 and 1 are stale renders
  (mean |dRGB| 67.6 and 19.9, then 1-2). The gate now rejects such episodes (`stale render at start`). Both torchcodec and
  PyAV decode all 454 frames without error.
- **Iterating a dataset in the parent process and then forking DataLoader workers corrupts AV1 reads** (torchcodec 0.17:
  "Could not push packet to decoder") because cached decoders are shared. lerobot-train does not do this; the QA tool
  now runs the worker pass first with a fresh dataset and `multiprocessing_context="spawn"`.

## 4. Dataset-content gate (`gate_episode`, enforced by `--content`)

An episode enters a public repo only if: `validate_episode` has no errors; schema is crossbot-episode/v1; simulator time
is on the record_hz clock at every step (no gaps); a natural-language instruction exists; the manifest has a success label
and a frame count equal to the steps; `target_source` (perception | privileged), `split` are recorded; the episode is not
`excluded_from_training`; frames 0-2 show no stale-render jump. Results on today's episodes:
[gates.jsonl](assets/datasets/lerobot_diag/gates.jsonl), all five fail as expected.

Upstream gates that still decide whether collection may start (owned by other workstreams): station presses + one physical
cup flow reproduced (coffee), perception validation (perception), G1 whole-tray pose quality + small pick/carry/place pilot
(g1), and an inspected small pilot per task. Recorder fields the collectors must add for the gate to pass: G1 meta needs
`instruction`, `target_source`, `split`; datagen pilot meta needs `target_source`.

## 5. Measured sizes and projections

Per frame (all cameras), measured on the diagnostic exports:

| | xArm (3 cams) | G1 (1 cam) |
|---|---|---|
| raw crossbot-episode/v1 | 1699 KB | 675 KB |
| LeRobot RGB repo | 16.1 KB | 7.8 KB |
| LeRobot RGB-D repo | 877 KB | 427 KB |

Episode length measured so far: xArm press 81-88 frames, handover 105, partial make_coffee chain 163-181 (failed at
to_spout); G1 full approach-to-place 328. A complete make_coffee chain is not recorded yet, so xArm is projected at
150 and 300 frames per episode.

| projected (800 xArm / 400 G1) | xArm L=150 | xArm L=300 | G1 L=328 |
|---|---|---|---|
| RGB repo | 1.9 GB (2.4 MB/ep) | 3.9 GB (4.8 MB/ep) | (1.0 GB, no RGB repo planned) |
| RGB-D repo | 105 GB (132 MB/ep) | 210 GB (263 MB/ep) | 56 GB (140 MB/ep) |
| raw recordings | 204 GB | 408 GB | 89 GB |
| conversion, Spark, 1 process (RGB-D 8.1 fr/s incl. zstd; RGB 26.7 fr/s; G1 RGB-D 20.4 fr/s) | 4.1 h + 1.3 h | 8.2 h + 2.5 h | 1.8 h |

**Collection wall time** from existing logs: xArm laptop, one Isaac window, records 2.7-2.9 frames/s on presses
(84-88 frames in 28.8-30.3 s, press_v1 summary), 2.5-2.7 on make_coffee (163 frames / 64.8 s, 181 / 67.9 s), 1.6 on the
handover pilot; consecutive episodes in one job start about 30-35 s apart for 30 s episodes (directory timestamps), so
reset overhead is at most about 5 s. G1 on the Spark: 328 frames in 87.9 s (3.7 frames/s, sim RTF 0.37).
*Projected* (assuming the two laptop windows each keep the single-window rate, which is unmeasured, and 100 % yield;
divide by the real success rate): xArm 800 episodes = 7.2 h (L=150) to 13.9 h (L=300); G1 400 episodes = 10.3 h.

**Transfer and upload (measured 2026-11-12):**
- Laptop -> Spark over Tailscale: scp 2.1 MB/s; one ssh stream 2.69 MB/s; **four parallel streams 2.84 MB/s total**, so
  parallelism does not help (relay-limited). Read-only diagnosis (`tailscale netcheck/status`, no config changed): the
  laptop is on a home NAT (public 76.133.146.54, UDP ok, IPv6 yes, no port mapping, Tailscale 1.104.6); the Spark is on the
  campus network (130.65.254.15, `MappingVariesByDestIP: true` = hard NAT, no IPv6, no port mapping, Tailscale 1.102.2).
  With hard NAT on one side and no mapped port on the other, no direct path forms: the peer shows `CurAddr` empty,
  `Relay sfo`. Fix options (need the user / network owner, none executed): UPnP/NAT-PMP or a UDP 41641 forward on the
  laptop's router, a Tailscale peer relay on a well-connected node, the laptop on the campus LAN, or physical disk transfer.
- Compression does not rescue raw transfer: zstd-3/-9 on raw episode npz files gives ratio **1.00** (npz is already zlib).
  Converting first is the only lever over the relay: RGB-D 0.52 x raw, RGB 0.01 x raw.
- Generic uplinks (64 MB POST to speed.cloudflare.com): Spark 73-77 MB/s, laptop 10.8 MB/s. Hugging Face (Xet) upload
  throughput is **not measured** (no upload allowed); the uplink numbers are upper bounds, not HF rates.

| route, xArm RGB-D for 800 successes at L=600 (421 GB) | time at measured rate |
|---|---|
| raw laptop -> Spark over the relay (raw 815 GB at p=1) | 82 h at 2.75 MB/s |
| RGB-D shards laptop -> Spark over the relay | 42.5 h at 2.75 MB/s |
| RGB-D laptop -> Hub direct | >= 10.8 h (laptop uplink bound) |
| RGB-D Spark -> Hub | >= 1.6 h (Spark uplink bound) |

### Laptop-side conversion with bounded staging (implemented, QA'd on diagnostics)

`crossbot/datasets/staging.py` + `tools/datasets/stage.py`: `convert` (raw episodes SHA-256-verified against their
manifests, then one LeRobot shard per variant; refuses with `staging_full` if staging + estimate would exceed
`--budget-gb`), `pack` (tar split into fixed chunks + manifest with per-chunk, whole-tar and per-file SHA-256), `push`
(asks the receiver which chunks it already holds with the right hash, sends only missing/bad chunks as `.partial` +
verify + rename, then the receiver reassembles, verifies the tar hash and every extracted file and writes a receipt),
`prune` (deletes staged shard + chunks only when a receipt for the same tar hash exists) and `merge` (LeRobot
`aggregate_datasets` + sidecar re-indexing + zstd recompression). **Raw recordings are never deleted by these tools.**

Measured on the three laptop diagnostics (press_v1 one_cup, flow_v3, pilot_v1 handover a1; 364 frames, 626 MB raw), on
the laptop while both laptop Isaac slots were claimed (coffee, go2nav), LeRobot 0.7.0 / Windows / PyAV:
- budget check: `--budget-gb 0.1` refused before converting (estimate 376 MB);
- convert incl. raw verification: 123 s; RGB 6.2 MB in 44.3 s (8.2 frames/s), RGB-D 321.5 MB in 77.7 s (4.7 frames/s);
  both variants 3.0 frames/s. (Windows torchcodec cannot decode; LeRobot falls back to PyAV.)
- pack RGB-D: 10 x 32 MB chunks. Resume test: receiver pre-seeded with 2 valid chunks and 1 corrupt chunk -> push skipped
  2, re-sent the corrupt one, 254 MB in 106 s (2.4 MB/s), tar and all 13 extracted files hash-verified; a second push
  returned `already_received`. Then `prune` freed 655 MB of staging; raw episodes untouched (81/178/105 frames present).
- On the Spark: QA of the laptop-made shard: 3 episodes / 364 frames, depth **2184/2184 bit-exact**, state/action error
  0, sources located by manifest SHA-256 (not by name). Merge with a Spark-made shard (perception v3, 90 frames):
  4 / 454 frames, depth **2724/2724 exact**; `aggregate_datasets` rewrote data parquet with snappy (796 MB), recompressed
  to 391 MB; merge wall 40.6 s, **max RSS 7.6 GB for 0.8 GB of data** (large merges must be hierarchical in bounded batches;
  measure on the pilot).
- Laptop conversion (3.0 frames/s for both variants) is slower than two recording windows (about 5 frames/s) and shares
  the CPU with Isaac, so conversion runs between collection sessions or on the Spark.

### Disk high water, retention and collection time (projections, not measured on complete episodes)

No complete serving episode exists yet (fill + other-arm lid phase are new; failure rate unknown). Measured inputs:
xArm raw 1.70 MB/frame, RGB-D 0.877, RGB 0.016; laptop recording 2.5 frames/s per window (make_coffee partial runs),
reset about 5 s; G1 0.675 / 0.427 MB per frame, 3.7 frames/s. Projections use L = 450 / 600 / 900 frames (30 / 40 / 60 s
at 15 Hz) per attempt, success probability p per attempt, 800 successes, two laptop windows at the single-window rate
(concurrency slowdown unmeasured), every attempt recorded and kept (failures are labelled data, not deleted).

| xArm | p=0.9 | p=0.7 | p=0.5 | p=0.3 | p=0.1 |
|---|---|---|---|---|---|
| attempts | 889 | 1143 | 1600 | 2667 | 8000 |
| collection, 2 windows, L=450 / 600 / 900 | 23 / 30 / 45 h | 29 / 39 / 58 h | 41 / 54 / 81 h | 69 / 91 / 135 h | 206 / 272 / 406 h |
| raw, all attempts, L=450 / 600 / 900 | 0.68 / 0.91 / 1.36 TB | 0.87 / 1.16 / 1.75 TB | 1.22 / 1.63 / 2.45 TB | 2.0 / 2.7 / 4.1 TB | 6.1 / 8.2 / 12.2 TB |
| RGB+RGB-D exports, all attempts, L=600 | 476 GB | 612 GB | 857 GB | 1.43 TB | 4.3 TB |
| laptop conversion at 3.0 frames/s, L=600 | 49 h | 64 h | 89 h | 148 h | 444 h |

RGB+RGB-D exports of the 800 successes alone: 321 / 429 / 643 GB (L=450/600/900). G1 (one Spark job): 400 successes at
L=328/500/700 and p=0.9: 11.5 / 17 / 24 h, raw 98 / 150 / 210 GB; at p=0.5: 21 / 31 / 43 h, raw 177 / 270 / 378 GB;
RGB-D 56 / 85 / 120 GB.

High water by machine:
- **Laptop** (279.6 GB free at 05:08 PT, down from 303 GB): raw for every attempt + staging budget + one packed shard
  (about 2 x shard while packing). Even the best case (p=0.9, L=450) needs 0.68 TB of raw, so **the laptop cannot hold an
  800-success xArm collection under the current no-deletion rule**. It holds about 160 attempts at L=600 (163 GB raw at
  1.0 GB/attempt) plus a 60 GB staging budget.
- **Spark** (2.8 TB free): received shards + merged dataset (about 2 x export during a merge unless shards are pruned
  after a verified merge) + raw copies if raw is ever moved; the upload itself needs no extra copy.

Retention decisions needed from Dhruv before collection: (1) where raw xArm attempts live (an external drive of at least
1-2 TB, a fixed relay path to the Spark, or recording on a machine with space); (2) whether raw may be deleted after a
verified export (the published RGB is AV1, lossy, PSNR about 42 dB, so deleting raw loses lossless RGB); (3) whether
failed attempts are kept raw or only as LeRobot exports; (4) a per-session cap (for example 150 attempts) so a session can
never exceed free disk.

## 6. Licence and asset audit (public release)

| what appears in the data | source | licence | action |
|---|---|---|---|
| Coffee machine stand-in (D00154, compact espresso machine) | PalatialSim SimReady library @69a87329036c | CC-BY-4.0 (dataset card; package has no LICENSE file) | attribute |
| Mugs: nvidia `dishware_mug_coffee_a01` (red), PalatialSim D00160 (white; G1 cup visuals) | SimReady | CC-BY-4.0 | attribute |
| Tray D00951 (G1) | PalatialSim SimReady | CC-BY-4.0 | attribute |
| Table, cabinets etc. if the coffee-lab scene is used | nvidia / ForgeCAD SimReady | CC-BY-4.0 | attribute (envs/coffee_lab/ASSETS.md table) |
| xArm-7 + gripper | UFactory description via Isaac Sim asset library (assets/ufactory) | original licence; NOTICE.md says check before redistributing the USD | only rendered images + joint data are released, not the USD; record in card |
| Unitree G1 29-DoF + BrainCo Revo2 hands | unitree_ros g1_with_brainco_hand URDF | BSD-3-Clause | attribute |
| Rendering | NVIDIA Isaac Sim 6.0.x | Isaac Sim terms | name the simulator |
| xArm datagen objects, table textures (`grey_laminate`, ...) and lighting | procedural in crossbot/datagen (no external asset found by search) | n/a | **verify** before release |

Add for the new task: **To Go Cup (D00864) by Palatial Platforms, PalatialSim/palatial-nv-asset-library @69a87329036c,
CC-BY-4.0** (cup and lid are derived from the same scan: split and re-meshed by `tools/assets/d00864_derive.py`, which the
attribution must state as a modification). Attribution draft: [docs/datasets/ATTRIBUTION.md](datasets/ATTRIBUTION.md).
CC-BY-4.0 asset terms require attribution and a modification notice; they do not decide the dataset's own licence.
**The dataset licence is not chosen** (cards say `license: unknown`); it is Dhruv's decision. Nothing NC-licensed
(AgiBot, DexMimicGen) is used. Dataset card drafts: [docs/datasets/cards/](datasets/cards/).

## 7. Training prep (DGX Spark GB10, shared with vLLM 52 GB, SAM3 5.6 GB, cuRobo 1.5 GB)

aarch64 + CUDA: torch 2.15.0+cu130 sees the GB10; torchcodec 0.17+cu130 and PyAV wheels exist for aarch64; SVT-AV1 encode
works. Smokes ran on the xArm RGB diagnostic dataset under `systemd-run --user --scope -p MemoryMax=… -p MemorySwapMax=0`
after checking MemAvailable (35-47 GiB); no checkpoint saved, model discarded, all services untouched
([train_smoke_steps.txt](assets/datasets/lerobot_diag/train_smoke_steps.txt)).

| run | config | step time | samples/s | memory | result |
|---|---|---|---|---|---|
| SmolVLA bs 8, 40 steps | `lerobot/smolvla_base`, expert-only (default), 3 cams renamed camera1-3 | 0.34-0.57 s | 14-24 | torch 3.7 GB, process GPU 4.2 GiB, RSS 4.4 GB | ok, loss 0.96 -> 0.64 |
| SmolVLA bs 32, 30 steps | same | 1.15-1.70 s (steady about 1.3 s) | 19-28 | torch 10.7 GB, process GPU 11.8 GiB, RSS 6.0 GB; MemAvailable min 17.5 GiB | ok, loss 2.44 -> 0.55 |
| pi0.5 LoRA bs 2 | `lerobot/pi05_base`, bf16, gradient checkpointing, PEFT | - | - | model load: process GPU 9.3 GiB, RSS 19.3 GB | **blocked**: tokenizer `google/paligemma-3b-pt-224` is gated (401/403) |

```bash
lerobot-train --policy.path=lerobot/smolvla_base --policy.push_to_hub=false --policy.device=cuda \
  --dataset.repo_id=dhruv1672/crossbot-xarm-coffee-rgb --dataset.root=<local export> \
  --rename_map='{"observation.images.bird_eye": "observation.images.camera1", "observation.images.left_wrist": "observation.images.camera2", "observation.images.right_wrist": "observation.images.camera3"}' \
  --batch_size=32 --steps=20000 --num_workers=4 --save_freq=2000 --trackio.enable=false --seed=0
```
*Projected* SmolVLA fine-tune: 20k steps at bs 32 = 6.4-9.4 h (7.2 h at 1.3 s/step) on the shared GB10; that is about
640k samples, 2.7 epochs of 800 x 300 frames. bs 64 not measured (expect about 2x step time, about 20 GB).
G1 needs a SmolVLA config decision: state 51 and action 44 exceed `max_state_dim`/`max_action_dim` 32 of smolvla_base, so
either raise both to 64 (re-initialised state/action projections) or train on a documented subset; not smoke-tested.

pi0.5 options: (a) LeRobot `pi05` (PyTorch, reads our v3 data directly): needs Dhruv to accept the Gemma licence on
`google/paligemma-3b-pt-224` and a token with gated-repo read access; the current HF token (fine-grained, user
`dhruv1672`, write scope on the user namespace) gets 403. (b) openpi (JAX 0.5.3 CUDA on GB10, already installed at
`~/Dhruv/third_party/openpi`, assets from GCS): pins lerobot 0.1.0 (dataset v2.0), so it needs a v2.x export or a custom
data loader; not done.

### Round 2: what the first smoke trained on, and depth-aware baselines

**The PR #64 SmolVLA smoke was RGB-only**: it read the RGB repo export, and the policy's inputs were
`observation.images.camera1..3` (RGB) + `observation.state`. Storing depth does not make a policy train on it. Measured
in LeRobot 0.7.0: `make_policy` keeps the pretrained checkpoint's `input_features` when they are set (they are, for
`lerobot/smolvla_base`: camera1-3 + state), so fine-tuning on a dataset that also contains depth images trains on RGB
only and ignores the depth keys. Run S1 below shows this on a dataset that contains depth: the logged `input_features` are
camera1-3 + state.

Matched RGB vs RGB-D model-input spec (same episodes, splits by scene seed / held-out viewpoint, seed, steps, batch,
optimizer, image size 512 letterbox, no colour augmentation on depth; both arms set `--policy.input_features`
explicitly so the state width is the robot's real width):

| | RGB arm | RGB-D arm (baseline B1, "depth3") |
|---|---|---|
| images | 3 RGB (bird_eye, left_wrist, right_wrist), AV1-decoded float 0..1 | the same 3 RGB + 3 `depth3` images |
| depth source | - | `depth_aligned` (colour optical frame, pixel-aligned with RGB, intrinsics K_color), lossless uint16 mm |
| depth encoding | - | fixed `depth3-v1`: ch0 linear (d-0.15)/(2.5-0.15), ch1 inverse (1/d-1/2.5)/(1/0.15-1/2.5), ch2 valid mask; invalid -> 0; uint8 PNG, loader float 0..1; no per-image normalisation |
| state / action | `observation.state` (16), `action` (16) | identical |
| never inputs | `privileged.*`, `label.*`, `time.*`, `task.*` (labels), `camera.*` geometry, task-state fields | identical |

`depth3` is built by `export(variant="rgbd_input")` from the same raw episode as the published lossless RGB-D export
(training view, local only, 184 KB/frame for xArm). It is a baseline: the SigLIP encoder of SmolVLA was never trained on
depth, so B1 tests "depth as an extra image" only. Baseline B2 (planned, not implemented): metric pointmap per camera,
XYZ = depth_aligned x K_color^-1 rays, transformed to the robot base with the calibrated camera pose (sim: render-time
pose; real: hand-eye calibration + FK, never object ground truth), normalised by fixed workspace bounds, as 3 channels
or a small separate encoder (SeeR-style).

| smoke (diagnostic dataset, xArm 4 eps; bs 8, 20 steps, 28G scope) | inputs actually used (from the logged config) | step time | torch mem | process GPU |
|---|---|---|---|---|
| S1 RGB arm, dataset with depth3 present | camera1-3 + state | 0.341-0.354 s | 3.78 GB | 4.3 GiB |
| S2 RGB-D arm, `--policy.input_features` camera1-3 + depth1-3 + state(16) | 6 images + state | 0.80-0.89 s | 6.34 GB | 7.0 GiB |

The RGB-D arm costs about 2.4x step time at bs 8 (6 image token sets). Projected bs 32 20k steps: RGB arm about 7 h (round 1
measurement), RGB-D arm about 16 h (2.4x, not measured at bs 32).

### G1: capacity 64, all DOFs kept

`lerobot/smolvla_base` has `max_state_dim = max_action_dim = 32`; G1 state is 51 and action 44. Loading with
`--policy.max_state_dim=64 --policy.max_action_dim=64` fails with exactly four size mismatches: `model.state_proj.weight`
[960,32], `model.action_in_proj.weight` [720,32], `model.action_out_proj.weight` [32,720], `model.action_out_proj.bias` [32].
`tools/datasets/smolvla_widen.py` writes a local widened checkpoint (report in `widen_report.json`): those four tensors
become [960,64], [720,64], [64,720], [64]; the first 32 columns/rows are copied, new input columns are zero, new output
rows use PyTorch's default Linear init (seed 0), new bias 0; the other 496 tensors are unchanged. The copied slots carry
no joint semantics for G1 either, so in effect these projections are re-learned. Smoke S3 (G1 dev22 diagnostic, 1 camera,
bs 8, 20 steps): 0.146 s/step, torch 2.37 GB, GPU 2.8 GiB, loss 2.76 -> 1.39. Instantiation check: state into the model
(1, 51), predicted chunk (1, 50, 44), post-processed action (1, 44), so no DOF is truncated.

### pi0.5 tokenizer access (exact)

`lerobot/pi05_base`'s preprocessor loads the tokenizer from **`google/paligemma-3b-pt-224`**
(https://huggingface.co/google/paligemma-3b-pt-224): gated `manual`, licence `gemma` (Gemma Terms of Use,
https://ai.google.dev/gemma/terms, plus the Gemma Prohibited Use Policy), access via the page's "Acknowledge license"
button ("Requests are processed immediately"). Errors on `resolve/35e4f46.../tokenizer.json`: anonymous
`401 GatedRepo ... You must have access to it and be authenticated`; with the saved token (user `dhruv1672`, fine-grained
token "so-101") `403 GatedRepo ... you are not in the authorized list`. So Dhruv has not acknowledged the licence. After
acknowledging, the fine-grained token also needs "read access to contents of all public gated repos you can access"
(today its global scope is only discussion/post write), or a separate read token. No token contents were printed or
stored; no mirror or bypass was used.

## 8. Still open / blocked

- Bulk collection gates (other workstreams) and the recorder fields listed in section 4.
- Laptop -> Spark transfer via DERP relay (2.1 MB/s): fix before collection or convert/upload on the laptop.
- Hugging Face: token write scope verified by whoami only; upload, upload throughput and the large-public-dataset storage
  terms are untested.
- pi0.5: Dhruv acknowledges the Gemma licence on google/paligemma-3b-pt-224 and provides a token with gated read, or openpi v2 export.
- Dataset licence choice (not made), verification of procedural textures, final card wording.
- Retention/storage decisions for raw xArm attempts (section 5); Tailscale direct path.
- Collector: per-step `stage`, `acting_arm`, `fill`, `lid` and `manifest.serving` are not recorded yet.
- Concurrency slowdown of two laptop Isaac windows and real success rates (collection-time projections assume none).
