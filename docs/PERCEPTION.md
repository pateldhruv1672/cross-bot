# Perception: SAM 3 -> metric object observations -> memory

Owner: perception workstream. Code `crossbot/perception/`, tools `tools/perception/`, pins `configs/perception/`,
tests `tests/test_perception.py`. Status at the bottom; nothing here claims a live end-to-end loop.

## What is pinned

| Item | Pin |
|---|---|
| Code | [facebookresearch/sam3](https://github.com/facebookresearch/sam3) commit `f92a5efc4001ebfe9d050d43e61f6fb10e02d73c` (2026-11-10), editable checkout `~/Dhruv/third_party/sam3` |
| Weights | [facebook/sam3](https://huggingface.co/facebook/sam3) revision `3c879f39826c281e95690f02c7821c4de09afae7`, `sam3.pt` 3,450,062,241 B, sha256 `9999e234…8c9e`. Gated (manual approval); access was already granted to HF user `dhruv1672`. `facebook/sam3.1` exists (Object Multiplex) but is not used or evaluated here. |
| Licence | **SAM License** (Meta, last updated 2025-11-19), see `LICENSE` in the checkout. Not MIT, although the pyproject classifier says so. Applies to code and weights; check its terms before redistribution or commercial use. |
| Env | `~/Dhruv/envs/sam3`: uv venv, Python 3.12, `torch 2.10.0+cu130` / `torchvision 0.25.0+cu130` (download.pytorch.org cu130, aarch64). Exact versions `configs/perception/requirements-sam3.txt`; rebuild with `tools/perception/setup_sam3_env.sh`. Isolated from Isaac Sim and `.venv_crossbot`. |
| Token | saved `HF_TOKEN`, injected per command only (never written to disk or logs). |

**Blackwell (GB10, sm_121) compatibility, verified 2026-11-11:** the cu130 wheel ships sm_120 cubins + compute_120 PTX;
torch warns that 12.1 is above its maximum 12.0 but runs. Measured: image model load 36 s, 0.44-0.47 s per image with
3-4 text prompts (bf16 autocast, steady state; first call ~0.95 s), image encoder 0.26-0.33 s; video predictor 0.35-0.45 s
per frame per concept (848x480, 52-61 frames, CPU offload of frames/state); peak GPU allocation 6.3-6.8 GB.
No flash-attn-3 / cc_torch (optional upstream speedups, not installed).

## Pipeline

```
task text --concepts.py (vLLM Qwen via crossbot.vlm, or defaults)--> text concepts
RGB frames --SAM 3 video predictor (text prompt, propagate both ways)--> masks, scores, boxes, per-video track ids
          (or SAM 3 image model per frame: Sam3ImageSegmenter)
+ colour-aligned metric depth + intrinsics + T_map_optical AT CAPTURE TIME (sync.check_frame)
--geometry.measure_object--> visible-surface centroid, 3x3 covariance, extent, quality flags
--ObjectObservation (immutable, content-hashed)--> association (global entity ids, unresolved, moved, missing, merged)
--memory_contract--> memory_ingest.jsonl  |  --memory_bridge--> MemoryGraph.ingest_observation / ingest_view (Neo4j)
artifacts: overlay.png, mask_NN.png, cloud_NN.npz (map-frame xyz + rgb, metres)
```

* **Capture-time consistency.** `check_frame` rejects a frame whose pose stamp differs from the image stamp (>1 ms),
  whose depth is not registered to colour, whose intrinsics do not match the image, or whose transform is not rigid.
  `TransformBuffer` interpolates between bracketing samples (slerp) but never extrapolates or uses "latest".
  `RGBDPairer` pairs colour and aligned depth by stamp. Rejections are recorded, never silently skipped.
* **Geometry.** Erode the mask 2 px; keep depth inside the D435i range (0.195-6 m); split depth into layers at gaps
  > max(2 cm, 4 sigma_z) and keep the dominant (or, at a near tie, nearer) layer; MAD-trim; centroid in the map frame.
  Covariance = centroid standard error (x4 for correlated stereo noise) + D435i stereo noise sigma_z = z^2 * 0.08 px /
  (f_depth * 0.05 m) along the ray + pose sigma (`measurement_sigma_m`), plus a view-dependence term (0.5 * size along
  the ray, 0.25 * size across) because a visible-surface centroid moves with the viewpoint (`covariance_m2`).
  Extent = 2-98 percentile per map axis (a slight underestimate; `extent_lower_bound` when the mask touches the image
  border or depth is sparse). **The centroid is of the visible surface. It is not an object centre and not a grasp
  pose**: grasping a handle needs local geometry and collision checking, not a mask centroid.
* **Observations** (`types.ObjectObservation`, schema `crossbot-perception/observation-v1`): robot, sensor, stamp,
  clock, map frame, optical frame, concept, score, box, per-video track, centroid/covariance/extent with units, quality
  flags, `measured` (false for RGB-only or no valid depth: no point is emitted), refs (mask, overlay, image, depth),
  provenance (SAM 3 code + weights, crossbot commit, segmenter, pose source, recording, frame index, capture wall time).
* **Association** (`association.py`). Per-video SAM 3 track ids are evidence, never identities. Candidates of the same
  concept pass a 3-dof chi-square 99 % gate (both covariances) and an appearance check (HS+V histogram, Bhattacharyya
  >= 0.55). Two candidates within a 0.15 score margin -> `unresolved` (no entity id, candidates listed, never merged).
  Entity positions are fused within each sensor, then across sensors with a view-dependence floor, so 60 top-down frames
  cannot outvote 30 side views. Same-concept entities inside the gate that were never seen as two objects in one frame
  are merged (`merged` event, `merged_from`, `resolve()`). `missing` is declared only after 2 views in which the
  remembered position projected inside the image, in range, with the depth reaching it (`visibility.VISIBLE_CLEAR`) and
  no same-concept detection explaining it; occluded, out-of-view and no-depth views are not evidence of absence.
  `moved` needs the old place confirmed empty (or the same per-video track). Entities are stale after 120 s for queries.
  Observations in different map frames are never associated.
* **Self-body filter.** `PipelineConfig.self_body_concepts` (e.g. `robot hand`, `robot arm`): those detections and
  any detection mostly inside them are recorded but never become world entities.
* **Authored priors** (`envs/coffee_lab/maps/coffee_lab_semantic.json`) are never inputs and never emitted as
  observations. Simulator truth (rendered depth, object poses, layout) is read only by `tools/perception/eval_recorded.py`.

## Interfaces

* **memory-ingest-v1 JSONL** (`memory_contract.py`): `observation` / `entity` / `event` records; `point` =
  `{crs: cartesian-3d, frame, x, y, z}` metres; `validate()`. Published in Firebase
  `apps/xarm-bimanual/state/pilot/interfaces/perceptionMemory`.
* **memory_bridge.py** -> `crossbot/memory/spatial.py` (memory workstream): `ingest_frame_result(graph, frame, result,
  associator, T_map_frame=None, declared_identity=False, clock_offset_s=None)`. Refuses a non-`map` frame without an
  explicit stamped transform (`declared_identity=True` is for the simulator only: coffee-lab `world` == Nav2 `map`) and
  refuses sim-clock stamps without an explicit offset to unix time (recordings: capture wall - sim time per frame, which
  the adapters put into `provenance.frame_source.wall`). Sends `ViewObservation` negative evidence (camera pose, FOV,
  range, seen and occluded entities). `source` is always `perception`. Each observation carries
  `independent_std` = the per-view measurement noise (`measurement_sigma_m`, capped by the total sigma), so memory's
  per-sensor fusion (memory PR #28) treats the rest of the covariance as viewpoint bias shared within a stream.
  Perception merges (B is A) are forwarded once to `MemoryGraph.merge_entities(A, B, t)` (identity, pooled pose, B
  marked `merged`); a merge naming an entity memory has not seen yet stays pending in `state` and is retried.
* **entities.json** (`artifacts.entity_digest`, schema `crossbot-perception/entities-v1`), written by `run_recorded.py`
  and `replay.py`: final entities with `reliable` = at least 5 measured observations and not provisional/missing.
  Single-frame entities from image-edge detections stay in the file but are not reliable. Positions are visible-surface
  centroids, not object centres or approach/grasp poses.
* **Adapters** (read only): `iter_pilot_frames` (crossbot-pilot/v1 runs; head pose is the simulator torso-link pose at
  fetch time, `pose_source=pose_at_fetch_time`, with a pose sigma from the neighbouring pose change because the render
  can lag a frame), `iter_hal_frames` (crossbot/hal episodes; render-time pose), `adapters/ros_live.py` (live ROS 2:
  colour + aligned depth + camera_info per rig, tf2 lookup at the colour stamp, bounded queues, read only; rigs in
  `configs/perception/cameras.yaml`: G1 head D435i, Go2 front D435i, xArm left/right wrist and bird-eye D435i).

## Tools

```bash
cd ~/Dhruv/xarm_bimanual
# SAM 3 on a recording (GPU, ~6.5 GB; memory-gated wrappers in runs/perception/*.sh)
env -u PYTHONPATH ~/Dhruv/envs/sam3/bin/python tools/perception/run_recorded.py --source pilot \
    --path <run> --cams g1_head_d435i --stride 2 --concepts "mug,serving tray,person" --out runs/perception/<name>
# geometry/association again from the saved masks (CPU), optionally into a Neo4j test namespace
env -u PYTHONPATH .venv_crossbot/bin/python tools/perception/replay.py runs/perception/<name> --out runs/perception/<name>_r \
    --self-body "robot hand,robot arm" [--memory-ns test:perc --sim-world-is-map]
# evaluation against simulator references (never fed back)
env -u PYTHONPATH .venv_crossbot/bin/python tools/perception/eval_recorded.py runs/perception/<name>_r --kind g1head --src <run>
env -u PYTHONPATH .venv_crossbot/bin/python -m pytest -q tests/test_perception.py
```

Shared DGX Spark: start SAM 3 only with >= 12 GB MemAvailable and stop it below 4 GB (the run wrappers do this).

## Evidence screenshots

These are real overlays written by the perception runs. Each one shows the mask, the box, the label and score, the
measured map-frame centroid and its sigma. None of them was rendered for this document. Every source is an Isaac Sim
recording processed on the DGX Spark: none of this ran on a physical robot, and none of it is live.

![xArm red cube in three D435i views](assets/perception/xarm_demo_s5/three_cameras_red_cube.jpg)

**xArm red cube, seen by three D435i cameras.** Step 265 of episode `ep_20261111_174308_demo_pilot`. Run
`xarm_demo_s5`, association replay `xarm_demo_s5_r3` (perception commit 83ddeed), SAM 3 video tracker.
* The left wrist, bird-eye and right wrist cameras all detect the cube. Their measured centroids are about
  (−0.001…−0.002, 0.000, 0.95) m with sigma 20–23 mm, and all three resolve to the same global entity `0001`.
* Over the episode the xy error was median 2.6 mm (p90 23.7 mm).
* Limits: the reference is the authored block pose, and the block moves, so it is an upper bound.

![G1 head camera: own arms detected as person](assets/perception/pilot_v4_g1head/self_body_person_false_positive.jpg)

**G1 head D435i: the robot's own arms detected as "person".** Recording `pilot_20261111_v4_lidarfix`, run
`pilot_v4_g1head`.
* SAM 3 drew a "person" box around the robot's own hands and arms in every frame (103/103).
* With `self_body_concepts=("robot hand","robot arm")` (replay `pilot_v4_g1head_r`), every one of these detections is
  rejected and no world entity is created.
* The layout projection shows that no coffee objects or people ever enter this view, so the zero world detections are
  correct non-detections. They say nothing about recall.

![Go2 front D435i SAM 3 video tracking](assets/perception/pilot_v5_go2/sam3_video_person_chair_table.jpg)

**Go2 front D435i, SAM 3 video tracker on person, chair and table.** Recording `pilot_20261112_v5_go2cam`, frames 1,
41, 87 and 150. Run `pilot_v5_go2`, replay `pilot_v5_go2_r` (PR #32), ingested into Neo4j `test:pilot_v5`.
* Visible: chairs close by and far away, a table leg, and the legs and shoes of standing and seated people. The camera
  is 0.40 m high, so it sees people's lower bodies.
* All 4 layout people were found, 0.11–0.33 m from their authored seat or stand positions.
* Geometry vs rendered depth: median error 8 mm (person), 22 mm (chair), 19 mm (table).
* Limits: one reliable "person" at (5.12, 4.11) matches no one in the layout (likely a false positive). Centroids are
  visible surfaces, not seat or approach poses.

![Continuous service keyframes on a real-time replay](assets/perception/live_v5_sam3_pack/keyframes.jpg)

**Continuous perception service, real SAM 3 image model, recording played back in real time.** Session
`runs/perception/live/v5_sam3_pack` (PR #39). Each tile header shows the measured values for that keyframe: number of
detections, SAM 3 time and lag.
* 12 keyframes in 20.5 s with the 10-concept coffee_lab vocabulary.
* SAM 3 per keyframe: p50 0.94 s, p95 1.1 s. Maximum lag 1.6 s. 0 errors.
* Limits: this is a recording replay, not live ROS input and not a multi-lap exploration run.

![Scene cameras are RGB only](assets/perception/coffee_scene/rgb_only_scene_cameras.jpg)

**External scene cameras (RGB only, 640×360).** Run `coffee_scene`.
* People, a door handle, chairs and tables are detected, but every detection reads `not_measured` / `no depth`.
  RGB-only cameras never create metric memory poses.
* On the right, the G1 humanoid is mislabelled "quadruped robot": a known label error.

## VLM frontier scoring (Go2 exploration without a prior map)

`crossbot/perception/frontier_scoring.py` `FrontierScorer` gives the exploration executor (integration PR #38) a
semantic score for each frontier, based on what the Go2 camera actually saw. Perception does not extract frontiers,
pick goals or build maps. The navigation map is built online by SLAM, and the authored coffee_lab map is evaluation
ground truth only.

* **Input.** The Go2 agent's executor publishes `/go2/explore/frontiers` (`std_msgs/String` JSON):
  `{"stamp": <sim s>, "frame": "world", "frontiers": [{"key", "x", "y", "cells"}]}`.
* **Keyframes.** The live perception process stores recent keyframes, each with its world<-optical TF.
* **Matching a frontier to a view.** For each frontier it picks the newest keyframe that sees the frontier point
  (probed at 0.15 m above the floor, then 0.5 m; in front of the camera; within 8 m; inside the image). Keyframes
  older than 60 s on the sim clock are not used.
* **The VLM call.** It draws numbered markers on that keyframe and makes one bounded call per keyframe (at most 2) to
  Qwen3.5 on the Spark. The question: how likely is driving toward each marker to reveal the env pack's targets or
  unexplored space? It also asks whether the marker is blocked and how confident that is (`blocked_confidence`).
* **Output.** Published on `/go2/perception/frontier_scores` (`crossbot-perception/frontier-scores-v1`). Per frontier:
  `vlm` 0..1 or null, `blocked`, `blocked_confidence`, `source` (`vlm` | `no_view` | `timeout` | `error` | `budget`),
  `keyframe_stamp`, `age_s` and `reason`.
* **Clocks.** `stamp`, `request_stamp` and `age_s` are on the ROS/sim clock. Wall time is used only for the VLM
  timeout (default 8 s).
* **Reference combination** (`combine`):
  - a fresh VLM score multiplies the geometric score by `0.5 + vlm`;
  - a frontier is dropped only when `blocked` and `blocked_confidence >= 0.8`, never from the bool alone;
  - `no_view`, timeout, error or stale (> 10 s) frontiers keep the geometric score, so unseen frontiers are still
    explored.
* **Running it.** `tools/perception/live_ingest.py --source ros --frontier-scoring`. The executor owns the scheduling
  and should send one request per decision.

![Qwen frontier markers on Go2 frames](assets/perception/frontier_probe_v5/qwen_frontier_markers.jpg)

**Offline probe on real Go2 v5 keyframes.** These are NOT SLAM frontiers. Recording `pilot_20261112_v5_go2cam`,
frames 1, 60, 120 and 200, Qwen3.5-35B-A3B at Spark :8000, branch `perception/frontier-vlm`. The candidate points are
geometric probes 3 m away at −30°, 0° and +30° from the camera heading, 1.2 m ahead, and 3 m behind (no layout data
used).
* **Latency:** 5.6–6.2 s per call (512 px, 5 markers) on the shared Spark. That is above the first 4 s proposal, so
  the default timeout is 8 s.
* **Behind the camera:** always `no_view`.
* **Plausible calls:**
  - frame 1: marker 3 on the chair, table legs and a person's legs is blocked (0.8), and open floor scores 0.6–0.7;
  - frames 120/200: open floor ahead 0.7–0.9, marker 1 on a chair leg blocked 0.8.
* **Noise:**
  - marker 3 on a standing person's leg got `blocked_confidence` 0.6 in frame 120 but 0.3 in frame 200, for nearly
    the same image;
  - some reasons mention objects next to, not at, the marker.
* **Limits:**
  - whether VLM scoring makes exploration better than size/distance alone is unmeasured;
  - live frontiers, coverage over time, and Go2 exploration in physics all need the executor + Nav2 run (#8, #14);
  - VLM region labels (seating area, door) for the semantic layer are not implemented.

## Continuous ingestion (live service)

`crossbot/perception/live_service.py` `ContinuousPerception` runs for the whole mission, for example the Go2 exploring
while the xArm and G1 serve. It owns ingestion and identity only. Where the robot goes is the exploration
scheduler's job (integration workstream).

* **Input.** Latest-only per sensor: frames arriving while SAM 3 is busy replace the pending one (`dropped_superseded`).
* **Keyframes.** At most `max_rate_hz` (default 1 Hz), and only when the camera moved 0.25 m or turned 12 degrees, or
  3 s have passed (`revisit_s`, people move in front of a parked robot).
* **Per keyframe.** SAM 3 image model on the env pack's concept vocabulary (`envs/<pack>/pack.yaml` `concepts`), then
  the normal geometry and association, then `memory_bridge`. That means map frame from TF at the colour stamp, unix
  stamps, a `ViewObservation` as negative evidence, and people as the dynamic `person` type.
* **Memory refresh.** `graph.refresh_dynamic(now)` runs every second, so unseen people become `last_seen` with an age.
* **Health.** Unhealthy when:
  - nothing reached memory for `health_timeout_s` (6 s);
  - processing lags arrival by more than `max_lag_s` (3 s);
  - three consecutive failures put it in `degraded` (it keeps trying and recovers on success);
  - it is paused or stopped.
  The scheduler must treat unhealthy as "perception unavailable": pause exploration, and do not count areas driven
  through as seen.
* **Control.** `pause` / `resume` / `stop`. Paused frames are dropped, never queued.
* **Status** (`crossbot-perception/live-status-v1`): state, healthy, counters, lag, latency p50/p95, last error,
  per-concept counts, and people with status / age / position.

`tools/perception/live_ingest.py`:

* `--source ros` subscribes the rigs in `configs/perception/cameras.yaml`. It publishes `/perception/status`
  (std_msgs/String JSON, 1 Hz) and takes `/perception/control`. Simulator-time stamps need `--sim-epoch-unix`.
* `--source replay` plays a recording at its real rate through the same service. Memory stamps are re-based to the
  replay wall clock; the capture time stays in provenance. This is a service test, not live.
* Both write `status.json`, `keyframes.jsonl` and `control.json` under `--out`.
* The SAM 3 venv needs `neo4j` and `pydantic` (added to `requirements-sam3.txt`). ROS works by sourcing Jazzy before
  the venv python.

**Measured on the Go2 v5 recording played back in real time** (Spark, real SAM 3 image model, Neo4j test namespaces;
recorded data, not a live robot):

| Concepts | Keyframes in 20.5 s | SAM 3 per keyframe | Lag max | Errors |
|---|---|---|---|---|
| 10 (coffee_lab pack) | 12 | p50 0.94 s, p95 1.1 s | 1.6 s | 0 |
| person, chair, table | 12 | p50 0.60 s, p95 0.71 s | 1.2 s | 0 |

* All 4 layout people were found (0.12-0.36 m, visible legs). Guests the Go2 turned away from became `last_seen` with
  ages of 16-17 s.
* The (5.18, 4.02) "person" seen by the video tracker reappears with the image model (likely a false positive).
* Keyframe overlays: Mana Storage `crossbot/perception/live_v5_keyframes.jpg`.

**Not verified.** No robot publishes these topics yet, so there is no live run. There is no multi-lap exploration with
a moved customer and no other agent querying the results: that needs the integration scheduler + Nav2 in the pilot.

## Measured results (2026-11-11/12, DGX Spark GB10, recorded data only)

Runs under `~/Dhruv/xarm_bimanual/runs/perception/` (gitignored; overlays, masks, clouds, `memory_ingest.jsonl`,
`summary.json`, `eval.json` per run). Overlay sheet: Mana Storage `crossbot/perception/overlays_v1.jpg`.

**xArm bimanual demo episode** (`sim_bridge/datasets/raw/ep_20261111_174308_demo_pilot`, 3 D435i, every 5th of 301
frames, concepts red cube / table / robot gripper; run `xarm_demo_s5`, association replay `xarm_demo_s5_r3`):
* red cube tracked by the SAM 3 video predictor in 61/61 bird-eye, 35/61 right-wrist, 30/61 left-wrist frames (one
  local track per camera); "table" and "robot gripper" were never detected at threshold 0.5 (misses).
* 126 measured cube observations: xy error to the authored block pose median 2.6 mm (p90 23.7 mm; bird-eye 1.7 mm,
  wrists 9.5-10.6 mm); bird-eye visible-surface z 0.952-0.954 vs block top 0.951. The block is dynamic, so the
  authored pose is an upper-bound reference.
* identity: one global entity after cross-view fusion + merge, at (-0.0014, 0.0007, 0.924) vs authored centre
  (0, 0, 0.926), reported sigma 9.8 mm; 3/3 local tracks resolve to it; 1 observation left unresolved; 0 false
  missing / moved events. Before the fusion/merge fix (first run): 3 entities and 10 false "missing" events.
* SAM 3 video 0.37-0.45 s per frame per concept; image model 0.47 s per frame for 3 concepts; peak GPU 6.65 GB;
  geometry + association 15 ms per frame.

**Coffee lab, G1 head D435i** (`pilot_20261111_v3_lidar` every 4th frame and `pilot_20261111_v4_lidarfix` every 2nd):
* The standing G1 looks down at its own arms and the floor. Projecting the layout (eval only) shows no mug, tray,
  espresso machine, person or door ever enters the head camera's field of view in v4 (nearest 2.7-11 m away), so the
  zero detections for those concepts are correct non-detections, not measured recall.
* SAM 3 labelled the robot's own arms "person" in every frame (52/52 v3, 103/103 v4). With
  `self_body_concepts=("robot hand", "robot arm")` all of them are rejected; no world entity is created.
* Geometry check against the rendered depth (registered to colour, same mask): centroid difference median 0.8 mm
  (hands, 0.52 m range) and 0.2 mm (arms, 0.37 m); 99-100 % within 3 measurement sigma.
* Latency on v4 (11 concepts, contended Spark): image model 2.5 s per frame, video 0.33-0.95 s per frame per concept.

**Coffee lab, external scene cameras** (RGB only, 640x360; no depth so nothing is measured or associated):
person, door, door handle, chair, table, humanoid/quadruped robot detected; card reader, coffee cup and serving tray
never detected. Layout projection check (eval only): both people in the scene_go2 view inside a person box in 52/52
frames; main entrance 46/52, storage door 52/52 inside a door box. The G1 humanoid in scene_g1 was labelled
"quadruped robot" (wrong label).

**Coffee lab, Go2 front D435i** (`pilot_20261112_v5_go2cam`, 205 frames at 10 Hz, camera 0.40 m high, concepts
person / chair / table, all frames; SAM 3 run `pilot_v5_go2`, replay `pilot_v5_go2_r` into Neo4j `test:pilot_v5`):
* SAM 3 video tracking: person 205/205 frames with detections (5 tracks), chair 204 (10 tracks), table 167 (2 tracks);
  129 / 428 / 224 s per concept for 205 frames (0.6-2.1 s per frame per concept on a contended Spark).
* Geometry vs rendered depth (same masks): centroid difference median 7.9 mm person, 22 mm chair, 19 mm table
  (p90 35 / 56 / 38 mm); 87-95 % within 3 measurement sigma (sigma median 22-27 mm at 2-3.3 m).
* 15 reliable entities (>= 5 observations). Against the authored layout at the recording's commit (eval only,
  horizontal distance): all 4 people found (visitor_1 0.11 m, guest_2 0.20 m, guest_1 0.30 m, guest_3 0.33 m; the
  camera sees legs/knees, so the visible-surface centroid sits in front of the seat), both tables inside their table
  rectangles, 8 chairs 0.05-0.35 m from a seat, 1 "chair" is the red armchair by the sofa (0.80 m). One reliable
  "person" at (5.12, 4.11) matches no layout person (a small red vertical strip between far chairs; likely a false
  positive). 5 non-reliable single-frame entities came from detections cut by the image edge.
* Fixed here: SAM 3 re-attached a chair track id to another chair 6.1 m away after 4.6 s out of view, and two person
  tracks jumped 1.3-1.7 m in 0.1 s; the associator used to call these moves (4 false "moved" events, guest_2 merged into
  guest_1's position). Same-track continuity now counts only for gaps <= 0.5 s and speeds <= 1.5 m/s (beyond 3 sigma);
  otherwise it is a `track_jump` and the old place must be seen empty. After the fix: 0 moves, 3 track_jump events,
  guest_2 recovered. xArm replay unchanged (1 entity, xy median 2.6 mm).
* Memory (`test:pilot_v5`, persistent store, wipeable test namespace): 1373 observations + 205 views; 13 of 15
  reliable entities have the same pose and count in memory as in perception; for 2 chairs memory relocated the pose
  to a single later observation (n_obs 45 -> 1 and 264 -> 30; 0.39 m shift), reported to the memory workstream.

**Memory (Neo4j test store, `test:` namespace, wiped afterwards):** the xArm replay sent 126 observations + 183 view
records through `memory_bridge`; poses reload from Neo4j; perception merges arrive as `same_as` facts + aliases.
Found: memory's fusion shrinks the cube's sigma to 1.1 mm over 116 views (it treats repeated views as independent,
which the view-dependence term is not), and merged duplicates keep their own "missing" pose estimates until the memory
side can merge entities. The xArm cell `world` was declared as the test namespace's map; it is not the coffee-lab map.

## Not done / blockers

* No live loop: the ROS 2 adapter is unit-tested only; no robot publishes colour + aligned depth + camera_info + TF yet.
* No recorded robot view of the coffee objects (cups, tray, machine, door hardware, people) with depth: needs a
  recording where the G1 head (or Go2 D435i) looks at them. Scene cameras have no depth.
* Mask centroids are not grasp poses (handles need local geometry + collision checks).
* Cross-robot association needs one shared, published map frame per robot (localisation); different frames are refused.
* Memory-side (resolved in memory PR #28): entity merge API and correlated-view covariance handling; perception now
  uses both. Open: memory relocates two v5 chairs whose visible-surface centroid shifts 0.4 m with viewpoint.
* No robot has driven to a goal resolved from these entities (issue #10).


## Per-robot ownership (distributed architecture)

Contract: `apps/xarm-bimanual/state/distributedArchitecture` (user, 2026-11-12 02:00). Each robot runs its own agent. The only shared state is memory (objects, events, map) plus task handover notifications. Perception is **infrastructure**: it turns camera frames into observations and makes no decisions for any robot.

- **Observations are tagged by the robot that saw them.** Every record carries `robot_id`/`sensor_id`, and memory fuses per robot/sensor stream (`OBSERVED_BY`). A shared perception process may serve several rigs, but it never decides where a robot goes or which task it takes.
- **Frontier scoring belongs to the Go2's own agent.** `live_ingest --frontier-scoring --frontier-robot go2`:
  - answers `/go2/explore/frontiers` on `/go2/perception/frontier_scores`;
  - scores only with the Go2's **own** keyframes (`FrontierScoringConfig.robots`; frames from other robots are counted as `foreign_keyframes` and ignored);
  - tags its output with `robot_id`.

  The Go2 agent chooses the goal; the scores are advisory.
- **Health is per robot.** `/perception/status` has `robots.<id>.{healthy, keyframes, errors, last_ingest_age_s, lag_s, last_error}`. A robot's agent gates on its own entry, so a failing G1 stream does not pause Go2 exploration. Global pause and stop still apply to everyone.
- **Freshness is checked by the consumer.** G1 and xArm agents read shared observations from memory with their timestamps (`last_seen`, `age_s`) and reject stale ones themselves. Perception does not push tasks or goals to them.


## Manipulation-grade poses (`crossbot/perception/manip.py`, pose-v1)

Requirement: user 2026-11-12 02:18 ("why isn't our IK system utilizing the depth camera") and 02:21 (perception-driven IK as each robot's code-as-policy fallback). Perception owns **detection only**. Planning and execution belong to datagen and the fallback owner (cuRobo, ActuatorGate/Fence). Per robot: `ManipPerception(robot_id, segmenter)` accepts only that robot's own frames.

| Call | Returns |
|---|---|
| `detect(concept, frames, now)` | `[PoseObservation]` from SAM 3 masks + colour-aligned depth; stale frames (older than 0.5 s) rejected |
| `track(prev, frame)` | refit without segmentation (wrist rate during approach), or `None` when lost, which means re-detect |
| `collision(frames, exclude_spheres, exclude_masks)` | `collision-cloud-v1` voxels in the map frame (self spheres and the target object removed) |
| `camera_observations(frames)` | raw synced depth_m / K / pose (wxyz) for cuRobo's own volumetric mapper |

**pose-v1 record.** `validate_pose_record(rec)` is the shared contract; consumers refuse records that fail it.
- Required fields:
  - identity and timing: `obs_id`, robot/sensor, `frame`, `stamp_s` + `clock` (colour capture time);
  - provenance: `calibration_id`, `target_source=perceived`, `source_frames`, `quality`;
  - geometry: `T` (**T_frame_object**, right-handed), `cov6` (x y z rx ry rz; units m², m·rad, rad²);
  - `symmetry`, `orientation_measured[3]`, `grasp_frames`.
- Unmeasured rotation axes have variance π², and `T`'s rotation there is a canonical choice, not a measurement. The validator refuses an unmeasured axis with a small variance.
- `in_frame(T_base_world, "right_base")` re-expresses the pose and its covariance.
- Frame conventions:
  - colour optical frame: +Z forward, +Y down;
  - masks are colour-pixel bool (u = column, v = row);
  - depth is colour-aligned metres with colour K;
  - `T_map_optical` is at the colour stamp; RGB/depth or pose stamp mismatch over 20 ms is rejected.

| Estimator | Concepts | Pose and frames | Not measured |
|---|---|---|---|
| `cylinder_handle` | cup, mug | origin = visible rim centre on the axis (z up, x toward the handle); radius from an outline-circle fit; `rim_top`, `side` frames | yaw when the handle is not seen; hidden bottom (height is a lower bound) |
| `planar_box` | tray, mat | top-rectangle centre, normal, long axis, length/width; `rim_+x` / `rim_-x` short-edge frames | 180° symmetric about the normal |
| `planar_disc` | handover marker | boundary-circle centre and plane normal | in-plane yaw |
| `surface_point` | button, spout, handle | robust centroid, outward normal toward the camera; `press` along −normal | roll about the normal (all world rotations marked unknown when the normal is not vertical) |

Covariance = bootstrap spread of the fit + a per-view depth-bias floor along the viewing ray + camera pose sigma.

**Status.** Tests: `tests/test_perception_manip.py`, on a synthetic ray-cast D435i scene with fixture masks standing in for SAM 3 (mug with and without a handle, tray, disc, frame change, collision exclusion, tracking during a descent, per-robot service, shared contract).

Not measured yet:
- accuracy with real SAM 3 masks on Isaac recordings (mm/deg vs ground truth, `tools/perception/eval_manip.py`);
- the wrist-camera rate actually achieved;
- button and spout accuracy on the face-mounted station;
- any grasp or press success.

Grasp frames are geometric candidates, not feasible or verified hand poses.


## Final coffee station validation (v3, 2026-11-12)

Real SAM 3 masks and recorded colour-aligned D435i depth, K and capture-time optical transforms go into pose-v1. This runs on **all three cameras** of the datagen `perception_validation_v3` capture: 90 frames, 15 stationary viewpoint bursts, final station `d7bac6d`. Evidence and provenance are in [docs/assets/perception/v3](assets/perception/v3/README.md), produced by `tools/perception/eval_validation_v3.py`.

**Protocol (what is and is not perception):**
- **Label-free selection.** Per family, the output is the highest-scoring SAM 3 mask that yields a geometric pose. Buttons are instances: each accepted mask is scored against its nearest cap.
- **Eval-only labels.** Privileged sim truth is used only for scoring and for a label-assisted stage diagnosis (`no_mask` / `mask_misses_label` / `top_mask_not_on_label` / `geometry_rejected` / `pose_error`). Labels never feed selection, and layout targets are never substituted.
- **Visibility truth.** Labelled surface samples are checked for depth consistency against the recorded depth.
  - **Negatives:** `out_of_view`, `occluded`, and `occluded_near`. `occluded_near` means depth is invalid although the target is beyond min-Z, so an occluder sits inside min-Z.
  - **Ambiguous, excluded from rates:** `partial`, `cut_by_border`, and `below_min_range`.
  - The **portafilter-occluded spout outlet is a labelled negative**.
- **Calibration.** Coverage is averaged per VIEWPOINT group, where a group is a camera-pose cluster and burst frames share their group's fold. Folds:
  - leave-one-viewpoint-out;
  - leave-one-range-out;
  - pooled across families.
  - A covariance multiplier α ≥ 1 is fit on the training folds only.
- **Handover vocabulary.** It was chosen by a leave-one-viewpoint-out prompt study. The legacy prompts `octagon marker` and `beige marker` returned no mask at all for the beige marker.

**Results** (single sim episode; errors vs eval-only labels; σ is the estimator's 1σ):

| Target | Detection on visible (viewpoints) | 3D error | Within 2σ, held-out viewpoints | Accepted on negatives |
|---|---|---|---|---|
| cup rim (`cylinder_handle`) | 33/42 = 0.79 (3) | **Left wrist** 0.35 m / 0.50 m: 12/12, p50 2.1 / 2.9 mm. **Bird-eye** ~0.9 m: 21/30 (SAM 3 `no_mask` near the arm), p50 5.6 mm, z +5 mm | 1.00 (α = 1; σ ≈ 2 mm, normalised error p50 0.92) | 0/204 |
| buttons, 6 caps (`surface_point`) | 143/143 = 1.00 (4) | p50 1.0, p90 2.7, max 10.4 mm; 96.5 % ≤ 5 mm | 0.96 (α = 1; conservative, normalised error p50 0.30) | 1/1477, plus **49 extra false button instances in 25 frames** (portafilter knob, drip tray; 38–283 mm off) |
| handover marker (`planar_disc`, prompt `beige circle`) | 84/84 = 1.00 (5); prompt study held-out 5/5 viewpoints | Wrist p50 2.0–2.7 mm; bird-eye 4.0 mm; z +2 to +4 mm (marker thickness) | 0.97 (α = 1) | 0/162 |
| tray top (`planar_box`, xy scored) | 99/102 = 0.97 (4) | xy p50: wrist 0.7–1.5 mm, bird-eye 2.1 mm (p90 4.3); yaw ≤ 0.6°; z −7 to −10 mm (label = rim top, measured surface = tray floor) | 1.00 (α = 1). Close wrist view is cut by the border: flagged, σ inflated to 130–190 mm | 0/102 |
| spout outlet (`surface_point`) | **no visible instance in the capture** | n/a | n/a | **73/270**: 72 from prompt `coffee outlet` (mask = machine body or unrelated objects, error p50 70 mm, extent ~136 mm); 1 from `coffee spout` |
| button panel (coarse) | 24/24 | ~7 mm, almost all in x: median error (−6.4, +1.7, +0.1) mm. The label is the cap-tip row centre (x = −0.5799); the panel mask centroid lies on the panel face (x = −0.5859), ~6 mm behind. This is a label-definition offset, not noise | **Undercovers: raw joint 0.042 (x-axis 0.042, y 0.92, z 0.96)**. The 0.667 is only after fitting α ≈ 1.45 on the other folds, and still below 0.95. Not a manipulation target | 0/246 |

SAM 3 server time is 0.78 s per image p50 (0.80 s p95) for the 12-prompt set, about 1.3 Hz. It is not wrist-rate; wrist-rate refresh must come from `track()`.

**Bug found and fixed.** The bug was in `est_planar_disc` / `est_planar_box`: the downward RANSAC normal was flipped without flipping `d`. On real masks this put the handover marker about 1.80 m below the table with a correct xy. A regression test now forces a downward normal.

**Is it good enough to drive manipulation?** Only partly. This is one simulated episode, and every family has just 3–5 independent viewpoints.
- **Cup:** yes, from wrist views at 0.35–0.50 m (≤ 3.2 mm against a provisional ±9 mm gripper margin).
  - At 0.22 m the rim is inside the D435i min-Z (0.195 m), so that view is `below_min_range`. The pose from interior depth still lands within 4–5.6 mm, but the rim itself is not measured.
  - Bird-eye recall is only 0.70.
- **Handover marker and tray:** yes for placement (max 6.5 mm handover, 5.3 mm tray).
  - Close wrist views of the tray are truncated and correctly flagged.
- **Buttons:** not ready. Cap positions are accurate enough to press (provisional ±5 mm), but label-free *identity* is unsolved. Extra `button` instances appear on the portafilter knob and drip tray, so choosing "one_cup" needs panel-relative ordering and rejection of those extras. Without that a press target is not safe.
- **Spout outlet:** not ready, and NOT measured. The capture has no view in which the outlet is visible:
  - 0.50 m and 0.35 m: the outlet is occluded by the portafilter handle.
  - 0.22 m: the handle is inside min-Z.
  - Meanwhile the pipeline accepts confident false spout poses, so cup-under-spout placement cannot be perception-driven yet.
- **Covariance:** α = 1 on every held-out fold, with ≥ 0.96 joint coverage for cup, buttons, handover and tray. Buttons and tray are about 2–3× conservative. With only 3–5 viewpoint groups per family, this calibration is weak evidence.

**Missing views and next steps:**
- Spout outlet:
  - Add supplemental **below/oblique** views from below the outlet height (~1.08 m), looking up or sideways past the handle, at a standoff ≥ 0.25 m (min-Z).
  - Add a **side view** with the handle out of line.
  - Add a concept size bound and outlet-geometry check, so a machine-body mask is rejected rather than accepted.
- Cup:
  - **Oblique/side** views, since the capture only has top-down views.
  - Views **in the gripper** and **under the spout** for placement verification.
  - A right-wrist view.
- More than one handover and tray view per wrist. A second bird-eye pose; the bird-eye is a single static viewpoint and cannot see the machine front.
- A second capture with a different seed and layout, to give the calibration more than 3–5 groups.
- Button-instance identity: order by panel geometry, and reject instances off the panel plane.


### Correction package (local, not pushed): fail-closed targets, button identity, calibration strength

**Status.** This is still **not manipulation readiness**. All numbers below are **old-mug evidence**, from the v3 capture of the procedural mug. They do not transfer to the user-selected D00864 cup or its fill and lid states, which need fresh validation. Motion and `track()` remain unproven.

**1. Fail-closed outlet rejection** (`crossbot/perception/target_gate.py`).
- A spout or button pose is refused unless measured image and depth evidence supports it. The checks:
  - valid-depth fraction;
  - mask cut by the image border;
  - boundary occluded by nearer depth, or by invalid depth from an occluder inside min-Z;
  - concept-size extent bound;
  - upward-facing surface (outlets open downward);
  - σ bound.
- Bounds have a physical rationale (an outlet is ≤ 45 mm; a cap is ≤ the 25.6 mm pitch), and no layout or privileged input is used. **But the thresholds were introduced after the 73/270 result and evaluated on the same capture, so they are in-sample.** They must not be re-tuned on these negatives, and the 0/270 below is not independent validation. The 4–45 mm outlet band has not been checked against the station's outlet geometry.
- **This is an evidence-quality gate, not outlet identity.** Any small, well-measured, unoccluded, sideways- or downward-facing patch that SAM 3 calls "spout" passes, for example a knob or a handle end seen from the side; a test documents this. `faces_up` decided only 1 of the 73 refusals.
- Re-evaluation of the same SAM 3 masks: **accepted spout poses on negatives went from 73/270 to 0/270.**
  - Refusal reasons over the 73 formerly accepted candidates: extent 72, image border 68, occluded boundary 45, invalid depth 41, faces up 1.
- The capture contains **no visible outlet**, so whether the gate accepts a TRUE outlet is shown only on synthetic geometry (downward outlet seen from below: accepted). The supplemental capture must test this.

**2. Button instance identity** (`crossbot/perception/panel.py`).
- **Geometric slot ids** (`slot_0`…`slot_5`, left→right with viewer-right = up × outward normal) are assigned only to one horizontal, collinear row with the panel pitch: exactly six slots, one instance per slot. **Semantic command names are never emitted for an unverified model** (see the round-2 changes below).
- Anything else refuses: `incomplete_row`, `duplicate_slot`, `extra_inline_instance`, `ambiguous_row`, `no_row`, `non_contiguous_row`. The top-confidence button is never selected.
- The panel model comes from the station asset and is marked `verified=False`. There is no label or icon reading, so identity is only as good as that model.
- The row, pitch and gate tolerances were introduced after the first v3 result and evaluated on this same capture, so **these results are in-sample, not held-out**. The "correct" column compares slot order with the eval labels. Both come from the same station asset, so it is **circular**: it shows geometric consistency, not real-machine semantics. Results:

| Viewpoint (left wrist) | Frames | Slots identified, order matches asset labels (circular) | Mismatch | Refused |
|---|---|---|---|---|
| panel 0.50 m (#3) | 6 | 6 | 0 | 0 |
| panel 0.35 m (#4) | 6 | 6 | 0 | 0 |
| panel 0.22 m (#5) | 6 | 2 | 0 | 4 `incomplete_row`: one real cap 3.9 mm off-row at the frame edge |
| panel 0.50 m (#6) | 6 | 6 | 0 | 0 |
| spout 0.50 m, buttons at the image edge (#7) | 6 | 0 | 0 | 6 (`no_row` / `incomplete_row` / `non_contiguous_row`) |

- Instance level, across all frames: 193 instances with a pose, 144 real and 49 false.
  - False instances: 37 refused by the gate (extent and occlusion), 12 rejected as off-row or unidentified, **0 given a slot**.
  - Real instances: 0 refused by the gate, 120 given a slot. No semantic names were emitted, and 0 press targets were actionable.
  - Every instance is kept in `records.jsonl.gz` (`fam=button_instance`).
- Positional accuracy (nearest-label association, NOT identity) is unchanged: 143/143, p50 1.0 mm.

**3. Review of the plane-sign fix and the calibration.**
- **Plane-sign fix.** `fit_plane` has two consumers, the disc and box estimators, and both now flip `(n, d)` together. The bootstrap reuses the same estimator. `est_surface_point` flips only its normal and does not use `d`. No other branch carries a copy of the bug (grep over `~/Dhruv/wt`). The fix depends on no labels; it was only *found* by the evaluation.
- **Calibration.**
  - Every training fold fits α = 1, so the "held-out" coverage equals the raw coverage. The held-out test therefore adds no information beyond showing that no inflation was needed.
  - Restricting calibration to TPs (error ≤ gate) could hide errors. Recomputed over **all accepted poses on visible targets**, coverage is identical (cup 1.00, handover 0.97, tray 1.00): there were no wrong-location accepts on visible targets.
  - With 3–5 independent viewpoint groups per family, calibration is labelled **weak** (`strength` field). It must not be called strong.
- **Protocol changes made after seeing v3 results** (disclosed):
  - **Visibility truth:** rim-only cup samples, the visible/(visible + occluded) fraction, and the `occluded_near` and `below_min_range` classes.
  - **Scoring:** handover is scored in xyz, tray in xy.
  - **Prompt:** the handover prompt was chosen by the leave-one-viewpoint-out study; the full-data choice was the same.
  - **Gate and identity tolerances:** set after inspecting the failures, from a physical rationale, without sweeping. They are still in-sample on this capture.
  - These changes affect classes and denominators, not the estimator. Held-out confirmation needs the new capture.

**4. Supplemental capture: plan only** ([supplemental_capture_plan.json](assets/perception/v3/supplemental_capture_plan.json)). No Isaac job has been launched: `laptop_isaac_1` is held by coffee and `laptop_isaac_2` by go2nav.
- **Phase A, outlet:** 17 left-wrist viewpoints with explicit `T_world_optical`.
  - The camera sits in front of the machine and below the outlet (z 0.96–1.06 m; outlet at 1.077 m), looking up past the portafilter handle at azimuth ±35° and ±55°, ranges 0.28 and 0.35 m. One straight-in view is an expected negative.
  - Before recording, each pose is checked for cuRobo IK and collision, plus a privileged visibility pre-check. Infeasible or occluded poses are logged, never substituted, and the handle is never removed.
- **Phase B, D00864:** blocked on coffee's integration. It covers empty, half and full fills with a separate lid:
  - side views (0.30 / 0.45 m, 4 azimuths) and oblique views;
  - first right-wrist cup views;
  - in-gripper views from the other arm's wrist;
  - under-spout views;
  - lid views.
- **Size:** about 414 frames (~0.7 GB), evaluation only.
- **Readiness bar:** ≥ 10 viewpoint groups per family.
- The bird-eye stand is unchanged pending the user's decision.

Evidence: [assets/perception/v3/gate](assets/perception/v3/gate) contains `results.json`, `records.jsonl.gz`, and overlays. Its provenance records `repo_head` `056f5c2` (round 2, code clean). It was re-evaluated from the cached SAM 3 masks: no re-segmentation and no threshold change.

Tests:
- `tests/test_perception_target_gate.py`: synthetic gate and identity cases, plus a real-data regression on 3 v3 frames with real SAM 3 masks (`tests/fixtures/perception_v3_regression.npz`).
- Full-suite evidence for the final local commit: the log is outside the repo, so the SHA stays exact. Path and counts are in the workstream status and the final report.

### Round 2 after independent review (local, not pushed)

The review (`/workspace/crossbot/reviews/perception_22aa750_pr61_92fbe98.md`) cleared this as **fail-closed evaluation tooling only, not manipulation readiness**. Changes:
- **Unverified model → no semantic press target.**
  - `identify_buttons` returns `status=slots_identified` with geometric `slots`. `semantic` (command names) is filled only for a `PanelModel` with `verified=True` *and* non-empty `verification` evidence. `MAGNIFICA_PANEL` is unverified, so `semantic=()` and `semantic_status=unverified_model`.
  - `press_target(command, identity, observations, model)` is the only command→press-pose API. It refuses when:
    - `PRESS_READINESS_ENABLED=False`, the module default (reason `press_readiness_off_pending_held_out_true_visible_capture`);
    - the model is unverified (`panel_model_unverified`);
    - the identity did not come from that verified model (`semantic_identity_not_verified`);
    - the command is unknown (`unknown_or_ambiguous_command`).
  - `request_press(…, execute)` calls `execute` only for an actionable decision.
  - Zero-actuation tests cover: unverified model with readiness off or on, a verified flag without evidence, mismatched identity, and real v3 frames (all six commands, 0 calls). Only a verified model with readiness patched on reaches `execute`, and exactly once; this shows the API is not a constant refusal.
- **Outlet readiness stays OFF.** `target_gate.TARGET_READINESS = {"outlet": False, "button": False}`. `actionable_target()` refuses every gated observation until a held-out capture with true-visible targets passes. The small-sideways-patch ambiguity is documented in code and tested.
- **The evaluator sends every command through `press_target`** on each frame and counts actionable decisions: 0. The slot-order check is reported as `…_CIRCULAR`.
- **Panel coverage.** See the corrected table row. The 0.042 is the raw joint (and x-axis) fraction within 2σ for the coarse panel family. It comes from a ~6 mm label-definition offset (panel face vs. cap-tip row) against σ ≈ 2 mm. Panel 2σ coverage is not high.
- **No re-tuning.** No threshold changed in this round, and no result here is independent validation. That requires the Phase A/B capture, which is not started: both laptop slots are busy, and the Spark slot is held by g1.


### Phase A: held-out outlet capture (2026-11-12 06:10, local, not pushed)

**Capture.** One bounded visible Isaac run on the laptop. The slot `laptop_isaac_1` was claimed only after confirming it was free, and released at 06:14 when the run exited.
- **Code:** the shared datagen worktree (`c1f6561` plus its existing uncommitted state, unchanged since v3) was run read-only. My wrapper `outlet_capture.py` lives outside the worktree and patches only the expert function in memory. sha256 values for `collect.py`, the wrapper, the patch, the plan and the worktree status are in `capture_provenance.json`.
- **Scene:** the same scene and seed as v3, with the old mug on the table and no D00864 cup. The outlet label is a privileged, eval-only point (the station `spout` feature).
- **Transfer:** 30 files, sha256-verified on the Spark. All 26 manifest entries match.

**Viewpoints reached: 4 of the 17 planned.** Infeasible poses were logged and not substituted.

| Viewpoint | cuRobo plan | Reached camera pose | Outlet by depth consistency |
|---|---|---|---|
| r 0.28, e −10°, az +35 (roll π) | ok | 1.4 mm / 0.23° | visible (6/6 frames) |
| r 0.28, e −10°, az +55 (roll π/2) | ok | 1.3 mm / 0.24° | visible 2, partial 4 |
| r 0.28, e −10°, az −35 (roll π) | ok | 9.3 mm / 1.2° | visible (6/6) |
| r 0.28, e −10°, az −55 | **infeasible** | n/a | n/a |
| r 0.28, e −20°, az +35 | planned, **not reached** | **537 mm / 76° off**: the arm did not follow the plan, possibly geometry missing from the planner world (unverified) | out of view (recorded as is) |
| remaining 12 (r 0.35 all; e −20 at r 0.28; straight-in) | **infeasible** | n/a | n/a |

- **Infeasible results after the failed reach are confounded.** All 12 failed in about 0.11 s, right after the arm ended 537 mm off its goal. They are probably caused by an invalid start state rather than true infeasibility. The harness does not return home between viewpoints, so these need a re-run with a home reset and a start-state collision check (not done: the slot is released for coffee).
- **What the views show** (overlays and `overlays_sheet.jpg`):
  - From below and in front, the portafilter basket with its handle, the steam wand, and the small silver spout tips. The outlet label sits at the spout tips, which are visible.
  - The az +55 view also shows the button panel from below and the drip-tray grille.
  - The failed reach looks at the wall, with the other arm's gripper and the tray edge in view.

**Gate evaluation (frozen thresholds).** The evaluator ran at `ebb3be4`, whose code is byte-identical to `056f5c2` (`git diff 056f5c2 -- crossbot tools tests` is empty). No threshold or prompt changed. SAM 3 used the same 12 + 7 prompt sets.
- **True-visible outlet acceptance within 10 mm: 0/13 frames, 0/3 viewpoints.** This is a SAM 3 detection failure, not a gate refusal of a correct mask:
  - 5 frames: no spout mask at all;
  - 8 frames: the only `coffee outlet` mask covers the whole machine front (extent about 0.30 × 0.26 m). The gate refused it (`extent_too_large`, `cut_by_image_border`, `occluded_boundary`). Ungated, it would have been accepted 8 times as a wrong-location target;
  - `coffee spout` never fired.
- **Negatives: 0/54 accepted gated.** These are right-wrist and bird-eye frames where the outlet is out of view; ungated, 18 would have been accepted. The 5 partially occluded frames had no accepts.
- **Readiness bar not met** (≥ 80 % of visible views accepted within 10 mm, 0 negatives). Outlet readiness stays OFF.
- **The gate's behaviour on a correct outlet mask remains untested**, because SAM 3 produced none.
- **Buttons, incidental.** Of 26 real button instances seen from below, the gate refused 18 (mostly `occluded_boundary`). No false instance got a slot, and 0 press targets were actionable.

**Next, not run:**
1. Re-run Phase A with a return to home between viewpoints and a start-state collision check, to separate real infeasibility from harness state. The planned r 0.35 and e −20° views may need a different approach.
2. Fix the outlet detector itself, through a prompt or part-level segmentation (e.g. "portafilter spout"). Any prompt change must be chosen on training viewpoints and validated on a new held-out capture, not on this one.
3. Phase B waits for coffee's D00864 work.

Evidence: [assets/perception/phaseA](assets/perception/phaseA) contains `results.json` (provenance `repo_head ebb3be4`, clean), `records.jsonl.gz`, overlays and sheet, `capture_viewpoints.json`, `capture_provenance.json`, and capture and asset sha256 sums. Raw capture: Spark `~/Dhruv/data/perception_phaseA/outlet_phaseA_v1` and laptop `C:/Users/Dhruv/robotics/perception_capture/runs/outlet_phaseA_v1` (evaluation only, excluded from training).


### Outlet v2: capture fix, detector candidates, pre-registration (local, offline; capture NOT run)

**1. Capture routine** (`crossbot/perception/capture_protocol.py` plus `tests/test_perception_capture_protocol.py`, 7 tests). Each viewpoint runs these steps in order and ends with exactly one outcome:
1. **Return home.** The arm moves home by a planned motion. If that can't be planned, a logged, unrecorded simulator reset is used instead (sim only).
2. **Start-state check.** The arm's collision spheres are checked against the physical (unpadded) world boxes and the other arm.
   - Penetration beyond 2 mm gives `bad_start_state`, and no plan is attempted.
   - Intrusion only into the planner padding is flagged. A planning failure after it is reported as `confounded_by_start_padding`.
3. **Plan.** Only roll variants about the optical axis are allowed. Failure gives `infeasible_by_plan`.
4. **Execute, then reach check.** The measured camera pose is compared with the requested one (≤ 20 mm, optical axis ≤ 3°), and the measured joints with the plan (≤ 0.05 rad). Failure gives `tracking_failure`, and **the view is not recorded**. The test replays the Phase A 537 mm miss.
5. **Record** a 6-frame burst.

The simulator harness (`docs/assets/perception/outlet_v2/harness/`) wires this protocol to the read-only datagen collector. It has compile checks only; no Isaac run has been done with it yet.

**2. Outlet detector candidates** (`crossbot/perception/outlet.py`, 4 tests). All inputs are deployable: RGB, depth, the measured camera pose, and SAM 3. No candidate or constant was chosen on Phase A frames.
- `C0_base`: the v3 prompts.
- `C1_prompts`: spout-specific prompts.
- `C2_roi_crop`: crop the top-scoring "portafilter" region, upscale it, run SAM 3 spout prompts on the crop, and map the masks back.
- `C3_roi_tip`: the lowest compact depth cluster of the portafilter mask, using gravity from the measured camera pose.

**Selection tool:** `tools/perception/eval_outlet_candidates.py` (4 tests). `select_on_train` reads only training rows. `meets_bar` applies the pre-registered bar. The tool refuses an episode whose `capture_plan` is not the pre-registered one, so it cannot be run on Phase A.

**3. Pre-registration** (`docs/assets/perception/outlet_v2/prereg.json`, committed before any capture). It fixes:
- **Viewpoints:** 33 in total, with disjoint azimuths. Training: −45/−15/+15/+45/+60°. Held-out: −30/+30/+52°, plus one straight-in expected negative. Each is taken at ranges 0.26/0.30 m and elevations −6°/−12°, which differ from Phase A.
- **Candidates and gate grid:** the four candidates above, and the frozen gate plus one variant with a 60 mm extent ceiling.
- **Selection rule:** chosen on training views only, with zero training negatives and zero wrong-location accepts allowed.
- **Readiness bar, unchanged:** ≥ 80 % of visible held-out frames accepted within 10 mm, zero accepted negatives and zero wrong-location accepts, with at least 3 visible held-out viewpoints. `TARGET_READINESS['outlet']` stays False in code regardless of the result.

**Status:** the capture has not run. When this was written, `laptop_isaac_1` was held by coffee for its lid trials and is not preempted.


### Outlet v2 pre-registration audit, revision 2 (offline, before any capture)

- **Finding:** revision 1 cannot meet the canonical readiness bar.
  - It had 13 held-out viewpoints: 12 that could show the outlet, plus 1 expected negative. Even with every pose reached and visible, that is at most 12 groups.
  - Phase A reached only 3 of 4 views from a good start state, so ≥ 10 visible independent held-out groups was not achievable with margin.
  - The "≥ 3 visible held-out viewpoints" floor in revision 1 was **not** a stricter substitute for the canonical ≥ 10 viewpoint groups per family. It has been withdrawn.
- **Revision 2** (`prereg.json`, sha256 `a480f2c9…`; it supersedes revision 1's sha, which it records):
  - **48 viewpoints** at ranges 0.26/0.31 m and elevations −4°/−12°.
    - 24 training at azimuths −45/−15/+10/+30/+45/+60°.
    - 24 held-out at −30/−5/+20/+37/+52/+67°.
  - **Independence** is defined on *measured* left-wrist camera poses: two views are the same group only if their positions are within 30 mm **and** their optical axes within 5°.
    - The 24 planned held-out poses are 24 independent groups. The closest planned held-out/training pair is 31 mm and 6.8° apart.
    - A held-out view whose measured pose falls within the threshold of any training pose is excluded from the count.
- **Decision order** (`eval_outlet_candidates.verdict`, tested):
  1. No training selection → not ready.
  2. Any held-out negative or wrong-location accept → not ready.
  3. **Fewer than 10 independent visible held-out groups → inconclusive (not ready), whatever the frame-level rate.**
  4. Held-out frame rate within 10 mm below 0.8 → not ready.
  5. Otherwise the bar is met. That is evidence only: the readiness flag stays off.
- **Training-only selection.** Candidate choice and gate width (frozen vs. 60 mm) use training views only. `select_on_train` receives training cells only, and a test shows the selection does not change when held-out values change. The evaluator also refuses any frame whose viewpoint id or set is not in the pre-registration.
- **Harness provenance.** Every planned-home failure (status and joint error) and every simulator reset is logged per viewpoint as `home_attempt` and `harness_reset`.
  - Resets are tagged `evaluation_only=true` and `deployment_recovery_evidence=false`. They are evaluation-only capture actions, not deployment recovery evidence.
  - A reset that does not restore home gives `home_failed`.
  - Tracking failures are not recorded, and the capture summary lists them in `excluded_tracking_failure`.
- **Status:** no Isaac was polled or launched. The capture waits for the coordinator to resume it after coffee releases `laptop_isaac_1`; `laptop_isaac_2` is not used (Go2 live8).


### Outlet v2 capture run 1 (2026-11-12 06:36–07:27): stopped under GPU memory exhaustion; held-out NOT scored

- **Slot:** `laptop_isaac_1` was rechecked (empty), claimed at 06:36 and released at 07:27 after I stopped my own process tree (`taskkill /T` on my `python.bat`/`kit.exe` only).
- **Why it stopped.** A second Isaac instance started on the 16 GB laptop GPU at 07:08. It was Go2's live8 run, in its own slot. From then on my capture process logged continuous renderer `ERROR_OUT_OF_DEVICE_MEMORY` and allocation failures: 346 errors by 07:17, and one earlier cluster at 06:37 during startup.
  - Recording slowed to about 5.6 min per viewpoint.
  - A held-out frame inspected only for render integrity showed denoiser artifacts.
  - Continuing would have held the slot for about 2 h while producing compromised held-out frames.
- **Recorded before the stop:** 130 steps.
  - Training: 20 of 24 viewpoints recorded. Three at az −45° were `infeasible_by_plan`. One, `r31_e-4_az+60`, was not recorded; its outcome line was truncated in the log.
  - Held-out: 2 bursts, `r26_e-4_az-30` (6 frames) and `r26_e-12_az-30` (4 frames, cut mid-burst).
  - The per-viewpoint JSON record was lost with the kill. Outcomes survive only as 700-character log lines (`outlet_v2_r2.out.log`).
- **Integrity rule** (`tools/perception/capture_integrity.py`, committed before any SAM 3 call or scoring on this capture). It is label-free and uses only the capture's own logs and timestamps.
  - A burst is void if it has fewer than 6 frames, or if a renderer GPU-memory error falls within its wall-clock window ± 2 s.
  - Void bursts are excluded from both selection and held-out scoring.
- **Held-out: not scored.** Under the committed rule, `r26_e-12_az-30` is void (incomplete). `r26_e-4_az-30` passes: no error was logged in its window, since the error stream stopped at 07:17.
  - Before any scoring I decided not to score run 1's held-out at all: one group can never reach ≥ 10 (inconclusive by construction), and the run was stopped.
  - Run 1 is therefore used for training-only selection. The held-out evaluation stays unscored for a clean held-out capture.
  - Correction: an earlier draft of this note called both held-out bursts compromised. Only the 4-frame burst is void.
  - Frames 126 and 131 (void burst) were viewed for render integrity only.
- **Harness defect seen:** almost every planned return home ended `home_tracking_failed` (joint error 0.6–3.8 rad) and was followed by an evaluation-only reset. The likely cause is that the home plan targets the home TCP *pose*, and cuRobo reaches it in a different IK branch, so the joint-space check fails. Resets are logged per viewpoint and are not deployment recovery evidence. No change was made in this run.


**Run 1 training-only selection** (`docs/assets/perception/outlet_v2/run1/`, evaluator at `27daf63`, code clean)
- **Integrity screen:** 17 of 20 recorded training viewpoints are valid. Void: `r26_e-4_az-15` (startup error cluster at 06:37) and both az +60 bursts after 07:08.
- **SAM 3:** 306 images (valid training frames × 3 cameras) were segmented serially on the shared :18741 server, which was not restarted. Held-out frames were neither segmented nor scored.
- **Training frames:** 34 left-wrist frames have the outlet visible (9 viewpoints), 67 are ambiguous (partial), and 205 are negatives across all cameras.

| Config (candidate \| gate) | Visible accepted ≤ 10 mm | Wrong location | Negatives accepted |
|---|---|---|---|
| C0_base \| frozen / ext60 | 0/34 | 0 | 0/205 |
| C1_prompts \| frozen | 0/34 | 4 | 0/205 |
| C1_prompts \| ext60 | 0/34 | 5 | 0/205 |
| C2_roi_crop \| both | 0/34 | 0 | 0/205 |
| C3_roi_tip \| both | 0/34 | 0 | 0/205 |

- **Selection:** none qualifies. The pre-registered verdict is **`not_ready_no_candidate_selected_on_train`**, so no held-out capture is needed to decide this candidate set, and none was scored.
- **Why** (diagnosis on training frames only):
  - SAM 3 returned **no `portafilter` mask on any of the 34 visible frames**, so C2 and C3 never produced a candidate.
  - C1 detections were mostly `spout` (27) and `metal nozzle` (17) masks. The gate refused them as too large, or they were wrong-location accepts 88–174 mm from the outlet (probably the steam wand; not verified visually).
  - C0 behaved as in Phase A.
- **Outlet readiness stays OFF.**
- **Next candidates need a new pre-registration revision** and a training-plus-held-out capture with an exclusive GPU. Examples: a portafilter ROI from a different prompt or from geometry such as the brew-group region below the machine head; a spout-tip step on that ROI.


### Outlet v3 package (offline; capture NOT run)

**1. Home move in joint space.** `capture_protocol.joint_path`, `path_report` and `same_branch` (tests).
- The arm goes home by a straight joint-space path to the fixed HOME joint vector, with every waypoint collision-checked against the physical boxes and the other arm. It never uses a gripper-pose goal, so it ends in the same IK branch by construction.
- A pose-equivalent configuration in a different branch is *not* accepted as home (tested).
- If the path collides or tracking fails, the viewpoint gets the logged, evaluation-only reset.
- Harness: `docs/assets/perception/outlet_v3/harness/` (`outlet_patch_v3.py`, `outlet_capture_v3.py`).

**2. New candidates, developed on run-1 TRAINING frames only.** These are the 17 valid training viewpoints. The run-1 held-out bursts were not touched.
- **Steam-wand hypothesis: confirmed visually.** C1's `spout` masks lie on the steam wand's bent tube, and `metal nozzle` on the wand. Those are the 88–174 mm wrong-location accepts.
- **Training prompt study** (15 prompts):
  - SAM 3 never returns a portafilter, basket or group-head mask.
  - `black handle` / `handle` are found on all 34 visible frames. They also hit the steam-wand knob.
  - `steam wand` fires on only 3 of 34 frames, so a prompt-based wand rejection would be unreliable.
- **Handle crop:** upscaling a crop around the handle masks and prompting `metal tip` segments the **two spout tips separately**, about 19–20 mm apart. Each tip sits about 10 mm from the outlet point, and no single tip is within 10 mm.
- **New candidates:**
  - `C6_handle_crop`: the `metal tip` masks from the handle crop.
  - `C7_handle_crop_tip`: C6 reduced to its lowest compact depth cluster.
  - `C8_twin_tip`: a pair of tips 12–30 mm apart horizontally and within 6 mm in height; the outlet is their midpoint. It refuses when there is no pair or when pairs are ambiguous. The pairing itself rejects the steam wand.
  - `C9_twin_tip_zoff`: C8 with a gravity-frame offset of −6.1 mm, fitted on training.
- **In-sample development numbers (not validation):**
  - Twin midpoint: 31/34 visible training frames within 10 mm (5.4–8.1 mm), 0 wrong-location accepts, 0/205 negatives, with the occluded-boundary check off.
  - With the frozen gate, every twin mask is refused (`occluded_boundary`). That is why the gate grid now includes `occl050` and `occl_off`, to be chosen on training only.

**3. Pre-registration revision 3** (`docs/assets/perception/outlet_v3/prereg.json`):
- **Viewpoints:** 51 in total, 18 training and 33 held-out. They are greedy fresh poses around the region where run-1 saw the outlet, plus negative views.
- **Independence:** every r3 pose is independent (30 mm and 5°) of every prior Phase A and r2 planned pose, and of each other. The 33 held-out poses are 33 planned independent groups.
- **Candidates:** C0–C3 and C6–C9.
- **Gate grid:** frozen, ext60, occl050 and occl_off.
- **Selection:** candidate and gate variant are chosen on the new capture's training views only.
- **Bar, unchanged:** ≥ 10 independent visible held-out groups, ≥ 80 % within 10 mm, and 0 negative or wrong-location accepts. Fewer groups means inconclusive.
- **Outlet readiness stays OFF.**

**4. Capture placement.**
- `spark_isaac` is **not equivalent**. The Spark `datagen-pipeline` (`d8c655b`) differs from the laptop capture tree (`c1f6561` plus its uncommitted state): 43 files differ, 74 are Spark-only and 545 are laptop-only, including the simready station assets (`spark_vs_laptop_datagen.json`).
- So the capture needs the laptop GPU exclusively, with both laptop slots free, and is never preempted. The integrity rule screens it before scoring.


### Outlet v3 run 1 (2026-11-12 08:50–10:00): held-out verdict `not_ready_false_accepts_on_heldout`

**Capture**
- **GPU and slot checks before launch:** the slot registry was empty, no `kit.exe` was running, and the GPU used 14 MiB.
- **Exclusive GPU:** I claimed both `laptop_isaac_1` and `laptop_isaac_2` at 08:50 (the second only as an exclusive hold) and released both at 10:00 when the run exited.
- **Same scene as before:** `datagen-pipeline` `c1f6561` plus its uncommitted state, with `collect.py` unchanged.
- **Shared planner, used unchanged:** `:18733` was neither restarted nor modified. It is `crossbot.datagen.curobo_service`, started 02:24 from Spark `datagen-pipeline` `d8c655b`; `curobo_service.py` sha256 `0212426d…` matches the laptop copy, and PAD is 5 mm.
  - It **lacks** the coffee planner fixes (attach frame, 16-slot sphere cap, held-object waypoint collision, other-arm spheres).
  - This capture carries **no held object**, so those limitations do not apply. Its results say nothing about held-object planning.
- **Harness:** v3 at `f1e85e6`, prereg r3 sha `2e118506…`, with the joint-space home move. The capture recorded 288 frames, and all 290 manifest files verified on the Spark.

**Viewpoint outcomes** (`capture_viewpoints.json`)

| Outcome | Count |
|---|---|
| Recorded | 48 of 51 |
| `infeasible_by_plan` | 2 (`he_r290_e-20_az+28`, `he_r310_e-17_az+22`) |
| `tracking_failure` (excluded, not recorded) | 1 (`he_r330_e-8_az+40`) |
| Joint-space home failed, then evaluation-only reset (logged) | 18 |

**Render integrity**
- Only my Isaac process and an unrelated `ChatGPT.exe` were on the GPU. Even so, the renderer logged 1,500 GPU-memory errors in bursts (08:55, 09:05–06, 09:22–23, 09:30–31, …).
- The committed label-free rule voided 3 training and 4 held-out bursts. That left 15 training and 26 held-out viewpoints valid.

**Training-only selection** (results frozen in commit `316fe9b` before any held-out frame was segmented)
- The selected config is `C8_twin_tip|occl_off`.
- On training: 56/63 visible frames within 10 mm, 0 wrong-location accepts, 0/180 negatives, 14 visible viewpoints.
- C9 tied it; the pre-registered rule breaks ties toward the earlier, simpler candidate.

**Held-out result** (verdict computed at `316fe9b`, no tuning)

| Bar item | Required | Result |
|---|---|---|
| Visible frames within 10 mm | ≥ 80 % | **50/58 = 86.2 %** (errors 5.0–8.1 mm) |
| Independent visible groups | ≥ 10 | **17**; none too close to training views |
| Wrong-location accepts | 0 | **0** |
| Negatives accepted | 0 | **2 of 316** → **not ready** |

- **The two accepted negatives** are frames 96 (`he_r290_e1_az+38`) and 185 (`he_r290_e4_az+18`).
  - The visibility check labels both `occluded`, while their burst neighbours are `partial`.
  - The accepted poses are 8.3 mm and 6.1 mm from the outlet point.
  - Visual inspection (`negative_accepts_overlay.jpg`) shows both spout tips clearly visible, with the outlet point a few mm below them in free air.
  - So this is probably a limitation of the eval-only visibility check at near-horizontal elevations (+1° and +4°), not a wrong detection.
- **This diagnosis does not change the result.** The pre-registered rule counts them as negatives, and nothing has been relabelled, re-scored or re-run.
- **Fixing it would need a new pre-registration** of the visibility definition (for example, judge visibility on the spout-tip surfaces rather than the free-air point) and a fresh held-out capture.

**Not established by this run**
- Behaviour on the D00864 cup scene and on hardware.
- Wrist-rate tracking.
- Calibrated σ for the twin estimate (not assessed).
- Any held-object planning.

**Readiness stays OFF.**


### Outlet v4 package (offline; no Isaac): visibility revision, render-OOM diagnosis, σ calibration plan

**1. Visibility definition, revision 4** (`tools/perception/outlet_visibility.py`, eval-only)
- **Disclosure:** this revision was **motivated by the two outlet-v3 run-1 held-out negatives** (frames 96 and 185). Run 1 is therefore **not evidence** for it, and it was not re-scored under v4.
- **Geometry.** The scored outlet point is the portafilter bbox centre at the mesh bottom. It sits in free air between the two spout tips. From the D00154 mesh (`tip_geometry.json`, generated from `D00154.usd` sha `24636a64…` with the station scale), the tips sit ±9.0 mm laterally and 0–10 mm above that point. Depth agreement at a free-air point is decided by unrelated surfaces, so v4 tests the two **tip surfaces** instead.
- **Rule.**
  - A tip is visible when ≥ 3 of its 42 surface samples agree with the recorded depth within 5 mm.
  - `visible` needs both tips visible and the outlet point in the image.
  - `partial` (one tip, or too few agreeing samples) is ambiguous.
  - `out_of_view`, `occluded` and `occluded_near` are negatives, as before.
  - The scored point and the 10 mm criterion are unchanged.
- **Training-only check** (`visibility_v3_vs_v4_training.json`):

  | Training set | v3 → v4 |
  |---|---|
  | outlet-v3 run 1 | partial→visible 27, visible→visible 63, out_of_view unchanged 180 |
  | outlet-v2 run 1 | partial→visible 67, occluded_near→visible 1, visible 34, out_of_view 204 |

  - Four disagreement frames, overlaid (`training_tip_visibility_examples.png`), show both tips unobstructed with agreeing samples on their outlines.
  - The categories are identical at 3, 5 and 10 mm tolerance.
  - v4 labels **more** frames visible, so every added frame is a miss unless the detector finds it. It does not make the bar easier.

**2. Render OOM with a single Isaac** (`oom_diagnosis.json`, `oom_bursts_v3run1.json`)
- **What the logs show:**
  - The run used a non-headless 1280×720 viewport and a 1440×900 window, with multi-GPU enabled (the Intel iGPU is listed).
  - There were 9 DLSS render products: 3 rigs × color/depth/right at 848×480. DLSS warned that 424×240 is below its minimum input.
  - VRAM polls went 5.7 → 12.3 GB.
  - 2,933 errors fell in 7 bursts, mostly `DLSS-D Positional`. They recur every 134–164 s and end just before the next viewpoint's first frame.
- **Proposal for the next capture** (pre-registered): headless, `disable_viewport_updates`, `multi_gpu=False`, with DLSS and the cameras unchanged so the images match the training data.
  - Pre-launch check: `vram_precheck.py` requires no other `kit.exe`, ≥ 14,000 MB free, and no other GPU app above 512 MB.
  - A 5 s VRAM sampler records memory for the whole run.
  - The integrity rule stays as is.

**3. σ calibration plan for the twin-tip estimate**
- The midpoint covariance is (C_tipA + C_tipB)/4, from the per-tip surface-point estimates.
- α is fitted on **training** viewpoint groups only, with leave-one-group-out inside training. Held-out 2σ joint coverage is then checked at that α.
- Status is `calibrated` if coverage ≥ 0.90 on ≥ 10 held-out groups. It is reported separately from readiness.
- **Development numbers (outlet-v3 run-1 training, v4 visibility):**
  - C8: 76/90 visible frames within 10 mm, errors 4.8–8.0 mm. Its z-axis raw coverage is **0.0** (α 3.3) because of a +6 mm z bias.
  - C9 (−6.1 mm z offset fitted on v2 training): 76/90, errors 2.5–3.7 mm, α 1.0, coverage 1.0.
- r4 therefore **freezes `C9_twin_tip_zoff|occl_off`**. This departs from r3's tie-break, which favoured C8. The choice used training data only; run-1 held-out C9 rows were not consulted.

**4. Pre-registration revision 4** (`docs/assets/perception/outlet_v4/prereg.json`)
- **Viewpoints:** 12 training and 34 held-out, 34 planned independent groups, r ≥ 0.26 m.
  - All are independent (30 mm and 5°) of 226 prior poses: the planned Phase A, r1, r2 and r3 poses, plus the measured poses from the v3 capture, Phase A, v2 run 1 and v3 run 1.
- **Unchanged:** the readiness bar, the integrity rule, and the training/held-out disjointness.
- **Harness:** `docs/assets/perception/outlet_v4/harness/`.
- **Not run:** the capture needs the coordinator's go-ahead.


### Outlet v4 run 1 (2026-11-12 11:35–11:58 PT, pre-registration r4): verdict `not_ready_rate_below_bar`

**Capture**
- **Pre-launch checks:** the slot registry was empty, no `kit.exe` was running, and the GPU showed 14 MiB used and 15,990 MiB free.
- **VRAM precheck passed** (`precheck.json`). The only other GPU app listed is `ChatGPT.exe`, whose VRAM is not reported.
- **Exclusive GPU:** I claimed both laptop slots at 11:35 and released both at 11:58.
- **Scene:** laptop `datagen-pipeline` `c1f6561` plus its existing uncommitted changes (`collect.py` `f46418be`). No held object.
- **Planner:** the shared `:18733` (pid 221179, started 02:24) was left untouched.
- **Harness and settings:** wrapper sha `9aca1198…`, prereg file sha `7435f3c9…` (identical to the repo copy at `9c09e94`).
  - Render settings were headless, with viewport updates disabled and multi-GPU off.
  - DLSS, the cameras and the resolution were unchanged.

**Viewpoints** (`capture_viewpoints.json`)

| Outcome | Count |
|---|---|
| Recorded | 42 of 46 (252 frames; all 254 files verified on the Spark) |
| `infeasible_by_plan` | 3 |
| `tracking_failure` (excluded, not recorded) | 1 |
| Joint-space home failed, then evaluation-only reset (logged) | 22 |

**VRAM** (`vram.csv`, sampled every 5 s; `vram_analysis.json`)
- The baseline is about 3.0–3.4 GB, with **transient spikes to 15.9 GB** (82 MB free). Errors begin 98 s into the run, with 3,422 error lines in total.
- Headless mode removed the steady viewport cost. It did **not** remove the spikes, so the earlier "steady growth" hypothesis is wrong: the memory comes back between spikes.
- The source of the spikes is still unknown. A next diagnosis needs per-render-product isolation, which is not done here.

**Integrity:** the committed label-free rule voided 4 training and 8 held-out bursts, leaving **7 training and 23 held-out** viewpoints valid.

**Evaluation fix before scoring:** the first evaluation call crashed because prereg r4 has no `selection_rule` key. It wrote only an unread `records.jsonl`, which was deleted. The fix is commit `72baf82` (code only, no analysis change), and the verdict was computed at `72baf82` on a clean tree.

**Held-out result** (frozen `C9_twin_tip_zoff|occl_off`, v4 tip-surface visibility, no tuning or retries)

| Bar item | Required | Result |
|---|---|---|
| Independent visible groups | ≥ 10 | **20**, none too close to training views |
| Visible frames within 10 mm | ≥ 80 % | **73/120 = 60.8 %** → **not ready** |
| Wrong-location accepts | 0 | **0** |
| Negatives accepted | 0 | **0 of 277** |

- All 73 accepted frames are within **2.4–4.4 mm**. Training gave 34/42 (81 %).
- **Misses (diagnosis only):** 41 of the 47 missed frames had no twin pair at all, and 6 were refused for insufficient valid depth.
  - The misses cluster at **frontal views (az 0–4°: 0/18)** and at the **closest standoff (0.26 m: 4/24)**.
  - The training views in r4 covered az 20–48° only, so frontal views were never represented in training.
- **σ calibration:** α = 1.0 fitted on 7 training groups (weak). Held-out joint 2σ coverage is 1.0 on 15 groups, status `calibrated`. This is reported separately and is not part of the bar.
- **What it does not show:** D00864, hardware, wrist-rate tracking. Readiness stays OFF.
