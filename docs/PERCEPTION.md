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
  range, seen and occluded entities). `source` is always `perception`. The integration glue
  `crossbot/pilot/perception_to_memory.py` consumes the same JSONL records.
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

## Measured results (2026-11-11, DGX Spark GB10, recorded data only)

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
* Memory-side: entity merge API and correlated-view covariance handling (reported to the memory workstream).
