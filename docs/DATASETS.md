# Datasets: crossbot-episode/v1 -> LeRobot v3 -> Hugging Face -> training

Status 2026-11-12 (branch `dataset/lerobot-export`, workstream `dataset`). **Pipeline prepared and measured on existing
diagnostic recordings only. No bulk collection, no upload, no training run has happened.** Every number below comes from
the files in [`docs/assets/datasets/lerobot_diag/`](assets/datasets/lerobot_diag/) unless it is marked *assumed* or
*projected*.

Target repos (public, approved by Dhruv, currently empty, verified via the Hub API 2026-11-12):
`dhruv1672/crossbot-xarm-coffee-rgb`, `dhruv1672/crossbot-xarm-coffee-rgbd` (one xArm recording exported twice, 800
episodes) and `dhruv1672/crossbot-g1-tray-delivery-rgbd` (G1, 400 episodes).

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
| `label.episode` | int64 (6) | `[success, scripted_expert, held_out, privileged_targets, diagnostic, excluded_from_training]`, -1 = unknown |
| `aux.phase` | string | recorder phase name |
| `task` | string | natural-language instruction (meta.instruction) |

`timestamp` = `frame_index / fps` (LeRobot convention, used for video sync). Sidecars in `meta/`:
`crossbot_episodes.jsonl` (per episode: source dir, meta.json + manifest.json SHA-256, schema, robot, seed, split, task,
variant, instruction, expert, outcome, failure mode, labels, gate result, privileged field list, full scene record),
`crossbot_cameras.json` (K, sizes, T_color_depth and its source, depth conventions), `crossbot_export.json` (converter
version + commit, LeRobot version, variant, diagnostic flag, timings, parquet recompression).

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
- Laptop -> Spark scp **2.1 MB/s** (three episodes, 133-299 MB each); raw ssh stream 2.6 MB/s. Cause: Tailscale has no
  direct path, traffic goes via DERP (sfo) relay (`tailscale ping`: "direct connection not established").
  Two windows produce 8.5 MB/s raw (4.4 MB/s even as RGB-D LeRobot), so **moving raw xArm data to the Spark would take
  27 h (L=150) to 54 h (L=300)** and is the bulk-collection bottleneck. Laptop disk has 303 GB free (raw L=300 does not fit).
- Generic uplink (64 MB POST to speed.cloudflare.com): Spark 73-77 MB/s, laptop 10.8 MB/s. Hugging Face Xet throughput
  was not measured (no upload allowed); *assumed* 40 MB/s from the Spark: xArm RGB-D 0.7-1.5 h, G1 0.4 h, RGB minutes.
- Options: fix the Tailscale direct path (UDP 41641 / firewall on either side) before collection; or convert on the
  laptop and push LeRobot RGB-D (4.4 MB/s at two windows, under the 10.8 MB/s uplink) while keeping raw on an external disk.
- Hugging Face file layout: LeRobot v3 chunks data/video files (hundreds of MB each), so file counts stay small. Storage
  terms for a public >100 GB dataset on a free account should be checked on the Hub before the RGB-D upload.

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

Required attribution line (from envs/coffee_lab/ASSETS.md): "3D assets: NVIDIA, PalatialSim and ForgeCAD SimReady
libraries, CC-BY-4.0". CC-BY-4.0 permits redistribution of renders with attribution. Proposed dataset licence: CC-BY-4.0
(**decision for Dhruv**). Nothing NC-licensed (AgiBot, DexMimicGen) is used. Dataset card drafts:
[docs/datasets/cards/](datasets/cards/).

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

## 8. Still open / blocked

- Bulk collection gates (other workstreams) and the recorder fields listed in section 4.
- Laptop -> Spark transfer via DERP relay (2.1 MB/s): fix before collection or convert/upload on the laptop.
- Hugging Face: token write scope verified by whoami only; upload, upload throughput and the large-public-dataset storage
  terms are untested.
- pi0.5: gated tokenizer (needs Dhruv) or openpi v2 export.
- Dataset licence choice, verification of procedural textures, final card wording.
- Concurrency slowdown of two laptop Isaac windows and real success rates (collection-time projections assume none).
