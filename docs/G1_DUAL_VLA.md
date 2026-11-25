# G1 + BrainCo Revo2: GR00T and UnifoLM VLA integration

> **Status update (verified on this machine):** step 1 below (real G1+Revo2
> USD) is done -- `vendor/g1_isaac_description` is cloned, `g1_revo2.usd`
> loads cleanly in the scene bridge, real Revo2 finger joints are present
> (e.g. `left_thumb_metacarpal_joint`), and head + both hand cameras produce
> real rendered frames. GR00T's Python env (`vla-groot`, Python 3.12) is now
> installed. UnifoLM's env build was blocked on a missing CUDA Toolkit
> (`deepspeed` needs `CUDA_HOME` to even generate build metadata, separate
> from just having the GPU driver) -- now resolved by installing the CUDA
> Toolkit directly, install in progress. **None of this means the GR00T or
> UnifoLM checkpoints have been run end-to-end against this scene, and the
> joint map for g1_revo2 stays unapproved** -- see the acceptance checklist
> at the bottom of this file, which still fully applies.

**Status:** Two distinct inference backend integrations are implemented. Neither
checkpoint has been run against this laboratory's Isaac Sim 6.2 scene in this
repository. The code fails closed until the physical action convention, camera
frames and USD articulation are established. Never treat mock/contract tests as
manipulation success.

## 1. Use an existing G1 + Revo2 USD rather than the stock G1

A public G1 USD asset **already combines both Revo2 hands**:

- https://github.com/isri-aist/g1_isaac_description
- File: `usd/g1_revo2.usd`, references `g1_no_hands.usd`, `revo2_left.usd`, `revo2_right.usd` in the same directory.
- 29 body DOF + 2x6 independently actuated Revo2 joints + 2x5 mimic joints = 51 DOF.
- This model uses the **29-DOF G1**, not the 23-DOF model; it includes floating-base dynamics.
- The model is data-only and BSD-2-Clause; confirm all upstream mesh/robot licensing.

```bash
mkdir -p vendor
git clone https://github.com/isri-aist/g1_isaac_description.git vendor/g1_isaac_description
# Record a pinned commit for the thesis experiment:
git -C vendor/g1_isaac_description rev-parse HEAD
# Confirm referenced files exist:
ls vendor/g1_isaac_description/usd/{g1_revo2,g1_no_hands,revo2_left,revo2_right}.usd
```

If the clone uses Git LFS for any large USD files, install git-lfs and run
`git -C vendor/g1_isaac_description lfs pull`.

Launch with a custom USD and verified camera mounts:

```bash
~/isaacsim/python.sh isaacsim/run_scene.py --headless \
  --g1-usd "$PWD/vendor/g1_isaac_description/usd/g1_revo2.usd"
# Inspect articulation, joint names and available prim paths:
curl -fsS http://127.0.0.1:8765/status > /tmp/cogport_status.json
curl -fsS 'http://127.0.0.1:8765/prims?robot=g1_revo2'
python tools/propose_g1_maps.py --status /tmp/cogport_status.json
```

The proposal is intentionally `approved=false`. Inspect left/right joint order,
limits, mimic joints and G1 revision before approving a mapping. Adjust camera
mount paths in `configs/camera_mounts.example.json`, save as a separate validated
file, and relaunch using `--camera-mounts path/to/validated.json`.

**Stability:** the USD floats. Add a verified standing/balance controller (or
clearly document fixed-base manipulation as a separate experimental condition)
before running motions. A loaded humanoid asset is NOT an automatically balanced
humanoid robot.

## 2. GR00T N1.7 BrainCo pick

Checkpoint: https://huggingface.co/JeffrinSam/GR00T-N1.7-G1-BrainCo-Pick

- 14 arm state + 12 hand state input; one head-left RGB observation.
- 16-step action chunk at 30 fps; 14 arm actions relative, 12 hand actions absolute.
- Hand actuation labels in the community model card are not identical to the
  Revo2 USD joint names; a verified 12-channel retargeting is mandatory.

Set up NVIDIA Isaac-GR00T separately with its official project instructions:
https://github.com/NVIDIA/Isaac-GR00T . Use a separate GPU environment.

```bash
# In a GPU environment with Isaac-GR00T installed:
python workers/policy_server.py --kind groot \
  --model JeffrinSam/GR00T-N1.7-G1-BrainCo-Pick \
  --groot-modality-config path/to/checkpoint/modality_config.py \
  --input-map path/to/APPROVED_groot_mapping.json --port 8771
```

Approval requires matching the 14 arm DOFs, 12 hand actuators, relative/absolute
semantics, units, direction, camera placement, gripper ranges and collision
constraints. Use `tools/propose_g1_maps.py` only as a starting list of names.

The GR00T worker calls `Gr00tN1d7Pipeline.from_pretrained` and `get_action`
per the linked checkpoint's model card. This is a **community-documented API**;
verify it against the exact pinned Isaac-GR00T commit on the GPU machine.

## 3. Official Unitree UnifoLM-VLA-Base

- Model: https://huggingface.co/unitreerobotics/UnifoLM-VLA-Base
- Code: https://github.com/unitreerobotics/unifolm-vla
- Official server: `deployment/model_server/run_real_eval_server.py`
- Server accepts `POST /act`: `{ "encoded": json_numpy.dumps({"observations": [{"full_image": numpy_HWC_uint8, "state": numpy_float_array, "instruction": text}]}) }`.
- The server itself performs its **checkpoint-specific normalization**, using
  `--unnorm_key`, and returns a time-indexed numeric action sequence. The
  proxy decodes this and validates its shape and target mapping.

Run official UnifoLM server in its own environment (Python 3.10, CUDA 12.4 per
Unitree README):

```bash
# In cloned unitreerobotics/unifolm-vla repo after installing its requirements:
python deployment/model_server/run_real_eval_server.py \
  --ckpt_path /path/to/UnifoLM-VLA-Base/checkpoints/pytorch_model.pt \
  --vlm_pretrained_path /path/to/UnifoLM-VLM-Base \
  --unnorm_key g1_stack_block \
  --host 127.0.0.1 --port 8777
```

The `g1_stack_block` example is from Unitree's sample launch script. For your
specific task, use a normalization key that **actually exists** in your chosen
checkpoint; do not assume a key for Revo2 is already available.

Then, in a separate lightweight proxy environment:

```bash
pip install -e '.[workers]'
python workers/policy_server.py --kind unifolm \
  --model unitreerobotics/UnifoLM-VLA-Base \
  --input-map path/to/APPROVED_unifolm_mapping.json \
  --unifolm-url http://127.0.0.1:8777/act --port 8772
```

**Important: UnifoLM-VLA-Base is not proven to use Revo2 hands.** The mapping
remains disabled until you confirm the checkpoint state/action dimensions,
training hand type, action units and normalizer; either retarget to Revo2 or
fine-tune on the matching G1 BrainCo datasets. Without this, the correct
result is a blocked inference trial, not arbitrary hand movement.

The official model's license is CC BY-NC-SA 4.0. Check your use conditions.

## 4. Switch G1 policies without changing the high-level cognitive core

```bash
cp configs/policy_endpoints.example.json configs/policy_endpoints.local.json
# After all mappings, cameras, physics and servers are validated:
cogport benchmark --backend isaac --checkpoint-db data/graph_checkpoints.sqlite \
  --policy-urls-file configs/policy_endpoints.local.json \
  --embodiments g1_revo2 g1_unifolm --trials 10 \
  --output results/g1_groot_vs_unifolm
```

Both configurations point to the *same* `/World/g1_revo2` articulation in
Isaac Sim. Their policy endpoints are different. The high-level planner,
semantic memory, skill schema and LangGraph program are the same. The benchmark
records the policy identity per trial and never mislabels one as the other.

## 5. Minimum acceptance checklist (required for a credible result)

1. Isaac scene starts, status reports G1 Revo2 finger joints and `g1_head_left` RGB frames.
2. Model 1 and Model 2 each produce deterministic-shape actions on a recorded observation.
3. Verified channel-by-channel mapping, including wrist joint order and thumb tilt/spread.
4. Every command passes joint limits, max-delta limits and collision checks.
5. G1 remains balanced/anchored under a documented control protocol.
6. Physical scene verifier detects object pickup, release and placement from
   simulation state (not merely a model completion message).
7. At least several fully replayable trials for each backend; record USD commit,
   checkpoints/revisions, normalizer keys, cameras, model versions and random seeds.

**None of these GPU acceptance tests was executable in the artifact-building environment.**
