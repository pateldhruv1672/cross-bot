# Policy integration and required mapping checks

## xArm7: Pi0.5

- HF: https://huggingface.co/zwonzis/pi05-xarm7-colored-lora
- Trained task: colored-ball pick-and-place.
- Published inputs: three images (base/left_wrist/right_wrist), 32D state.
- Published outputs: 8D action.
- Caveat: the card says wrist+side cameras whereas listed keys are base/left/right. The exact preprocessing/state representation must be resolved against the saved files and dataset before enabling this worker.

Use a dedicated LeRobot environment matching the checkpoint requirements:

```bash
pip install torch lerobot pillow numpy
python workers/policy_server.py --kind pi05 \
    --model zwonzis/pi05-xarm7-colored-lora \
    --input-map configs/pi05_input_map.example.json --port 8770
```

The example is deliberately `approved=false` and **will refuse startup**.
After verifying preprocessor requirements, 32D state construction, the seven
arm action channels, and the parallel gripper transfer function, create an
approved configuration. The worker emits named joint targets for Isaac Sim.
This code has not been tested with this Hugging Face checkpoint in GPU mode.

## G1 + BrainCo: GR00T N1.7

- HF: https://huggingface.co/JeffrinSam/GR00T-N1.7-G1-BrainCo-Pick
- Official source: https://github.com/NVIDIA/Isaac-GR00T
- Inputs: head_stereo_left RGB, 14 arm joints, 12 hand states.
- Outputs: 16-step chunk, each frame containing 14 **relative** arm targets + 12 **absolute** BrainCo commands.
- Per the model card, finger channel semantics differ from some official BrainCo datasets. **Never silently reorder or copy commands.**

Use the Isaac-GR00T environment and the checkpoint-compatible modality
config file. Then run:

```bash
python workers/policy_server.py --kind groot \
    --model JeffrinSam/GR00T-N1.7-G1-BrainCo-Pick \
    --input-map configs/groot_input_map.example.json \
    --groot-modality-config /path/to/verified/modality_config.py --port 8771
```

This also refuses to start until the simulated G1+Revo2 USD and 26-channel
calibration are provided and explicitly approved. A stock Unitree G1 in
Isaac Sim cannot be treated as a Revo2-equipped robot just because its visual
mesh looks similar. For model-level inference debugging, first use the official
GR00T offline evaluation against sample training data.

## Realistic scope

The bridge plus workers is an integration **framework**, not a prevalidated
end-to-end learned manipulation solution. Isaac Lab task environments, true
camera extrinsics, controller retargeting, position-limit checking, high-rate
control and physics-based grasp verification still require GPU-side tests.

Keep inference in a separate GPU environment instead of attempting to install
all of LeRobot, GR00T, Isaac Sim, ROS 2, and the planner into one Python env.
