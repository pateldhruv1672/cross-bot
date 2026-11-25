# Not included in this branch

This branch archives the code, configs, docs, small data and results of the Oct 2026 `cognitive-portability-isaacsim`
prototype (copied 2026-11-25 from the RTX 5080 laptop, Desktop folder; it was not under version control).
Excluded: the Python virtual environment, `.env`, model weights and third-party source clones.

## Third-party source (vendor/), pinned commits

| Folder | Upstream | Commit |
|---|---|---|
| g1_isaac_description | https://github.com/isri-aist/g1_isaac_description | ac3e923eacf0ab13681338ba508a989b2b241006 |
| holosoma | https://github.com/amazon-far/holosoma | 610de2a434260077f6602403328948a688558710 |
| Isaac-GR00T | https://github.com/NVIDIA/Isaac-GR00T | c56f54128d92f743889b7e4cecfc1ceafd88739e |
| IsaacSim_skills | https://github.com/isaac-sim/IsaacSim | 5ef464e8d7853d7b937bc9316e999300276454df |
| unifolm-vla | https://github.com/unitreerobotics/unifolm-vla | ff6c39aeb0454cfb95418c66aef40ca777f935c1 |

## Model weights (models/, about 46.6 GB, kept only on the laptop)

- GR00T-N1.7-G1-BrainCo-Pick
- pi05-xarm7-colored-lora
- UnifoLM-VLA-Base
- UnifoLM-VLM-Base
