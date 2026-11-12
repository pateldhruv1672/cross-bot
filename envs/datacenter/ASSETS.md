# Datacenter assets

| Asset | Source | Revision | License | Use |
|---|---|---|---|---|
| Vertiv VR3307 rack (`VR3307/simready_usd/VR3307_main.usd`, ~49 MB) | Hugging Face dataset `Vertiv/simready-assets` (NVIDIA SimReady) | `38c9c1a3de37b6b00944fd57384819842b3ff0aa` | CC-BY-4.0 (attribution: Vertiv / NVIDIA SimReady) | optional visual reference inside each rack (`build_scene.py --vertiv`); not committed, fetched by `tools/fetch_assets.py` into `envs/datacenter/assets/` (git-ignored) |
| Server chassis, rails, motherboard, DIMM sockets, latches, modules | procedural (`tools/build_scene.py`) | this repo | repo license | no SimReady 1U server, motherboard or DIMM asset was found (search API `nvidia-simready-central.hf.space/search_hybrid`, 2026-11-11) |
| Room, door, bench, CRAC units | procedural | this repo | repo license | |
| xArm-7 station | repo `scene.py` (official Isaac 6 UFactory xarm7.usd) | — | per UFactory/NVIDIA asset terms | referenced at the bench pose, not copied |

Seen but not used: `nvidia/simready-dsx` GB300 rack (CC-BY-4.0, ~255 MB), NVIDIA SimReady workbench
`furniture_workbench_standard_d01` and trash bins.
