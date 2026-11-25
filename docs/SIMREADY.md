# NVIDIA SimReady Central asset workflow

- Browse https://huggingface.co/spaces/nvidia/simready-central for props (tables, trays, bins, industrial environments).
- Select a public Hugging Face **dataset** with a documented license and `.usd` package. Record `repo_id`, full path, immutable revision SHA and license in `configs/simready_manifest.example.json` (copy and rename).
- Download using `pip install -e '.[assets]'` then `python tools/fetch_simready.py --manifest configs/your_manifest.json`.
- Make a resolved copy with each prop's `local_usd` set to the downloaded absolute path; point `isaacsim/run_scene.py --simready` to that resolved file.
- Inspect referenced texture files, physics/collider status, units, scale, materials and package licenses. Keep hashes/revisions in benchmark logs.

SimReady Central is a library/search index, **not** one guaranteed USD scene with a universal asset path. This project does not invent an asset repo ID or package revision. Basic cubes/trays are created as native Isaac Sim primitives so you can boot the scene without accepting third-party licenses.

Docs: https://docs.omniverse.nvidia.com/simready/latest/simready-central.html
