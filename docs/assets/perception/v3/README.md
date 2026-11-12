# Final coffee station perception validation (v3)

These are real SAM 3 masks and recorded colour-aligned D435i depth from the datagen `perception_validation_v3` capture. Only the eval script reads the labels.

## Provenance
- **Capture:** `cup_place__table_to_spout__0000__a0` (crossbot-episode/v1, `source: sim/isaac-6/curobo-expert`, calibration `sim-nominal`).
  - Built on the final station: coffee `d7bac6d` buttons and mesh, bases 0.90 m apart.
  - It has 90 frames: 15 stationary viewpoint bursts of 6 frames each.
  - Each frame has three D435i cameras (`left_wrist`, `right_wrist`, `bird_eye`): RGB, raw and aligned uint16 depth, K, and a capture-time `T_world_cam`.
  - The capture is evaluation only (`excluded_from_training=true`, `target_source=privileged`).
  - The handover marker was added by `scene.validation_fixture_override` ("handover marker explicitly added at canonical pose for evaluation").
- **Source:** laptop IDS-TWIN-LAB-02 `C:/Users/Dhruv/robotics/wt/datagen-pipeline/runs/datagen/perception_validation_v3/` (episode dir + `*_viewpoints.json` + summary).
  - It was copied on 2026-11-12 to the Spark at `~/Dhruv/data/perception_validation_v3/` as one tar.
  - The tar sha256 `a2304884…6c8c` matches on both ends.
  - All 99 per-file sha256 sums match (`capture_SHA256SUMS.txt`), and all 92 manifest entries match.
- **Segmenter:** SAM 3 image model on the shared Spark server `:18741` (confidence 0.4). It ran serially; the client released the connection every 18 images, and the server was never restarted.
  - Two prompt caches were used:
    - `sam3_cache_v1`: 12 prompts fixed from the scene vocabulary before scoring.
    - `sam3_cache_handover`: 7 candidate marker prompts for the prompt study.
- **Code:** branch `perception/v3-validation`. `results.json` → `provenance.repo_head` is the exact commit, with `repo_code_dirty=false`.
- **Assets:**
  - `results.json`: summary.
  - `records.jsonl.gz`: one record per frame × camera × family, or per button.
  - `prompt_study_handover.json`.
  - `overlays/`.
  - `overlays_sheet.jpg`.
  - `ASSET_SHA256SUMS.txt`.

## Reproduce (Spark, crossbot venv)
```bash
E=~/Dhruv/data/perception_validation_v3/cup_place__table_to_spout__0000__a0
python tools/perception/eval_validation_v3.py segment --episode $E --cache ~/Dhruv/data/perception_validation_v3/sam3_cache_v1
python tools/perception/eval_validation_v3.py segment --episode $E --cache ~/Dhruv/data/perception_validation_v3/sam3_cache_handover \
  --prompts "round marker|beige circle|circle|disc|coaster|beige octagon|octagon"
python tools/perception/eval_validation_v3.py evaluate --episode $E --cache <v1>,<handover> --prompts "handover=beige circle" --out <dir>
python tools/perception/eval_validation_v3.py prompt-study --episode $E --cache <v1>,<handover> --family handover \
  --candidates "round marker|beige circle|circle|disc|coaster|beige octagon|octagon|octagon marker|beige marker" --out <json>
```

## Reading the overlays
- **Coloured mask with a circle:** the perceived output. The label-free selection is the highest-scoring SAM 3 mask that yields a pose.
  - Text: family, SAM 3 score, and the 1σ position norm.
- **White X:** the eval-only label projected into the image. It is never an estimator input.

## Versions in this directory
- `results.json` / `records.jsonl.gz` / `overlays/`: first evaluation (head f23a2b1). It has no target gate and no identity. Spout accepted on negatives: 73/270.
- `gate/`: re-evaluation of the SAM 3 cache **without re-segmenting** (head 056f5c2, round 2).
  - **Spout:** accepted on negatives 0/270. This is an evidence-quality gate, not identity; the thresholds are in-sample.
  - **Buttons:** slots identified on 20 frames, 0 mismatches, 10 refused. The slot-order check against the asset labels is **circular**.
  - **No semantic actions:** 0 false instances given a slot, 0 semantic names emitted, and 0 of 1620 press-target requests actionable (readiness OFF, model unverified).
- `supplemental_capture_plan.json`: the next capture (plan only).
- All of it is **old-mug** evidence, not valid for D00864.
