# Issue #68 render GPU OOM: pre-registration (r1)

Committed **before** any measurement on branch `integration/render-oom-guard` (from main `6bc71cc`). This is an engineering measurement of render memory. It is **not** perception-accuracy evidence: captured frames are never scored.

## Setup (fixed)
| Item | Value |
|---|---|
| Laptop | RTX 5080 Laptop 16 GB, Isaac Sim 6.0.1 |
| Scene | `C:/Users/Dhruv/robotics/wt/datagen-pipeline` `c1f6561` plus its existing uncommitted state; `collect.py` sha `f46418be…`, used read-only |
| Task | cup_place table_to_spout index 0, old mug, no held object |
| Planner | shared `:18733`, unchanged |
| Render products | 3 D435i rigs × (colour+depth, depth, right) = **9 DLSS render products** at 848×480, the outlet_v3 setup |
| Harness | `harness/outlet_capture_v4.py` + `outlet_patch_v3.py` + `capture_protocol.py` (copied from `perception/v3-validation`) |
| Viewpoints | the 18 outlet_v3 r3 TRAIN views, same order (`plan_*.json`). No held-out views |
| Launcher | `tools/gpu/guarded_launch.py` (pre-launch VRAM check, 5 s sampler, label-free screen) |

## Conditions (only `render_settings` differs)
- **A, baseline (current viewport config):** `SimulationApp({"headless": False, "width": 1280, "height": 720})`. This gives a viewport, the window, multi-GPU on by default, and DLSS.
- **B, headless:** `{headless: True, disable_viewport_updates: True, multi_gpu: False, anti_aliasing: 3, width: 1280, height: 720}`. DLSS, cameras and resolution are unchanged.

**Run order:** A1, B1, A2, B2. That is at most 2 baseline + 2 headless runs.
- Each run is stopped at **600 s** wall time from launch (`--max-wall 600`), so every run has the same duration.
- No retries. A run that fails to start is reported as a failure, and is replaced at most once if the cause is outside the measured variable (for example a planner timeout before the first render).

**Resources:**
- Claim **both** `laptop_isaac_1` and `laptop_isaac_2` (read, claim, re-read) and verify no `kit.exe` before each run.
- Release both claims at the end.
- Never preempt another job.

## Pre-launch guard (checklist item 2)
- **Policy:** `configs/gpu/vram_guard.json`, profile `rtx5080_laptop_16gb`:
  - free VRAM ≥ **14,000 MB**;
  - no other `kit.exe`;
  - no other GPU app reporting more than 512 MB.

  Below the threshold, the launch is refused with exit 3 and the child is never started.
- **Sampler:** `nvidia-smi` every **5 s** to `vram.csv` beside the run logs.
- **Pass:**
  - every run has `vram_precheck.json` with status `ok`;
  - sampler rows ≥ 0.9 × wall/5, with no gap > 12 s;
  - a live refusal is shown twice, both times with `python -c` as the child, which must never start:
    - **R1:** threshold above the card total (policy copy with `min_free_mb` 17000);
    - **R2:** a guard call while an Isaac run is active (`other_isaac_running`).

## Headless vs viewport (checklist item 1)
- **Per-run metrics:**
  - render-memory error lines and lines/min;
  - number of bursts (gap > 20 s);
  - peak VRAM and median VRAM;
  - minutes at ≥ 15,500 MB;
  - viewpoints recorded;
  - viewpoints voided by the integrity window rule.
- **"Headless reduces render OOM"** requires *both* B runs to have fewer error lines/min than *both* A runs, *and* median VRAM at least 1,000 MB lower.
- **"OOM eliminated"** additionally requires 0 error lines in both B runs.
- **Otherwise** the verdict is "not demonstrated", reported plainly.

## Memory-growth hypothesis (checklist item 3)
`crossbot.sim.vram_guard.analyze` with `analysis_criteria.json`:
- **Baseline:** rolling 60 s minimum of used VRAM, after a 90 s warm-up.
- **Spike:** an excursion of ≥ 4,000 MB above baseline. It counts as **returned** if VRAM comes back within 1,500 MB of baseline.
- **Per-run verdict:**
  - `growth_confirmed`: baseline rises ≥ 2,000 MB and reaches ≥ 14,000 MB;
  - `growth_refuted_spikes`: baseline rises < 1,000 MB and ≥ 80 % of OOM bursts fall inside a spike (±10 s);
  - `growth_refuted_no_oom`: baseline rises < 1,000 MB and there are no bursts;
  - otherwise `inconclusive`.
- **Overall:** confirmed or refuted if ≥ 3 of 4 runs agree; otherwise inconclusive. The burst inter-arrival times (the earlier "134–164 s" periodicity) are reported.
- **Pre-existing data:** the earlier outlet_v4 run-1 sampler data (recorded before this pre-registration) is analysed with the same code and labelled as such. It does not count toward the 3-of-4 rule.

## Launcher wiring (checklist item 4)
- **In-process `vram_guard.enforce()` before `SimulationApp(...)`:**
  - main's datagen sim node (`sim_node.py`);
  - perception camera stream (`camera_stream.py`);
  - pilot (`tools/pilot/coffee_pilot.py`).
- **Without source edits:** `tools/gpu/guarded_launch.py` covers the branch-only launchers (datagen `collect.py`/`multitable.py`, the perception capture harnesses).
- **Tests:** `tests/test_vram_guard.py` (no GPU) passes; the full DB-backed suite passes on the exact pushed SHA with 0 DB skips.

## Not claimed
Perception accuracy, dataset quality, Spark/GB10 VRAM behaviour (unified memory is reported as unsupported), and any cause of the spikes beyond what the data shows.
