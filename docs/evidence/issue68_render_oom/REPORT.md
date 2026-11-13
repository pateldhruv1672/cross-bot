# Issue #68: Isaac render GPU OOM on the 16 GB laptop (engineering measurement)

**Branch:** `integration/render-oom-guard`, from main `6bc71cc`. The PREREG was committed at `7fa6979` before any run.

**Run order:** A1, B1, A2, B2 on 2026-11-12, 18:05–18:41 PT.

**Exclusive GPU:**
- Both `laptop_isaac_1` and `laptop_isaac_2` were claimed with read → claim → re-read.
- No `kit.exe` was running before each run; both slots were released at 18:42 PT with no `kit.exe` left.

**Planner and scope:** the shared `:18733` was untouched. Frames were never scored, so this is not perception evidence.

## Results

| Run | Config | Wall s | Viewpoints | OOM lines | Lines/min | Bursts | Median MB | Peak MB | Min ≥15.5 GB | Voided viewpoints | Baseline growth MB | Spikes | Bursts in spike | Growth verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | viewport (baseline) | 584.2 | 17 | 1276 | 131.1 | 2 | 3522.0 | 15883 | 0.67 | 2 | 74 | 12 (11 returned) | 2/2 | growth_refuted_spikes |
| B1 | headless | 509.5 | 18 | 492 | 57.9 | 2 | 3035 | 15897 | 0.25 | 2 | 0 | 15 (14 returned) | 2/2 | growth_refuted_spikes |
| A2 | viewport (baseline) | 490.6 | 18 | 560 | 68.5 | 1 | 3274 | 15885 | 0.08 | 1 | 27 | 12 (9 returned) | 1/1 | growth_refuted_spikes |
| B2 | headless | 507.5 | 18 | 748 | 88.4 | 1 | 3035 | 15866 | 0.42 | 1 | -24 | 15 (13 returned) | 1/1 | growth_refuted_spikes |

`vram_traces.png` shows the four 5 s VRAM traces with the OOM bursts dashed. In every run the baseline is flat at about 3–3.5 GiB after a 20 s warm-up. Roughly one sharp spike per viewpoint rises to 5–15.9 GiB and drops back within one sample. The OOM bursts are exactly the spikes that saturate the card.

### 1. Headless (no viewport, multi-GPU off; DLSS, cameras, resolution unchanged) vs the current viewport config: **not demonstrated**
- **Error rate:** headless 57.9 and 88.4 lines/min, against viewport 131.1 and 68.5. B2 is worse than A2.
- **Median VRAM:** headless is lower by only about 240–490 MB, short of the pre-registered ≥1,000 MB.
- **Bursts:** both headless runs still hit OOM (2 and 1 bursts), with the same 15.9 GB peaks.
- **Conclusion:** removing the viewport and multi-GPU does not remove the render OOM. The viewport costs only a few hundred MB of steady memory.
- **Workload:** the same scene and the same 18-view workload were used, with the same 600 s cap. All runs finished the list before the cap (491–584 s), so rates are normalised per minute.

### 2. Pre-launch VRAM check + 5 s sampler: **done**
- **Policy:** `configs/gpu/vram_guard.json`. On the RTX 5080 Laptop it requires ≥14,000 MB free, no other `kit.exe`, and no other GPU app above 512 MB.
- **Prechecks:** all 4 run prechecks were `ok` (15,990 MB free).
- **Sampler:** every run met rows ≥ 0.9·wall/5 with no gap > 12 s (97–116 rows). The `vram.csv` files sit beside each run's logs.
- **Live refusals (exit 3; the child never started):**
  - **R1:** with a threshold above the card total, the guard refused with `free_vram_15990mb_below_17000`.
  - **R2:** during A1, while Isaac was running, the guard refused with `other_isaac_running:[8148]` and `free_vram_12730mb_below_14000`.

### 3. Memory-growth hypothesis: **refuted (4/4 runs `growth_refuted_spikes`)**
- **Baseline:** the rolling-minimum baseline grew by −24 to +74 MB per run.
- **Spikes:** 12–15 per run, mostly returning to baseline.
- **Bursts:** every OOM burst (6/6) falls inside a spike.
- **Pre-existing data** (labelled, not counted): outlet_v4 run 1 (headless, 46 viewpoints) shows the same pattern. Its baseline grew 139 MB; it had 33 spikes and 12/12 bursts inside spikes.
- **No stable period:** burst inter-arrival is 307 s and 276 s here, and 49–267 s in v4 run 1. The earlier "134–164 s" figure was a coincidence of the viewpoint schedule.
- **Timing (descriptive only):** 48/54 spikes start within ±5 s of a viewpoint's recording window. Those windows cover only about 10 % of wall time.
- **What this points to:** a transient allocation of about 2–13 GB tied to each capture (the rendering and fetching of the 9 DLSS camera products during recording). OOM occurs when one transient reaches the 16 GB limit. This is not leakage.
- **Not identified:** which render product or step allocates the transient. A per-render-product isolation is the next bounded diagnostic and is not done here.

### 4. Guard wired into launchers: **done**
- **In-process:** `crossbot.sim.vram_guard.enforce()` runs before `SimulationApp(...)` in:
  - `sim_node.py` (main's datagen sim node);
  - `camera_stream.py` (perception camera stream);
  - `tools/pilot/coffee_pilot.py` (pilot).
- **Without source edits:** `tools/gpu/guarded_launch.py` covers the branch-only launchers (datagen `collect.py`/`multitable.py`, the perception capture harnesses). It was used for every run here.
- **Bypass and Spark:** `CROSSBOT_VRAM_GUARD=off` bypasses the guard, but the bypass is recorded. On unified-memory GPUs (GB10) VRAM can't be read, so launches are allowed with status `vram_unsupported`.
- **Tests:** `tests/test_vram_guard.py`, 19 tests, no GPU.

## Follow-ups (not done, need a decision)
- **Isolate the per-capture transient:**
  - try 1 rig;
  - disable DLSS on one product;
  - fetch without re-render.
- **Or reduce render products:** this changes the images, so it needs new training data.
- **Datagen owners:** may add the one-line `enforce()` hook to `collect.py`/`multitable.py`, or launch through `guarded_launch.py`.
