# pi0.5 (RLC recipe) on the xArm coffee skills

Techniques and their status: [docs/pi05/TECHNIQUES.md](../../docs/pi05/TECHNIQUES.md). Runs in the RLC venv on the
DGX Spark (`~/Dhruv/third_party/behavior-1k-solution/.venv`, jax 0.5.3); set `RLC_ROOT` if the checkout lives elsewhere.

```
R=~/Dhruv/third_party/behavior-1k-solution/.venv/bin/python; cd <repo>
# 0. JAX/GPU feasibility (no data or weights needed)
$R tools/pi05/check_jax_spark.py --batch 4
# 1. split (superset of the 25 % sample), committed with its sha256
python3 tools/pi05/make_train44.py --data ~/Dhruv/data/crossbot-serve100-rgb
# 2. frame cache (CPU): 3 cameras -> 224x224 resize_with_pad, ~21 GB
$R tools/pi05/precompute_frames.py --src ~/Dhruv/data/crossbot-serve100-rgb --split-file ~/Dhruv/data/crossbot-serve100-rgb/split_train44.json --out ~/Dhruv/pi05/cache/xarm_serve100
# 3. norm stats (+ correlation) and FAST tokenizer, from the training episodes only
$R tools/pi05/compute_norm_stats.py --cache ~/Dhruv/pi05/cache/xarm_serve100 --split-file ~/Dhruv/data/crossbot-serve100-rgb/split_train44.json --out ~/Dhruv/pi05/assets/crossbot_pi05_coffee/crossbot_xarm_serve100
$R tools/pi05/train_fast_tokenizer.py          # prints token-length percentiles -> PI05_FAST_TOKENS
# 4. smoke, then the full run (memory-aware launcher + watchdog)
PI05_EXP=smoke PI05_STEPS=200 PI05_FAST_TOKENS=<p99> $R tools/pi05/train.py
# 5. offline validation (absolute rad vs hold) and policy server (same protocol as tools/eval/policy_server.py)
$R tools/pi05/eval_offline.py --ckpt ~/Dhruv/pi05/checkpoints/crossbot_pi05_coffee/<exp>/<step> --out report.json
$R tools/eval/policy_server_pi05.py --ckpt <step dir> --port 18797
```
Environment knobs are documented in `crossbot_pi05/config.py` (steps, batch, EMA, `PI05_FREEZE_VISION`, `PI05_LORA`).
