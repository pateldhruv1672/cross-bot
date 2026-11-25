"""Feasibility check of the RLC openpi/JAX stack on the DGX Spark (aarch64, GB10 sm_121, CUDA 13), no data or
weights needed: (1) bf16 matmul throughput, (2) PiBehavior (gemma_2b + gemma_300m + SigLIP, our 4 tasks / 5 stages)
random init, (3) jitted forward loss and (4) one jitted train step (AdamW, 15 flow samples) on a fake batch,
reporting compile/step times and peak device memory.  PI05_CHECK_VARIANT=dummy runs the tiny model first.
    <rlc venv>/bin/python tools/pi05/check_jax_spark.py [--batch 4]"""
import argparse, json, os, sys, time
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.6")
# jax 0.5.3 / CUDA 12 on the GB10 (sm_121): XLA's Triton GEMM path aborts with "Unsupported conversion from bf16 to
# f16" (LLVM). cuBLAS GEMMs work, so Triton GEMM fusion is disabled.
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_enable_triton_gemm=false")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crossbot_pi05 import NUM_STAGES, install_rlc
install_rlc()
import jax, jax.numpy as jnp, numpy as np, optax, flax.nnx as nnx  # noqa: E402
from b1k.models.pi_behavior_config import PiBehaviorConfig  # noqa: E402
from b1k.models.observation import Observation  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--batch", type=int, default=4); ap.add_argument("--variant", default=os.environ.get("PI05_CHECK_VARIANT", "full"))
a = ap.parse_args(); out = {"devices": [str(d) for d in jax.devices()], "jax": jax.__version__}
x = jnp.ones((8192, 8192), jnp.bfloat16); f = jax.jit(lambda m: m @ m); f(x).block_until_ready(); t = time.time()
for _ in range(10):
    y = f(x)
y.block_until_ready(); out["bf16_matmul_tflops"] = round(2 * 8192 ** 3 / ((time.time() - t) / 10) / 1e12, 1)
pg, ae = ("dummy", "dummy") if a.variant == "dummy" else ("gemma_2b", "gemma_300m")
cfg = PiBehaviorConfig(paligemma_variant=pg, action_expert_variant=ae, action_horizon=30, action_dim=32, num_tasks=len(NUM_STAGES),
                       use_fast_auxiliary=True, fast_loss_weight=0.05, fast_encoded_dims="0:16", max_fast_tokens=120,
                       use_kv_transform=True, use_knowledge_insulation=False, subtask_loss_weight=0.1)
t = time.time(); model = cfg.create(jax.random.key(0)); out["init_s"] = round(time.time() - t, 1)
model.load_correlation_matrix({"actions": {"action_correlation_cholesky": np.eye(30 * 32)}})   # placeholder Sigma = I
n_params = sum(int(np.prod(v.value.shape)) for v in jax.tree.leaves(nnx.state(model, nnx.Param), is_leaf=lambda z: isinstance(z, nnx.VariableState)))
out["params_M"] = round(n_params / 1e6, 1)
B = a.batch; rng = np.random.default_rng(0)
img = {k: jnp.asarray(rng.uniform(-1, 1, (B, 224, 224, 3)), jnp.float32) for k in ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")}
obs = Observation(images=img, image_masks={k: jnp.ones((B,), bool) for k in img}, state=jnp.asarray(rng.normal(size=(B, 32)), jnp.float32),
                  tokenized_prompt=jnp.asarray(np.stack([rng.integers(0, 4, B), rng.integers(0, 5, B)], 1), jnp.int32),
                  tokenized_prompt_mask=jnp.ones((B, 2), bool), fast_tokens=jnp.asarray(rng.integers(0, 1024, (B, 120)), jnp.int32),
                  fast_token_mask=jnp.asarray(np.arange(120)[None] < 60).repeat(B, 0))
act = jnp.asarray(rng.normal(size=(B, 30, 32)), jnp.float32)
model.train()
graphdef, state = nnx.split(model); tx = optax.adamw(1e-4)
params = state.filter(nnx.Param); opt = tx.init(params)
del model   # train with the split state only (no second parameter copy), as openpi's train step does


@(lambda f: jax.jit(f, donate_argnums=(0, 1)))   # donate params/optimizer state like openpi
def step(params, opt, rng):
    def loss_fn(p):
        m = nnx.merge(graphdef, p, state.filter(nnx.Not(nnx.Param)))
        d = m.compute_detailed_loss(rng, obs, act, train=True, num_flow_samples=15)
        return jnp.mean(d["total_loss"]), d
    (l, d), g = jax.value_and_grad(loss_fn, has_aux=True)(params)
    u, opt = tx.update(g, opt, params)
    return optax.apply_updates(params, u), opt, l


t = time.time(); params, opt, l = step(params, opt, jax.random.key(1)); l.block_until_ready(); out["first_step_s_incl_compile"] = round(time.time() - t, 1)
t = time.time()
for i in range(3):
    params, opt, l = step(params, opt, jax.random.key(2 + i))
l.block_until_ready(); out["step_s"] = round((time.time() - t) / 3, 2); out["loss"] = float(l)
try:
    ms = jax.devices()[0].memory_stats(); out["peak_gb"] = round(ms.get("peak_bytes_in_use", 0) / 2 ** 30, 1)
except Exception as e:
    out["peak_gb"] = f"n/a ({e})"
out.update(variant=a.variant, batch=B, note="fp32 params + AdamW, no EMA, vision not frozen; real training adds EMA and data loading")
print("JAX_CHECK " + json.dumps(out))
