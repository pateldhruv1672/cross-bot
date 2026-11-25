"""Training configuration for pi0.5 on the xArm coffee skills (RLC PiBehavior model + our data).

Everything model/loss-side is upstream RLC (b1k.models.pi_behavior_config.PiBehaviorConfig); values follow RLC's
pi_behavior_b1k_fast config except where our data differs (num_tasks 4, FAST over our 16 dims, step budget).
Overrides come from environment variables so the same entry point serves smoke and full runs:
  PI05_STEPS (total steps), PI05_BATCH, PI05_WARMUP, PI05_WORKERS, PI05_EXP (experiment name), PI05_ROOT (outputs),
  PI05_CACHE (frame cache), PI05_SPLIT (split file), PI05_INIT (params path: pi05_base or an RLC checkpoint),
  PI05_EMA (EMA decay, "none" to disable), PI05_FREEZE_VISION (1 = also freeze SigLIP weights, saves memory),
  PI05_LORA (1 = gemma LoRA variants, fallback if full fine-tuning does not fit), PI05_FAST_TOKENS (max FAST tokens).
  Test hooks: PI05_INIT=none (random init), PI05_VARIANT=dummy (tiny gemma, CPU pipeline tests only)."""
import dataclasses, json, os, pathlib
import numpy as np
from . import ACTION_HORIZON, DELTA_MASK, MODEL_ACTION_DIM, NUM_STAGES, install_rlc

install_rlc()

import flax.nnx as nnx  # noqa: E402
import openpi.training.optimizer as _optimizer  # noqa: E402
import openpi.transforms as _transforms  # noqa: E402
import openpi.shared.nnx_utils as nnx_utils  # noqa: E402
from b1k.models import pi_behavior_config  # noqa: E402
from b1k.training import config as _config  # noqa: E402
from b1k.training import weight_loaders  # noqa: E402
from b1k import transforms as b1k_transforms  # noqa: E402

ASSET_ID = "crossbot_xarm_serve100"
CONFIG_NAME = "crossbot_pi05_coffee"


def _env(k, d):
    return os.environ.get(k, d)


@dataclasses.dataclass(frozen=True)
class TokenizeFASTActionsFromQuantile(b1k_transforms.TokenizeFASTActions):
    """Upstream TokenizeFASTActions assumes its input actions are z-scored (per-timestamp or global) and re-derives the
    raw delta actions from mean/std before mapping them to [-1, 1] with the global q01/q99. Under openpi's quantile
    normalisation (screening arm C) the input is already (x - q01) / (q99 - q01 + 1e-6) * 2 - 1, so invert that and hand
    upstream global z-scores; the FAST targets are then identical to arm A's. The flow-matching actions are untouched."""

    def __call__(self, data):
        if "actions" not in data or self.norm_stats is None:
            return super().__call__(data)
        st = self.norm_stats["actions"]; n = len(st.q01)
        a = np.array(data["actions"], dtype=np.float64, copy=True)
        raw = (a[:, :n] + 1.0) / 2.0 * (st.q99 - st.q01 + 1e-6) + st.q01
        a[:, :n] = (raw - st.mean) / np.maximum(st.std, 1e-12)
        out = super().__call__({**data, "actions": a})
        return {**data, "fast_tokens": out["fast_tokens"], "fast_token_mask": out["fast_token_mask"]}


@dataclasses.dataclass(frozen=True)
class CrossbotDataConfig(_config.DataConfigFactory):
    """Our data: frame cache + split file. Transforms are the upstream ones (see crossbot_pi05.data)."""
    cache_root: str = ""
    split_file: str = ""
    use_fast_tokenization: bool = True

    def create(self, assets_dirs: pathlib.Path, model_config) -> _config.DataConfig:
        base = self.create_base_config(assets_dirs, model_config)
        data_transforms = _transforms.Group(inputs=[_transforms.DeltaActions(list(DELTA_MASK))],
                                            outputs=[_transforms.AbsoluteActions(list(DELTA_MASK))])
        model_inputs = [b1k_transforms.TaskIndexToTaskId(), _transforms.PadStatesAndActions(model_config.action_dim)]
        tok = assets_dirs / (self.assets.asset_id or self.repo_id) / "fast_tokenizer"
        quant = _env("PI05_NORM", "zscore_ts") == "quantile"
        if self.use_fast_tokenization and getattr(model_config, "use_fast_auxiliary", False) and tok.exists() and base.norm_stats is not None:
            fast_cls = TokenizeFASTActionsFromQuantile if quant else b1k_transforms.TokenizeFASTActions
            model_inputs.append(fast_cls(
                tokenizer_path=str(tok), encoded_dim_ranges=model_config.get_fast_dim_ranges(),
                max_fast_tokens=model_config.max_fast_tokens, norm_stats=base.norm_stats, use_per_timestamp=not quant))
        # PI05_NORM: "zscore_ts" (RLC: per-chunk-position z-score, default) or "quantile" (openpi pi0.5 default: global
        # q01/q99 -> [-1, 1]); screening arm C. The FAST tokens always use the global q01/q99 as upstream.
        return dataclasses.replace(base, data_transforms=data_transforms, model_transforms=_transforms.Group(inputs=model_inputs),
                                   use_per_timestamp_norm=not quant, use_quantile_norm=quant, action_sequence_keys=("actions",))


def make_config(**over) -> _config.TrainConfig:
    root = os.path.expanduser(_env("PI05_ROOT", "~/Dhruv/pi05"))
    steps = int(_env("PI05_STEPS", "30000")); warm = int(_env("PI05_WARMUP", str(min(1000, max(1, steps // 20)))))
    warm = min(warm, max(1, steps - 1))
    lora = _env("PI05_LORA", "0") == "1"
    ema = _env("PI05_EMA", "0.99")
    filters = []
    if lora:
        # openpi Pi0Config.get_freeze_filter for gemma_2b_lora + gemma_300m_lora: freeze LLM weights except LoRA
        filters.append(nnx.All(nnx_utils.PathRegex(".*llm.*"), nnx.Not(nnx_utils.PathRegex(".*lora.*"))))
    if _env("PI05_FREEZE_VISION", "0") == "1":
        filters.append(nnx_utils.PathRegex(".*PaliGemma/img.*"))
    freeze = nnx.Nothing if not filters else (filters[0] if len(filters) == 1 else nnx.Any(*filters))
    model = pi_behavior_config.PiBehaviorConfig(
        paligemma_variant="dummy" if _env("PI05_VARIANT", "") == "dummy" else ("gemma_2b_lora" if lora else "gemma_2b"),
        action_expert_variant="dummy" if _env("PI05_VARIANT", "") == "dummy" else ("gemma_300m_lora" if lora else "gemma_300m"),
        action_horizon=ACTION_HORIZON, action_dim=MODEL_ACTION_DIM, num_tasks=len(NUM_STAGES),
        use_correlated_noise=True, correlation_beta=0.5,
        use_fast_auxiliary=True, fast_loss_weight=0.05, fast_encoded_dims="0:16", fast_vocab_size=1024,
        max_fast_tokens=int(_env("PI05_FAST_TOKENS", "120")),
        use_kv_transform=True, use_knowledge_insulation=False, subtask_loss_weight=0.1, freeze_vision_backbone=True,
        time_threshold_inpaint=0.3)
    cfg = _config.TrainConfig(
        name=CONFIG_NAME, exp_name=_env("PI05_EXP", "smoke"), project_name="crossbot-pi05", model=model,
        weight_loader=(weight_loaders.NoOpWeightLoader() if _env("PI05_INIT", "") == "none"
                       else weight_loaders.PiBehaviorWeightLoader(_env("PI05_INIT", "gs://openpi-assets/checkpoints/pi05_base/params"))),
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=warm, peak_lr=1e-4, decay_steps=steps, decay_lr=1e-5),
        ema_decay=None if ema == "none" else float(ema), freeze_filter=freeze,
        data=CrossbotDataConfig(repo_id=ASSET_ID, assets=_config.AssetsConfig(asset_id=ASSET_ID),
                                base_config=_config.DataConfig(prompt_from_task=False, use_per_timestamp_norm=True),
                                cache_root=os.path.expanduser(_env("PI05_CACHE", "~/Dhruv/pi05/cache/xarm_serve100")),
                                split_file=os.path.expanduser(_env("PI05_SPLIT", "~/Dhruv/data/crossbot-serve100-rgb/split_train44.json"))),
        seed=int(_env("PI05_SEED", "0")), batch_size=int(_env("PI05_BATCH", "32")), num_workers=int(_env("PI05_WORKERS", "6")),
        num_train_steps=steps, log_interval=int(_env("PI05_LOG", "50")), save_interval=int(_env("PI05_SAVE", "1000")),
        keep_period=int(_env("PI05_KEEP", "5000")), num_flow_samples=int(_env("PI05_FLOW_SAMPLES", "15")),
        assets_base_dir=os.path.join(root, "assets"), checkpoint_base_dir=os.path.join(root, "checkpoints"),
        wandb_enabled=False, overwrite=_env("PI05_OVERWRITE", "0") == "1", resume=_env("PI05_RESUME", "0") == "1",
        policy_metadata={"skills": ["s1_table_to_outlet", "s2_press_button", "s3_outlet_to_handover", "s4_handover_to_tray"], "fps": 15})
    return dataclasses.replace(cfg, **over) if over else cfg
