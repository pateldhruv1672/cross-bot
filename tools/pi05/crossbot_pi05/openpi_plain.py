"""Screening arm B: the plain openpi pi0.5 recipe on our data, for comparison with the RLC recipe (arms A, C).
openpi Pi0Config(pi05=True): text prompt (the dataset's own task strings), discrete-state tokens in the prompt as in
pi0.5, standard flow matching (one noise sample, N(0, I)), no FAST / stage / task-embedding / KV-transform heads,
global quantile normalisation (openpi's pi0.5 default). Shared with A and C: frame cache, 44 % split, delta arm
joints / absolute grippers, horizon 30, batch, optimizer and schedule, step budget; no EMA (does not fit)."""
import dataclasses, json, os, pathlib
import numpy as np
from . import ACTION_HORIZON, DELTA_MASK, MODEL_ACTION_DIM, install_rlc

install_rlc()
import openpi.models.pi0_config as pi0_config  # noqa: E402
import openpi.shared.normalize as _normalize  # noqa: E402
import openpi.training.config as _oc  # noqa: E402
import openpi.training.optimizer as _optimizer  # noqa: E402
import openpi.training.weight_loaders as _wl  # noqa: E402
import openpi.transforms as _transforms  # noqa: E402

CONFIG_NAME = "crossbot_pi05_openpi"
ASSET_ID = "crossbot_xarm_serve100"
# meta/tasks.parquet of crossbot-serve100-rgb, by task_index
PROMPTS = ("pick up the cup from the table and place it under the coffee outlet",
           "press the one cup button",
           "take the cup out from under the outlet and put it on the handover spot on the table",
           "pick up the cup from the handover spot and place it on the tray")


def _env(k, d):
    return os.environ.get(k, d)


def write_openpi_norm_stats(rlc_assets_dir, out_dir):
    """openpi NormStats (mean/std/q01/q99) for state and delta actions, taken from the RLC-format stats computed for arm A
    on the same training episodes (identical definitions: state over all frames, actions over all delta chunks)."""
    src = json.load(open(os.path.join(rlc_assets_dir, "norm_stats.json")))["norm_stats"]
    stats = {k: _normalize.NormStats(**{f: np.asarray(src[k][f]) for f in ("mean", "std", "q01", "q99")}) for k in ("state", "actions")}
    os.makedirs(out_dir, exist_ok=True); _normalize.save(pathlib.Path(out_dir), stats)
    return out_dir


@dataclasses.dataclass(frozen=True)
class PromptFromTask(_transforms.DataTransformFn):
    def __call__(self, data):
        out = {k: v for k, v in data.items() if k not in ("task_index", "subtask_state", "episode_index", "frame_index")}
        if "prompt" not in out and "task_index" in data:
            out["prompt"] = PROMPTS[int(data["task_index"])]
        return out


@dataclasses.dataclass(frozen=True)
class CrossbotOpenpiData(_oc.DataConfigFactory):
    cache_root: str = ""
    split_file: str = ""

    def create(self, assets_dirs, model_config):
        base = self.create_base_config(assets_dirs, model_config)
        return dataclasses.replace(
            base,
            repack_transforms=_transforms.Group(inputs=[PromptFromTask()]),
            data_transforms=_transforms.Group(inputs=[_transforms.DeltaActions(list(DELTA_MASK))],
                                              outputs=[_transforms.AbsoluteActions(list(DELTA_MASK))]),
            model_transforms=_oc.ModelTransformFactory()(model_config),
            use_quantile_norm=True, action_sequence_keys=("actions",))


def make_config():
    root = os.path.expanduser(_env("PI05_ROOT", "~/Dhruv/pi05"))
    steps = int(_env("PI05_STEPS", "1000")); warm = min(int(_env("PI05_WARMUP", "50")), max(1, steps - 1))
    return _oc.TrainConfig(
        name=CONFIG_NAME, exp_name=_env("PI05_EXP", "smokeB"), project_name="crossbot-pi05",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=ACTION_HORIZON, action_dim=MODEL_ACTION_DIM,
                                   **({"paligemma_variant": "dummy", "action_expert_variant": "dummy"} if _env("PI05_VARIANT", "") == "dummy" else {})),
        weight_loader=(_wl.NoOpWeightLoader() if _env("PI05_INIT", "") == "none"
                       else _wl.CheckpointWeightLoader(_env("PI05_INIT", "gs://openpi-assets/checkpoints/pi05_base/params"))),
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=warm, peak_lr=1e-4, decay_steps=steps, decay_lr=1e-5),
        ema_decay=None,
        data=CrossbotOpenpiData(repo_id=ASSET_ID, assets=_oc.AssetsConfig(asset_id=ASSET_ID),
                                cache_root=os.path.expanduser(_env("PI05_CACHE", "~/Dhruv/pi05/cache/xarm_serve100")),
                                split_file=os.path.expanduser(_env("PI05_SPLIT", "~/Dhruv/data/crossbot-serve100-rgb/split_train44.json"))),
        seed=int(_env("PI05_SEED", "0")), batch_size=int(_env("PI05_BATCH", "16")), num_workers=int(_env("PI05_WORKERS", "2")),
        num_train_steps=steps, log_interval=int(_env("PI05_LOG", "25")), save_interval=int(_env("PI05_SAVE", "1000")),
        keep_period=int(_env("PI05_KEEP", "100000")), assets_base_dir=os.path.join(root, "assets"),
        checkpoint_base_dir=os.path.join(root, "checkpoints"), wandb_enabled=False,
        overwrite=_env("PI05_OVERWRITE", "1") == "1", resume=False,
        policy_metadata={"recipe": "plain openpi pi0.5", "prompts": list(PROMPTS), "fps": 15})
