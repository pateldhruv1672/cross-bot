"""Train pi0.5 with the RLC (BEHAVIOR Challenge 2025 winner) recipe on the xArm coffee skills.

Runs upstream RLC scripts/train.py main() unchanged (model init from pi05_base, correlated-noise flow matching with
15 action-expert samples per VLM pass, FAST auxiliary loss, stage loss, KV transform, EMA, orbax checkpoints); only
the data loader is replaced with ours.
    cd <repo> && PI05_EXP=<name> PI05_STEPS=<n> <rlc venv>/bin/python tools/pi05/train.py"""
import json, os, runpy, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crossbot_pi05 import install_rlc, default_rlc_root
install_rlc()
from crossbot_pi05.config import make_config  # noqa: E402
from crossbot_pi05.data import CrossbotPi05Dataset  # noqa: E402
from b1k.training import data_loader as _dl  # noqa: E402


def create_crossbot_data_loader(config, *, sharding=None, shuffle=False, num_batches=None, skip_norm_stats=False, split="train"):
    import jax
    data_config = config.data.create(config.assets_dirs, config.model)
    sp = json.load(open(config.data.split_file))
    eps = sp["train_all"] if split == "train" else sp["val_all"]
    ds = CrossbotPi05Dataset(config.data.cache_root, split, eps)
    ds = _dl.transform_dataset(ds, data_config, skip_norm_stats=skip_norm_stats)
    loader = _dl.TorchDataLoader(ds, local_batch_size=config.batch_size // jax.process_count(), sharding=sharding, shuffle=shuffle,
                                 num_batches=num_batches, num_workers=config.num_workers, seed=config.seed or 0)
    return _dl.DataLoaderImpl(data_config, loader)


if __name__ == "__main__":
    _dl.create_behavior_data_loader = create_crossbot_data_loader
    cfg = make_config()
    print(json.dumps({"config": cfg.name, "exp": cfg.exp_name, "steps": cfg.num_train_steps, "batch": cfg.batch_size,
                      "flow_samples": cfg.num_flow_samples, "ckpt_dir": str(cfg.checkpoint_dir), "assets": str(cfg.assets_dirs)}), flush=True)
    mod = runpy.run_path(os.path.join(default_rlc_root(), "scripts", "train.py"), run_name="rlc_train")
    mod["_data_loader"].create_behavior_data_loader = create_crossbot_data_loader
    mod["main"](cfg)
