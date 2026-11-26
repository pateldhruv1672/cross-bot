"""Train screening arm B (plain openpi pi0.5 recipe, see crossbot_pi05/openpi_plain.py) with openpi's own
scripts/train.py main(), unchanged except: our data loader, and the same memory fixes as tools/pi05/train.py
(pi05_base moved to the device before init; params-only bfloat16 checkpoints, streamed device-to-host).
    cd <repo> && PI05_EXP=<name> PI05_STEPS=<n> <rlc venv>/bin/python tools/pi05/train_openpi.py"""
import json, os, runpy, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crossbot_pi05 import default_rlc_root, install_rlc
install_rlc()
from crossbot_pi05 import openpi_plain as OP  # noqa: E402
from crossbot_pi05.data import CrossbotPi05Dataset  # noqa: E402
import openpi.training.data_loader as _dl  # noqa: E402
import openpi.training.checkpoints as _ck  # noqa: E402
import train as _rlc_train  # noqa: E402  (tools/pi05/train.py: shared checkpoint streaming helper)


def create_data_loader(config, *, sharding=None, shuffle=False, num_batches=None, skip_norm_stats=False, framework="jax"):
    import jax
    data_config = config.data.create(config.assets_dirs, config.model)
    sp = json.load(open(config.data.split_file))
    ds = _dl.transform_dataset(CrossbotPi05Dataset(config.data.cache_root, "train", sp["train_all"]), data_config, skip_norm_stats=skip_norm_stats)
    loader = _dl.TorchDataLoader(ds, local_batch_size=config.batch_size // jax.process_count(), sharding=sharding, shuffle=shuffle,
                                 num_batches=num_batches, num_workers=config.num_workers, seed=config.seed or 0)
    return _dl.DataLoaderImpl(data_config, loader)


def save_state(checkpoint_manager, state, data_loader, step):
    import jax, jax.numpy as jnp
    import openpi.shared.array_typing as at
    captured = {}

    class _Stub:
        directory = checkpoint_manager.directory

        def save(self, s, items):
            captured.update(items)
    _ORIG(_Stub(), state, data_loader, 0)          # upstream builds the assets callback (norm stats)
    with at.disable_typechecking():
        _, params = _ck._split_params(state)
    params = jax.tree.map(lambda x: x.astype(jnp.bfloat16) if hasattr(x, "dtype") and x.dtype == jnp.float32 else x, params)
    checkpoint_manager.save(step, {"assets": captured["assets"], "params": {"params": params}})
    checkpoint_manager.wait_until_finished(); del params


if __name__ == "__main__":
    cfg = OP.make_config()
    nd = cfg.assets_dirs / OP.ASSET_ID
    if not (nd / "norm_stats.json").exists():
        rlc = os.path.join(os.path.expanduser(os.environ.get("PI05_ROOT", "~/Dhruv/pi05")), "assets", "crossbot_pi05_coffee", OP.ASSET_ID)
        OP.write_openpi_norm_stats(rlc, str(nd))
    print(json.dumps({"config": cfg.name, "exp": cfg.exp_name, "steps": cfg.num_train_steps, "batch": cfg.batch_size,
                      "ckpt_dir": str(cfg.checkpoint_dir), "assets": str(cfg.assets_dirs)}), flush=True)
    _rlc_train._stream_checkpoint_saves()
    _dl.create_data_loader = create_data_loader
    _ORIG = _ck.save_state; _ck.save_state = save_state
    mod = runpy.run_path(os.path.join(default_rlc_root(), "openpi", "scripts", "train.py"), run_name="openpi_train")
    g = mod["main"].__globals__
    _load = g["_load_weights_and_validate"]

    def _load_to_device(loader, params_shape):
        import gc, jax, jax.numpy as jnp
        p = jax.tree.map(jnp.asarray, _load(loader, params_shape)); gc.collect()
        return p
    g["_load_weights_and_validate"] = _load_to_device
    g["_data_loader"].create_data_loader = create_data_loader
    g["_checkpoints"].save_state = save_state
    mod["main"](cfg)
