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


def _stream_checkpoint_saves(chunk_gb=float(os.environ.get("PI05_SAVE_CHUNK_GB", "2"))):
    """orbax copies the whole train state (params + AdamW moments, ~38 GB for pi0.5) to host memory before writing.
    On the Spark CPU and GPU share one 121 GiB memory, so that copy doubles the footprint and the kernel OOM-killed
    the first smoke run at its step-40 save. Limit the device->host transfer to chunk_gb at a time and skip the pinned
    host staging buffer."""
    import functools
    import orbax.checkpoint as ocp
    cls = ocp.PyTreeCheckpointHandler   # patch defaults in place (orbax checks the class identity when wrapping handlers)
    if getattr(cls.__init__, "_crossbot_stream", False):
        return
    orig = cls.__init__

    @functools.wraps(orig)
    def __init__(self, *a, **k):
        k.setdefault("save_device_host_concurrent_gb", max(1, int(chunk_gb)))   # orbax 0.12 keyword
        k.setdefault("enable_pinned_host_transfer", False)
        orig(self, *a, **k)
    __init__._crossbot_stream = True
    cls.__init__ = __init__


def _params_only_checkpoints():
    """Save only the inference parameters (+ norm stats / FAST tokenizer assets) unless PI05_SAVE_TRAIN_STATE=1.
    Writing the AdamW moments as well needs a ~38 GB host copy next to the ~51 GB device state, which swapped the
    Spark (unified memory) in the second smoke. Consequence: runs cannot resume from a checkpoint (documented)."""
    if os.environ.get("PI05_SAVE_TRAIN_STATE", "0") == "1":
        return
    from b1k.training import checkpoints as C
    import openpi.shared.array_typing as at

    def save_state(checkpoint_manager, state, data_loader, step):
        import jax, jax.numpy as jnp
        with at.disable_typechecking():
            _, params = C._split_params(state)
        # The policy loads params as bfloat16 anyway (b1k create_trained_policy), so store them in bfloat16: half the
        # host copy (6.4 GB instead of 12.7 GB) and half the disk.
        params = jax.tree.map(lambda x: x.astype(jnp.bfloat16) if hasattr(x, "dtype") and x.dtype == jnp.float32 else x, params)
        cb = _ORIG_SAVE["assets_fn"](checkpoint_manager, state, data_loader)
        checkpoint_manager.save(step, {"assets": cb, "params": {"params": params}})
        checkpoint_manager.wait_until_finished()   # free the host copy before the next step
        del params
    C.save_state = save_state


_ORIG_SAVE = {}


def _assets_callback(checkpoint_manager, state, data_loader):
    """The 'assets' callback of upstream save_state (norm stats + FAST tokenizer), rebuilt by calling upstream with a
    manager stub that captures the items instead of saving them."""
    from b1k.training import checkpoints as C
    captured = {}

    class _Stub:
        directory = checkpoint_manager.directory

        def save(self, step, items):
            captured.update(items)
    _ORIG_SAVE["upstream"](_Stub(), state, data_loader, 0)
    return captured["assets"]


if __name__ == "__main__":
    _stream_checkpoint_saves()
    from b1k.training import checkpoints as _C
    _ORIG_SAVE["upstream"] = _C.save_state; _ORIG_SAVE["assets_fn"] = _assets_callback
    _params_only_checkpoints()
    _dl.create_behavior_data_loader = create_crossbot_data_loader
    cfg = make_config()
    print(json.dumps({"config": cfg.name, "exp": cfg.exp_name, "steps": cfg.num_train_steps, "batch": cfg.batch_size,
                      "flow_samples": cfg.num_flow_samples, "ckpt_dir": str(cfg.checkpoint_dir), "assets": str(cfg.assets_dirs)}), flush=True)
    mod = runpy.run_path(os.path.join(default_rlc_root(), "scripts", "train.py"), run_name="rlc_train")
    mod["_data_loader"].create_behavior_data_loader = create_crossbot_data_loader
    g = mod["main"].__globals__          # the live module namespace (run_path returns a copy)
    _load = g["_load_weights_and_validate"]

    def _load_to_device(loader, params_shape):
        # Upstream keeps the restored pi05_base (12.5 GB, host numpy) alive through train-state init and the first
        # compile; on the Spark's unified memory that host copy is what pushed the full fine-tune (params + EMA +
        # AdamW) over. Move it to the device instead: init donates it, so nothing is duplicated.
        import gc, jax, jax.numpy as jnp
        p = jax.tree.map(jnp.asarray, _load(loader, params_shape)); gc.collect()
        return p
    g["_load_weights_and_validate"] = _load_to_device
    if os.environ.get("PI05_MEMDIAG") == "1":
        _init = g["init_train_state"]

        def _init_diag(*a, **k):
            import collections, jax
            out = _init(*a, **k)
            by = collections.Counter()
            for x in jax.live_arrays():
                by[str(x.dtype)] += x.nbytes
            print("MEMDIAG " + json.dumps({"live_GB": {d: round(b / 2**30, 2) for d, b in by.items()},
                                           "n_live": len(jax.live_arrays()), "stats": {k2: round(v / 2**30, 2) for k2, v in (jax.devices()[0].memory_stats() or {}).items() if "bytes" in k2}}), flush=True)
            return out
        g["init_train_state"] = _init_diag
    mod["main"](cfg)
