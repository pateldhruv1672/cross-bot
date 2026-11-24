import os, sys, json, copy
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch, numpy as np
torch.set_num_threads(4)
sys.path.insert(0, os.path.expanduser("~/Dhruv/wt/wam/tools/wam"))
from omegaconf import OmegaConf
import train_lila as TL
from lila_data import make_cached_dataset, collate_fn
from models.model_runner import ModelFactory
from action_space import ActionSpace
out = {}
for target, norm in (("absolute", "minmax"), ("delta_state", "p1p99"), ("delta_state", "std")):
    cfg = OmegaConf.load(os.path.expanduser("~/Dhruv/wt/wam/tools/wam/configs/xarm_serve100_t25.yaml"))
    cfg.action_space.target = target; cfg.action_space.norm = norm
    am = ModelFactory.create_action_model(cfg, dino_hidden_size=1024, num_dino_layers=3, task_cond_dim=1024, patch_size=16)
    w = TL.CachedVLAWrapper(vision_encoder=torch.nn.Identity(), action_model=am, time_sampler="logit_normal", feat_layers=[-12, -8, -4],
        include_cls_register=True, num_register_tokens=4, device=torch.device("cpu"), dtype=torch.float32,
        norm_stats_path=cfg.dataset.norm_stats_path, train_config=TL.build_train_config_from_yaml(cfg), future_feat_target_layer=-4)
    if not (target == "absolute" and norm == "minmax"):
        w.space = ActionSpace(cfg, cfg.dataset.norm_stats_path)
    ds = make_cached_dataset(cfg, cfg.dataset.val_dir, os.path.join(cfg.dataset.feature_root, "val"), val=True, max_episodes=1)
    b = collate_fn([ds[i] for i in (0, 50)])
    b["dino_cached"] = b["dino_cached"]  # bf16 bits; converted in the wrapper
    torch.manual_seed(0)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        loss, info = w(b)
    q = b["state"].float()
    enc = w.encode_(b["action_sequence"].float(), q); dec = w.decode_(enc, q)
    g = torch.Generator().manual_seed(0)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        pred = TL.sample_chunk(w, am, b, 2, g)
    out[f"{target}/{norm}"] = {"loss": round(float(loss), 4), "finite": bool(torch.isfinite(loss)), "wrapper_roundtrip": float((dec - b["action_sequence"]).abs().max()),
                               "sample_shape": list(pred.shape), "space": None if w.space is None else w.space.describe()["stats_key"]}
print("PATH_TEST " + json.dumps(out))
