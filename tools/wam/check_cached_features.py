"""Cached DINOv3 features (precompute_dino_features.py) vs live features computed by the upstream wrapper from the
same converted images: same anchors, compare model inputs and future targets."""
import sys, os, json, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omegaconf import OmegaConf
from lila_data import make_dataset, make_cached_dataset, collate_fn
from models.model_runner import ModelFactory, VLAWrapper
cfg = OmegaConf.load(sys.argv[1]); froot = sys.argv[2]; cfg.dataset.image_aug = False
dev = torch.device("cuda"); dt = torch.bfloat16
vis, h, nreg, patch = ModelFactory.create_vision_encoder(cfg.model.vision_encoder.checkpoint_path, dt, dev)
w = VLAWrapper(vision_encoder=vis, action_model=torch.nn.Identity(), time_sampler="uniform", feat_layers=list(cfg.model.vision_encoder.feat_layers),
               include_cls_register=True, num_register_tokens=nreg, device=dev, dtype=dt, norm_stats_path=cfg.dataset.norm_stats_path,
               future_feat_target_layer=cfg.model.future_feat.target_layer)
live = make_dataset(cfg, cfg.dataset.dataset_dir, max_episodes=1); cached = make_cached_dataset(cfg, cfg.dataset.dataset_dir, os.path.join(froot, "train"), max_episodes=1)
assert len(live) == len(cached)
idx = [0, 7, len(live) // 2, len(live) - 1]
bl = collate_fn([live[i] for i in idx]); bc = collate_fn([cached[i] for i in idx])
with torch.no_grad():
    fl = torch.stack(w.get_vision_features(bl["pixel_values"]), 1); ff = w.get_future_target_features(bl["future_pixel_values"])
fc = bc["dino_cached"].to(dev).view(torch.bfloat16); fu = bc["future_cached"].to(dev).view(torch.bfloat16)
r = {"anchors": idx, "feat_shape": list(fc.shape), "future_shape": list(fu.shape),
     "feat_max_abs_diff": float((fl.float() - fc.float()).abs().max()), "feat_rel_mean_abs_diff": float((fl.float() - fc.float()).abs().mean() / fl.float().abs().mean()),
     "future_max_abs_diff": float((ff.float() - fu.float()).abs().max()), "future_rel_mean_abs_diff": float((ff.float() - fu.float()).abs().mean() / ff.float().abs().mean()),
     "state_equal": bool(torch.equal(bl["state"], bc["state"])), "action_equal": bool(torch.equal(bl["action_sequence"], bc["action_sequence"])),
     "mask_equal": bool(torch.equal(bl["action_mask"], bc["action_mask"])), "task_cond_equal": bool(torch.equal(bl["task_cond"], bc["task_cond"]))}
r["per_anchor_rel"] = [round(float((fl[i].float() - fc[i].float()).abs().mean() / fl[i].float().abs().mean()), 5) for i in range(len(idx))]
r["per_anchor_pixel_equal_to_hdf5"] = []
import h5py, cv2
from lila_data import _decode
for i, a in enumerate(idx):
    g = live.valid_indices[a]; ep = live.episode_metadata[np.searchsorted(live._ep_end_bounds, g, side="right")]
    r["per_anchor_pixel_equal_to_hdf5"].append([ep["hdf5_path"].split("/")[-1], int(g - ep["global_start"])])
# same images through the vision encoder one at a time
with torch.no_grad():
    single = torch.cat([torch.stack(w.get_vision_features(bl["pixel_values"][i:i + 1]), 1) for i in range(len(idx))])
r["single_vs_batch4_rel"] = round(float((single.float() - fl.float()).abs().mean() / fl.float().abs().mean()), 5)
r["single_vs_cache_rel"] = round(float((single.float() - fc.float()).abs().mean() / fc.float().abs().mean()), 5)
print("CACHE_CHECK", json.dumps(r))
