"""Throughput benchmark for LiLa-WAM training on this machine: GPU step time at several batch sizes (synthetic
tensors, so no loader), split into frozen DINOv3 features vs trainable forward/backward, plus data-loader throughput."""
import sys, os, time, json, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from lila_data import make_dataset, collate_fn
from models.model_runner import ModelFactory, VLAWrapper
from train import build_train_config_from_yaml
cfg = OmegaConf.load(sys.argv[1]); out = {}
dev = torch.device("cuda"); dt = torch.bfloat16
vis, h, nreg, patch = ModelFactory.create_vision_encoder(cfg.model.vision_encoder.checkpoint_path, dt, dev)
am = ModelFactory.create_action_model(cfg, dino_hidden_size=h, num_dino_layers=3, task_cond_dim=h, patch_size=patch).to(dev)
w = VLAWrapper(vision_encoder=vis, action_model=am, time_sampler="logit_normal", feat_layers=list(cfg.model.vision_encoder.feat_layers),
               include_cls_register=True, num_register_tokens=nreg, device=dev, dtype=dt, norm_stats_path=cfg.dataset.norm_stats_path,
               train_config=build_train_config_from_yaml(cfg), future_feat_target_layer=-4)
opt = torch.optim.AdamW(am.parameters(), lr=1e-4)
W, H = tuple(cfg.dataset.image_size); L = int(cfg.common.action_chunk_size); D = int(cfg.common.action_dim); S = int(cfg.common.state_dim)
for B in [int(x) for x in sys.argv[2].split(",")]:
    b = {"pixel_values": torch.randn(B, 3, H, W), "future_pixel_values": torch.randn(B, 3, H, W), "action_sequence": torch.randn(B, L, D),
         "state": torch.randn(B, 1, S), "task_cond": torch.randn(B, h), "action_mask": torch.ones(B, L, dtype=torch.bool)}
    torch.cuda.reset_peak_memory_stats()
    for i in range(13):
        if i == 3:
            torch.cuda.synchronize(); t0 = time.time()
        with torch.autocast("cuda", dtype=dt):
            loss, _ = w(b)
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize(); step = (time.time() - t0) / 10
    with torch.no_grad():
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(5):
            w.get_vision_features(b["pixel_values"]); w.get_future_target_features(b["future_pixel_values"])
        torch.cuda.synchronize(); dino = (time.time() - t0) / 5
    out[B] = {"step_s": round(step, 3), "samples_per_s": round(B / step, 1), "dino_2x_s": round(dino, 3), "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
    print(B, out[B], flush=True)
ds = make_dataset(cfg, cfg.dataset.dataset_dir)
dl = DataLoader(ds, batch_size=64, shuffle=True, num_workers=int(cfg.system.num_workers), collate_fn=collate_fn, drop_last=True)
it = iter(dl); next(it); t0 = time.time(); n = 0
for _ in range(15):
    next(it); n += 64
out["loader_samples_per_s"] = round(n / (time.time() - t0), 1)
print(json.dumps(out))
