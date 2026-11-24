"""Precompute the frozen DINOv3 features LiLa-WAM consumes, once per frame, so training skips the two ViT-L forwards
per sample (~55% of the step on the GB10). Stored exactly as the model receives them: bf16 hidden states of
model.vision_encoder.feat_layers (CLS + registers + patches), raw bf16 bits in uint16 .npy (lossless).
The future-feature target (layer model.future_feat.target_layer, patch tokens) is read from the same file when that
layer is one of feat_layers. Image augmentation must be off when training from cached features.
  <feat_root>/<split>/<task>/episode_XXXX.npy   shape (T, n_layers, 1 + registers + patches, hidden)
"""
import argparse, glob, json, os, sys, time
import numpy as np, torch, h5py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omegaconf import OmegaConf
from lila_data import _decode, LILA_ROOT  # noqa: F401
from models.model_runner import ModelFactory

MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--feat-root", required=True)
ap.add_argument("--batch", type=int, default=64); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
cfg = OmegaConf.load(a.config); cam = list(cfg.dataset.camera_names)[0]; W, H = tuple(cfg.dataset.image_size)
layers = list(cfg.model.vision_encoder.feat_layers)
dev = torch.device("cuda"); vis, hdim, nreg, patch = ModelFactory.create_vision_encoder(cfg.model.vision_encoder.checkpoint_path, torch.bfloat16, dev)
files = []
for split, root in (("train", cfg.dataset.dataset_dir), ("val", cfg.dataset.val_dir)):
    files += [(split, p) for p in sorted(glob.glob(os.path.join(root, "*", "demo_clean", "data", "*.hdf5")))]
if a.limit:
    files = files[: a.limit]
t0 = time.time(); nfr = 0
for i, (split, p) in enumerate(files):
    task = p.split(os.sep)[-4]
    dst = os.path.join(a.feat_root, split, task, os.path.basename(p).replace(".hdf5", ".npy"))
    if os.path.exists(dst):
        continue
    with h5py.File(p) as f:
        imgs = [_decode(b) for b in f["observation"][cam]["rgb"][:]]
    T = len(imgs); N = 1 + nreg + (H // patch) * (W // patch)
    os.makedirs(os.path.dirname(dst), exist_ok=True); tmp = dst + ".tmp.npy"
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint16, shape=(T, len(layers), N, hdim))
    for s in range(0, T, a.batch):
        x = np.stack([((im.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1) for im in imgs[s:s + a.batch]])
        with torch.no_grad():
            hs = vis(pixel_values=torch.from_numpy(x).to(dev, torch.bfloat16), output_hidden_states=True, return_dict=True).hidden_states
            fe = torch.stack([hs[l] for l in layers], 1)            # (b, n_layers, N, hidden) bf16
        mm[s:s + len(x)] = fe.contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
    mm.flush(); del mm; os.replace(tmp, dst); nfr += T
    if i % 20 == 0 or i == len(files) - 1:
        print(json.dumps({"done": i + 1, "of": len(files), "frames": nfr, "fps": round(nfr / (time.time() - t0), 1)}), flush=True)
json.dump({"config": a.config, "feat_layers": layers, "dtype": "bf16 bits as uint16", "image_wh": [W, H], "camera": cam,
           "dinov3": cfg.model.vision_encoder.checkpoint_path, "files": len(files)}, open(os.path.join(a.feat_root, "meta.json"), "w"), indent=1)
print("PRECOMPUTE_DONE", nfr, round(time.time() - t0, 1))
