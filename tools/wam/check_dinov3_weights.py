"""Check the transformers-format DINOv3 ViT-L/16 copy against timm's independently converted release.
Same images through both (fp32), compare final-norm token features (CLS + 4 registers + patches)."""
import json, sys, glob, os, numpy as np, torch, h5py, cv2, timm
from transformers import AutoModel
W = os.path.expanduser("~/Dhruv/wam/weights")
dev = "cuda"
hf = AutoModel.from_pretrained(f"{W}/dinov3-vitl16-pretrain-lvd1689m", torch_dtype=torch.float32).to(dev).eval()
res = {"hf_class": type(hf).__name__, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
imgs = []
for p in sorted(glob.glob(sys.argv[1] + "/*/*/demo_clean/data/*.hdf5"))[:4]:
    with h5py.File(p) as f:
        ds = f["observation/mosaic3/rgb"]
        for i in (0, len(ds) // 2):
            imgs.append(cv2.imdecode(np.frombuffer(ds[i], np.uint8), cv2.IMREAD_COLOR))
mean = np.array([0.485, 0.456, 0.406], np.float32); std = np.array([0.229, 0.224, 0.225], np.float32)
def prep(a): return torch.from_numpy(((a.astype(np.float32) / 255 - mean) / std).transpose(0, 3, 1, 2)).to(dev)
for name, hw in (("mosaic_768x144", (144, 768)), ("square_224", (224, 224))):
    x = prep(np.stack([cv2.resize(a, (hw[1], hw[0]), interpolation=cv2.INTER_AREA) for a in imgs]))
    tm = timm.create_model("vit_large_patch16_dinov3.lvd1689m", pretrained=True, img_size=hw, num_classes=0,
                           pretrained_cfg_overlay=dict(file=f"{W}/timm_vit_large_patch16_dinov3.lvd1689m/model.safetensors")).to(dev).eval()
    with torch.no_grad():
        a = hf(pixel_values=x).last_hidden_state
        b = tm.forward_features(x)
    d = (a - b).abs()
    res[name] = {"shape_hf": list(a.shape), "shape_timm": list(b.shape), "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
                 "feature_abs_mean": float(a.abs().mean()), "cls_cosine_min": float(torch.nn.functional.cosine_similarity(a[:, 0], b[:, 0]).min()),
                 "patch_cosine_min": float(torch.nn.functional.cosine_similarity(a[:, 5:], b[:, 5:], dim=-1).min())}
    del tm
# bf16 forward as used in training, timing
hb = AutoModel.from_pretrained(f"{W}/dinov3-vitl16-pretrain-lvd1689m", torch_dtype=torch.bfloat16).to(dev).eval()
x = torch.randn(32, 3, 144, 768, device=dev, dtype=torch.bfloat16)
import time
with torch.no_grad():
    o = hb(pixel_values=x, output_hidden_states=True); torch.cuda.synchronize(); t = time.time()
    for _ in range(3): o = hb(pixel_values=x, output_hidden_states=True)
    torch.cuda.synchronize()
res["bf16_forward_b32_ms"] = round((time.time() - t) / 3 * 1e3, 1); res["n_hidden_states"] = len(o.hidden_states)
res["config"] = {k: getattr(hb.config, k, None) for k in ("hidden_size", "num_hidden_layers", "num_register_tokens", "patch_size")}
print(json.dumps(res, indent=1))
