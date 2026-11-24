"""CPU audit of the LiLa-WAM action path on recorded VALIDATION data (no GPU; run under nice/taskset).
Checks: (1) normalize -> denormalize round trip of recorded actions and states through the upstream VLAWrapper
(min/max from the run's stats file); (2) what the training target is (absolute joint targets, chunk a[t..t+L-1]) and
that it equals the recorded actions; (3) per-chunk-step error of sampled chunks vs recorded a[t+k], and vs a[t+k+s]
for shifts s (alignment); (4) the hold baseline; (5) a one-step denoise from t=0.9 (velocity quality near the data);
(6) fp32 CPU sampling vs the bf16 GPU validation number. Usage: audit_action_path.py <run_dir> <ckpt> [n_anchors]"""
import os, sys, json, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omegaconf import OmegaConf
from lila_data import make_cached_dataset, collate_fn, read_state_action
from models.model_runner import ModelFactory, VLAWrapper
import glob, h5py

run, ck = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 32
cfg = OmegaConf.load(os.path.join(run, "config.yaml")); out = {"run": run, "ckpt": ck}
L = int(cfg.common.action_chunk_size); H = int(cfg.common.action_execution_horizon)
am = ModelFactory.create_action_model(cfg, dino_hidden_size=1024, num_dino_layers=3, task_cond_dim=1024, patch_size=16)
sd = torch.load(os.path.join(run, ck), map_location="cpu", weights_only=False)["model_state_dict"]
am.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True); am.eval()
w = VLAWrapper(vision_encoder=torch.nn.Identity(), action_model=am, time_sampler="uniform", feat_layers=[-12, -8, -4],
               include_cls_register=True, num_register_tokens=4, device=torch.device("cpu"), dtype=torch.float32,
               norm_stats_path=cfg.dataset.norm_stats_path)
st = json.load(open(cfg.dataset.norm_stats_path))["robotwin2"]
out["stats"] = {"file": cfg.dataset.norm_stats_path, "keys_used": "robotwin2.action/state min,max (mean/std not used by LiLa-WAM)",
                "action_range": [round(b - a, 3) for a, b in zip(st["action"]["min"], st["action"]["max"])]}

# (1)+(2) round trip and target identity on all validation episodes
files = sorted(glob.glob(os.path.join(cfg.dataset.val_dir, "*", "demo_clean", "data", "*.hdf5")))
S, A = zip(*[read_state_action(p) for p in files]); S = torch.tensor(np.concatenate(S)).float(); A = torch.tensor(np.concatenate(A)).float()
an = w.normalize_action(A); sn = w.normalize_state(S)
out["roundtrip_action_max_abs"] = float((w.denormalize_action(an) - A).abs().max())
out["roundtrip_state_max_abs"] = float(((sn + 1) / 2 * (w.state_max - w.state_min).clamp(min=1e-6) + w.state_min - S).abs().max())
out["val_norm_action_outside_pm1_frac"] = float((an.abs() > 1.0).float().mean()); out["val_norm_action_absmax"] = float(an.abs().max())
out["action_minus_state_l1_mean"] = float((A - S).abs().mean())

ds = make_cached_dataset(cfg, cfg.dataset.val_dir, os.path.join(cfg.dataset.feature_root, "val"), val=True)
idx = np.linspace(0, len(ds) - 1, N).astype(int)
# target identity: dataset action_sequence == recorded actions a[t..t+L-1] (clamped at the episode end)
bad = 0
for i in idx[:8]:
    g = ds.valid_indices[i]; ep = ds.episode_metadata[np.searchsorted(ds._ep_end_bounds, g, side="right")]; t = int(g - ep["global_start"])
    _, a = read_state_action(ep["hdf5_path"]); tgt = a[[min(t + k, len(a) - 1) for k in range(L)]]
    bad += int(not np.allclose(ds[i]["action_sequence"].numpy(), tgt, atol=1e-6))
out["target_equals_recorded_a_t_plus_k"] = bad == 0

gen = torch.Generator().manual_seed(0); errs, errs_shift, hold, onestep = [], {s: [] for s in (-2, -1, 1, 2)}, [], []
t0 = time.time()
for b0 in range(0, N, 8):
    batch = collate_fn([ds[i] for i in idx[b0:b0 + 8]]); B = len(batch["state"])
    feats = [f.float() for f in batch["dino_cached"].view(torch.bfloat16).unbind(1)]
    q = w.normalize_state(batch["state"].float()); tc = batch["task_cond"].float()
    gt = batch["action_sequence"].float(); m = batch["action_mask"].float()
    x = torch.randn((B, L, gt.shape[-1]), generator=gen); ts = torch.linspace(0, 1, 11)
    with torch.no_grad():
        for i in range(10):
            v = am(t=ts[i].expand(B), noisy_actions=x, qpos_history=q, dino_features_list=feats, task_cond=tc)["final_pred"]
            x = x + v * (ts[i + 1] - ts[i])
        pred = w.denormalize_action(x)
        x1 = w.normalize_action(gt); x0 = torch.randn(x1.shape, generator=gen); tt = 0.9
        xt = (1 - tt) * x0 + tt * x1
        v = am(t=torch.full((B,), tt), noisy_actions=xt, qpos_history=q, dino_features_list=feats, task_cond=tc)["final_pred"]
        one = w.denormalize_action(xt + (1 - tt) * v)
    errs.append(((pred - gt).abs() * m[..., None]).sum(0) / m.sum(0).clamp(min=1)[:, None])
    onestep.append(((one - gt).abs()[:, :H] * m[:, :H, None]).sum((0, 1)) / m[:, :H].sum())
    hold.append(((batch["state"].float().reshape(B, 1, -1) - gt).abs()[:, :H] * m[:, :H, None]).sum((0, 1)) / m[:, :H].sum())
    for s in errs_shift:
        lo, hi = max(0, -s), min(H, L - s)
        e = (pred[:, lo:hi] - gt[:, lo + s:hi + s]).abs() * (m[:, lo:hi] * m[:, lo + s:hi + s])[..., None]
        errs_shift[s].append(e.sum((0, 1)) / (m[:, lo:hi] * m[:, lo + s:hi + s]).sum())
E = torch.stack(errs).mean(0)            # (L, D)
out["cpu_fp32_sampled_l1_exec_mean"] = float(E[:H].mean())
out["cpu_fp32_sampled_l1_by_k"] = [round(float(x), 4) for x in E.mean(1)]
out["cpu_fp32_sampled_l1_exec_by_dim"] = [round(float(x), 4) for x in E[:H].mean(0)]
out["shift_test_l1_exec_mean"] = {str(s): round(float(torch.stack(v).mean()), 4) for s, v in errs_shift.items()} | {"0": round(float(E[:H].mean()), 4)}
out["hold_baseline_l1_exec_mean"] = float(torch.stack(hold).mean())
out["one_step_denoise_from_t0.9_l1_exec_mean"] = float(torch.stack(onestep).mean())
out["n_anchors"] = int(N); out["seconds"] = round(time.time() - t0, 1)
print("AUDIT " + json.dumps(out))
