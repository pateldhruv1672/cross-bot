"""Round-trip and range report for every action_space option on VALIDATION data (CPU only).
For target in {absolute, delta_state} x norm in {minmax, std, p1p99}: encode the recorded action chunks
(a[t..t+L-1] with the dataset's end-of-episode clamping) with the recorded state, decode, compare (should be ~0);
report per-dim ranges of the normalized target and one normalized unit in the action's units (rad for joints).
Usage: check_action_space.py <config> <stats_v2> [max_val_episodes]"""
import glob, json, os, sys, copy
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np, torch
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omegaconf import OmegaConf
from lila_data import read_state_action
from action_space import ActionSpace
from compute_stats import delta_targets

cfg = OmegaConf.load(sys.argv[1]); stats2 = sys.argv[2]; nmax = int(sys.argv[3]) if len(sys.argv) > 3 else 0
L = int(cfg.common.action_chunk_size)
files = sorted(glob.glob(os.path.join(cfg.dataset.val_dir, "*", "demo_clean", "data", "*.hdf5")))[: nmax or None]
A, S = [], []
for p in files:
    s, a = read_state_action(p); T = len(a)
    idx = np.minimum(np.arange(T)[:, None] + np.arange(L)[None], T - 1)
    A.append(a[idx]); S.append(s[:, None])
A = torch.tensor(np.concatenate(A)); S = torch.tensor(np.concatenate(S))   # (N, L, D) float64, (N, 1, S)
out = {"val_episodes": len(files), "chunks": int(A.shape[0]), "chunk": L, "options": {}}
for target in ("absolute", "delta_state"):
    for norm in ("minmax", "std", "p1p99"):
        c = copy.deepcopy(cfg); c.action_space.target = target; c.action_space.norm = norm; c.action_space.stats_path = stats2
        sp_ = ActionSpace(c, cfg.dataset.norm_stats_path)
        z = sp_.encode(A, S); back = sp_.decode(z, S); zs = sp_.norm_state(S)
        zf = z.reshape(-1, z.shape[-1])
        out["options"][f"{target}/{norm}"] = {
            "stats_key": sp_.stats_key,
            "roundtrip_max_abs": float((back - A).abs().max()),
            "unit_rad_per_dim": [round(u, 4) for u in sp_.unit()],
            "norm_target_min": [round(float(x), 3) for x in zf.min(0).values], "norm_target_max": [round(float(x), 3) for x in zf.max(0).values],
            "norm_target_p01": [round(float(x), 3) for x in torch.quantile(zf[::7].float(), 0.01, dim=0)],
            "norm_target_p99": [round(float(x), 3) for x in torch.quantile(zf[::7].float(), 0.99, dim=0)],
            "frac_outside_pm1": round(float((zf.abs() > 1).double().mean()), 4), "frac_outside_pm3": round(float((zf.abs() > 3).double().mean()), 5),
            "state_norm_absmax": round(float(zs.abs().max()), 3)}
# raw delta range on validation (what delta_state removes)
didx = list(cfg.action_space.delta_state_index)
D = np.concatenate([delta_targets(*read_state_action(p), didx, L) for p in files])
out["val_delta_raw_min"] = [round(float(x), 3) for x in D.min(0)]; out["val_delta_raw_max"] = [round(float(x), 3) for x in D.max(0)]
print("ACTION_SPACE_CHECK " + json.dumps(out))
