"""Layer-wise diagnosis of an OpenJEPA LeWM skill run (offline, read-only on run data).

Layers: A pixels (sim vs recorded frame of the same scene), B encoder grounding (ridge probes per ViT block -> arm joints,
gripper, progress), C goal cost along expert trajectories, D predictor action sensitivity (true vs zero vs shuffled vs
random actions), E planning objective (rank of the expert's real next actions among random candidates), F execution
(commanded per-frame deltas in Isaac vs the training data).
Usage: python diagnose.py --ckpt <dir> --weights last.pt --data s1.npz --run <harness run dir> --scene 740 --out <dir>"""
import argparse, glob, json, os, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.environ.get("OPENJEPA_SRC", os.path.expanduser("~/Dhruv/ext/OpenJEPA")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from openjepa.wm.lewm import LeWM, LeWMConfig
from train import frame_actions

ap = argparse.ArgumentParser()
for k in ("ckpt", "data", "run", "out"): ap.add_argument("--" + k, required=True)
ap.add_argument("--weights", default="last.pt"); ap.add_argument("--scene", type=int, required=True); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); DEV = "cuda"; torch.manual_seed(0); rng = np.random.default_rng(0)
meta = json.load(open(os.path.join(a.ckpt, "meta.json"))); FS, K, SK = meta["frameskip"], meta["history"], meta["skill"]
model = LeWM(LeWMConfig(**meta["config"])).to(DEV).eval(); model.load_state_dict(torch.load(os.path.join(a.ckpt, a.weights), map_location=DEV))
M = np.array(meta["action_stats"]["mean"], np.float32); SD = np.array(meta["action_stats"]["std"], np.float32); ARM = meta["arm_dims"]; GRIP = meta["grip_dim"]
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)
d = dict(np.load(a.data)); fa = frame_actions(d["state"], d["action"], SK); fan = (fa - M) / SD
R = {"ckpt": a.ckpt, "weights": a.weights, "scene": a.scene}


def resize_sim(img):  # identical to server.py
    x = torch.from_numpy(np.ascontiguousarray(img[..., :3])).permute(2, 0, 1)[None].float()
    return F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False).round().clamp(0, 255).to(torch.uint8)[0].permute(1, 2, 0).numpy()


@torch.no_grad()
def encode_layers(frames, bs=256):
    enc = model.encoder; layers = [[] for _ in range(len(enc.blocks) + 1)]; zs = []
    for i in range(0, len(frames), bs):
        x = (torch.from_numpy(frames[i:i + bs]).to(DEV).permute(0, 3, 1, 2).float() / 255.0 - MEAN) / STD
        h = enc.patch_embed(x).flatten(2).transpose(1, 2)
        h = torch.cat([enc.cls_token.expand(h.size(0), -1, -1), h], 1) + enc.pos_embed
        layers[0].append(h[:, 0].float().cpu())
        for j, blk in enumerate(enc.blocks):
            h = blk(h); layers[j + 1].append(h[:, 0].float().cpu())
        zs.append(model.projector(enc.norm(h[:, 0])).float().cpu())
    return [torch.cat(l).numpy() for l in layers], torch.cat(zs).numpy()


L_all, Z = encode_layers(d["frames"]); Zt = torch.from_numpy(Z).to(DEV)
eps = [dict(i=int(e), s=int(s), L=int(L), sp=str(sp), scene=int(sc)) for e, s, L, sp, sc in zip(d["ep_index"], d["ep_start"], d["ep_len"], d["ep_split"], d["ep_scene"])]
idx = {sp: np.concatenate([np.arange(e["s"], e["s"] + e["L"]) for e in eps if e["sp"] == sp]) for sp in ("train", "validation")}
prog = np.zeros(len(Z), np.float32)
for e in eps: prog[e["s"]:e["s"] + e["L"]] = np.linspace(0, 1, e["L"])
Y = np.concatenate([d["state"][:, ARM], d["state"][:, [GRIP]], prog[:, None]], 1); ynames = [f"j{k+1}" for k in range(7)] + ["gripper", "progress"]


def ridge(Xtr, Ytr, lam=10.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; X = (Xtr - mu) / sd; X1 = np.c_[X, np.ones(len(X))]
    W = np.linalg.solve(X1.T @ X1 + lam * np.eye(X1.shape[1]), X1.T @ Ytr); return lambda Xq: np.c_[(Xq - mu) / sd, np.ones(len(Xq))] @ W


def r2(y, p): return 1 - ((y - p) ** 2).sum(0) / (((y - y.mean(0)) ** 2).sum(0) + 1e-9)


# B: layer-wise grounding probes
tr, va = idx["train"][::2], idx["validation"]; probes = {}; Bres = []
feats = L_all + [Z]; fnames = [f"block{j}" for j in range(len(L_all))] + ["latent z"]
for n, Xf in zip(fnames, feats):
    p = ridge(Xf[tr], Y[tr]); s = r2(Y[va], p(Xf[va])); probes[n] = p
    Bres.append({"layer": n, **{k: round(float(v), 3) for k, v in zip(ynames, s)}, "arm_mean": round(float(s[:7].mean()), 3)})
R["B_probe_r2_validation"] = Bres

# A + sim grounding: recorded sim frames of the run
fr_files = sorted(glob.glob(os.path.join(a.run, "batch_*", "t*", "frames", "*.npz")))
steps = [json.loads(l) for l in open(glob.glob(os.path.join(a.run, "batch_*", "t*", "steps.jsonl"))[0])]
pol = [i for i, s in enumerate(steps) if str(s.get("phase", "")).startswith("policy")]
sel = pol[::5]
sim = np.stack([resize_sim(np.load(fr_files[i])["bird_eye_rgb"]) for i in sel])
Ls, Zs = encode_layers(sim)
ep = next(e for e in eps if e["scene"] == a.scene); dat0 = d["frames"][ep["s"]]; goal = Z[ep["s"] + ep["L"] - 1]
from PIL import Image
Image.fromarray(np.concatenate([sim[0], dat0, np.abs(sim[0].astype(int) - dat0.astype(int)).clip(0, 255).astype(np.uint8) * 3], 1)).save(os.path.join(a.out, "A_sim_vs_recorded_first_frame.png"))
other0 = np.array([Z[e["s"]] for e in eps if e["sp"] == "validation" and e["scene"] != a.scene])
step5 = np.concatenate([np.linalg.norm(Z[e["s"] + 5:e["s"] + e["L"]] - Z[e["s"]:e["s"] + e["L"] - 5], axis=1) for e in eps if e["sp"] == "validation"])
R["A_pixels_and_latent_gap"] = {"pixel_mean_abs_diff_0_255": round(float(np.abs(sim[0].astype(int) - dat0.astype(int)).mean()), 2),
    "latent_dist_sim0_vs_recorded0": round(float(np.linalg.norm(Zs[0] - Z[ep["s"]])), 3),
    "latent_dist_recorded0_vs_other_scene_starts_median": round(float(np.median(np.linalg.norm(other0 - Z[ep["s"]], axis=1))), 3),
    "latent_dist_5_frames_apart_median": round(float(np.median(step5)), 3),
    "goal_cost_sim_start": round(float(((Zs[0] - goal) ** 2).sum()), 2), "goal_cost_recorded_start": round(float(((Z[ep["s"]] - goal) ** 2).sum()), 2)}
qa = np.array([steps[i]["arms"]["left"]["q"] for i in sel]); ga = np.array([steps[i]["arms"]["left"]["gripper"] for i in sel])
simY = np.c_[qa, ga]; simB = []
for n, Xf in zip(fnames, Ls + [Zs]):
    pr = probes[n](Xf)[:, :8]; simB.append({"layer": n, "arm_joint_mae_rad": round(float(np.abs(pr[:, :7] - simY[:, :7]).mean()), 3), "arm_r2": round(float(r2(simY[:, :7], pr[:, :7]).mean()), 3)})
mae_va = {n: round(float(np.abs(probes[n](Xf[va])[:, :7] - Y[va, :7]).mean()), 3) for n, Xf in zip(fnames, feats)}
for row in simB: row["same_probe_mae_on_recorded_validation_rad"] = mae_va[row["layer"]]
R["B_probe_on_isaac_run_frames"] = simB
R["sim_trajectory"] = {"sim_t": [round(steps[i]["t_sim"], 2) for i in sel], "goal_cost": [round(float(((z - goal) ** 2).sum()), 2) for z in Zs],
                       "tcp_to_cup_m": [round(float(np.linalg.norm(np.array(steps[i]["arms"]["left"]["tcp_pos"]) - np.array(steps[i]["object_pose"]["pos"]))), 3) for i in sel],
                       "probe_j1_pred": [round(float(v), 3) for v in probes["latent z"](Zs)[:, 0]], "j1_true": [round(float(v), 3) for v in qa[:, 0]]}

# C: goal cost along expert trajectories (validation)
from scipy.stats import spearmanr
C = []; curves = []
for e in eps:
    if e["sp"] != "validation": continue
    zz = Z[e["s"]:e["s"] + e["L"]]; g = zz[-1]; c = ((zz - g) ** 2).sum(1)
    tcp = None
    C.append({"scene": e["scene"], "spearman_time_vs_cost": round(float(spearmanr(np.arange(len(c)), c)[0]), 3), "cost_start": round(float(c[0]), 2), "cost_max": round(float(c.max()), 2), "cost_at_25pct": round(float(c[len(c) // 4]), 2), "cost_at_50pct": round(float(c[len(c) // 2]), 2)})
    curves.append(np.interp(np.linspace(0, 1, 21), np.linspace(0, 1, len(c)), c).round(2).tolist())
R["C_goal_cost_on_expert_runs"] = C; R["C_mean_curve_21_points"] = np.mean(curves, 0).round(2).tolist()

# D + E: predictor action use and planning objective, windows fully inside validation episodes
H = 5; W = []
for e in eps:
    if e["sp"] != "validation": continue
    for t in range(0, e["L"] - FS * (K - 1 + H) - FS, 7): W.append((e, e["s"] + t))
rng.shuffle(W); W = W[:200]
def stepacts(s, n): return torch.from_numpy(np.stack([fan[s + FS * j: s + FS * (j + 1)].reshape(-1) for j in range(n)])).to(DEV)
D = {"true": [], "zero": [], "shuffled": [], "random": [], "copy_last": [], "effect_true_vs_zero": [], "true_motion": []}; Erank = []; Egain = []
with torch.no_grad():
    for wi, (e, s) in enumerate(W):
        fi = [s + FS * j for j in range(K + H)]; z = Zt[fi]; acts = stepacts(s, K - 1 + H)
        zh, ah, ap_ = z[None, :K], acts[None, :K - 1], acts[K - 1:]
        e2, s2 = W[(wi + 37) % len(W)]; sh = stepacts(s2, K - 1 + H)[K - 1:]
        cand = torch.stack([ap_, torch.zeros_like(ap_), sh, torch.randn_like(ap_)])
        out = model.rollout(zh, ah, cand)[:, -1]; tgt = z[-1]
        for k_, n in enumerate(["true", "zero", "shuffled", "random"]): D[n].append(float((out[k_] - tgt).pow(2).mean()))
        D["copy_last"].append(float((z[K - 1] - tgt).pow(2).mean())); D["effect_true_vs_zero"].append(float((out[0] - out[1]).pow(2).mean())); D["true_motion"].append(float((tgt - z[K - 1]).pow(2).mean()))
        g = Zt[e["s"] + e["L"] - 1]; rc = torch.randn(299, H, ap_.size(-1), device=DEV); allc = torch.cat([ap_[None], rc])
        cost = (model.rollout(zh, ah, allc)[:, -1] - g).pow(2).sum(-1)
        Erank.append(float((cost[1:] < cost[0]).float().mean()))
        best = int(cost.argmin()); real_gain = float((z[K - 1] - g).pow(2).sum() - (tgt - g).pow(2).sum())
        Egain.append({"model_pred_gain_expert": float((z[K - 1] - g).pow(2).sum() - cost[0]), "real_gain_expert": real_gain,
                      "model_pred_gain_best_random": float((z[K - 1] - g).pow(2).sum() - cost[best]), "best_random_delta_maxabs_rad": float(np.abs(rc[best - 1].cpu().numpy().reshape(H * FS, 8) * SD + M)[:, :7].max()) if best > 0 else 0.0})
R["D_predictor_5step_error"] = {k: round(float(np.mean(v)), 4) for k, v in D.items()}
R["E_planning"] = {"windows": len(W), "expert_rank_fraction_random_better_mean": round(float(np.mean(Erank)), 3), "expert_ranked_in_best_10pct": round(float(np.mean(np.array(Erank) < 0.1)), 3),
    "corr_model_vs_real_gain_expert": round(float(np.corrcoef([x["model_pred_gain_expert"] for x in Egain], [x["real_gain_expert"] for x in Egain])[0, 1]), 3),
    "expert_real_gain_positive_fraction": round(float(np.mean([x["real_gain_expert"] > 0 for x in Egain])), 3),
    "best_random_pred_gain_median": round(float(np.median([x["model_pred_gain_best_random"] for x in Egain])), 2), "expert_pred_gain_median": round(float(np.median([x["model_pred_gain_expert"] for x in Egain])), 2),
    "best_random_delta_maxabs_rad_median": round(float(np.median([x["best_random_delta_maxabs_rad"] for x in Egain])), 3)}

# F: execution in Isaac vs training data
cmd = np.array([np.array(steps[i]["action"]["left"]["q"]) - np.array(steps[i]["arms"]["left"]["q"]) for i in pol])
mv = np.array([np.array(steps[i + 1]["arms"]["left"]["q"]) - np.array(steps[i]["arms"]["left"]["q"]) for i in pol[:-1]])
dd = np.abs(fa[idx["train"], :7]); demo_mv = np.concatenate([np.abs(np.diff(d["state"][e["s"]:e["s"] + e["L"], ARM], axis=0)) for e in eps if e["sp"] == "train"])
R["F_execution"] = {"isaac_cmd_delta_abs_p50_p99": np.percentile(np.abs(cmd), [50, 99]).round(4).tolist(), "train_cmd_delta_abs_p50_p99": np.percentile(dd, [50, 99]).round(4).tolist(),
    "isaac_joint_speed_rad_per_frame_p50_p99": np.percentile(np.abs(mv), [50, 99]).round(4).tolist(), "train_joint_speed_rad_per_frame_p50_p99": np.percentile(demo_mv, [50, 99]).round(4).tolist(),
    "isaac_frames_any_cmd_above_train_p99": round(float((np.abs(cmd) > np.percentile(dd, 99)).any(1).mean()), 3),
    "isaac_gripper_cmd_min_max": [round(float(min(steps[i]["action"]["left"]["gripper"] for i in pol)), 3), round(float(max(steps[i]["action"]["left"]["gripper"] for i in pol)), 3)]}
json.dump(R, open(os.path.join(a.out, "diagnosis.json"), "w"), indent=1); print(json.dumps(R, indent=1)[:12000])
