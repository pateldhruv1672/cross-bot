
"""Cross-Bot thesis report metrics: rebuild every training/evaluation figure and table from raw extracts.
Inputs: raw/ (log extracts, eval summaries, closed_loop_distances.json). Outputs: figures/*.png|pdf, tables/*.csv, metrics.json."""
import json, os, re, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = os.path.dirname(os.path.abspath(__file__)); RAW = B + "/raw"; FIG = B + "/figures"; TAB = B + "/tables"
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 110, "savefig.bbox": "tight", "legend.frameon": False})
C = {"pi05": "#1f5fbf", "act": "#c0392b", "act2": "#e67e22", "act3": "#16a085", "act4": "#8e44ad", "lila": "#2c3e50", "hold": "#7f8c8d", "ref": "#27ae60"}
SK = {1: "S1 pick → outlet", 2: "S2 press button", 3: "S3 outlet → table", 4: "S4 table → tray"}
M = {}
def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png", dpi=200); fig.savefig(f"{FIG}/{name}.pdf"); plt.close(fig)

def parse(path):
    rows = []; ev = {}
    for l in open(path, encoding="utf-8", errors="replace"):
        m = re.search(r"step (\d+): eval_loss=([0-9.]+)", l)
        if m: ev[int(m.group(1))] = float(m.group(2)); continue
        if "ot_train.py" not in l or " step:" not in l: continue
        tq = re.search(r"(\d+)/(\d+) \[", l); kv = dict(re.findall(r"(\w+):([0-9.eE+\-]+[KM]?)", l.split("ot_train.py", 1)[1]))
        st = kv.get("step", "0")
        s = int(tq.group(1)) if tq else int(float(st[:-1]) * (1000 if st[-1] == "K" else 1e6)) if st[-1] in "KM" else int(float(st))
        row = {"step": s}
        for k in ("loss", "grdn", "lr", "step_s", "mem_gb", "l1_loss", "kld_loss", "epch"):
            try: row[k] = float(kv[k])
            except Exception: pass
        rows.append(row)
    return pd.DataFrame(rows).drop_duplicates("step", keep="last").sort_values("step").reset_index(drop=True), ev

# ---------------------------------------------------------------- 1. pi0.5 training
pi, pev = parse(RAW + "/spark_pi05_lora60_train5k.log.txt")
pi.to_csv(TAB + "/train_pi05_lora60_steps.csv", index=False)
pd.DataFrame(sorted(pev.items()), columns=["step", "val_loss"]).to_csv(TAB + "/train_pi05_lora60_val.csv", index=False)
fig, ax = plt.subplots(2, 2, figsize=(9, 6))
a = ax[0, 0]; a.plot(pi.step, pi.loss, color=C["pi05"], lw=1.2, label="train loss (batch)")
a.plot(pi.step, pi.loss.rolling(5, min_periods=1).mean(), color=C["pi05"], lw=2.2, alpha=0.5, label="train, 5-point mean")
if pev: a.plot(list(pev), list(pev.values()), "o-", color="#e74c3c", lw=1.5, ms=6, label="held-out validation loss (16 episodes)")
a.set_yscale("log"); a.set_xlabel("step"); a.set_ylabel("flow-matching loss"); a.set_title("π0.5 LoRA60: training and validation loss"); a.legend(fontsize=7.5)
a = ax[0, 1]; a.plot(pi.step, pi.lr, color=C["pi05"]); a.set_title("learning rate (cosine, 500 warm-up)"); a.set_xlabel("step"); a.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
a = ax[1, 0]; a.plot(pi.step, pi.grdn, color=C["pi05"]); a.set_title("gradient norm"); a.set_xlabel("step")
a = ax[1, 1]; a.plot(pi.step, pi.step_s, color=C["pi05"], label="s / step"); a.set_xlabel("step"); a.set_ylabel("seconds per step"); a.set_title("throughput and GPU memory (DGX Spark GB10)")
b = a.twinx(); b.plot(pi.step, pi.mem_gb, color=C["hold"], ls="--", label="GPU memory GB"); b.set_ylabel("GB"); b.grid(False)
fig.suptitle(f"π0.5 (lerobot/pi05_base) LoRA r32 vision + full action expert · 240 training episodes · batch 16 · logged to step {int(pi.step.max())}", fontsize=9)
fig.tight_layout(); save(fig, "fig01_pi05_training")
M["pi05"] = {"last_step": int(pi.step.max()), "last_train_loss": float(pi.loss.iloc[-1]), "val_loss": pev,
             "median_step_s": float(pi.step_s.median()), "peak_mem_gb": float(pi.mem_gb.max()), "trainable_params": "711M of 4.85B"}

# ---------------------------------------------------------------- 2. ACT training
act = {"act_s1_full": ("S1, all 90 train runs, absolute", "spark_act_s1.log.txt", C["act"]),
       "act_s1_t25_delta": ("S1, 25% data, delta", "laptop_act_s1_t25_delta.txt", C["act2"]),
       "act_s2": ("S2, 25% data, absolute", "laptop_act_s2.txt", C["act3"]), "act_s3": ("S3, 25% data, absolute", "laptop_act_s3.txt", C["act4"]),
       "act_s4": ("S4, 25% data, absolute", "laptop_act_s4.txt", C["lila"])}
fig, ax = plt.subplots(1, 3, figsize=(11, 3.4)); M["act"] = {}
for k, (lab, f, col) in act.items():
    df, _ = parse(RAW + "/" + f); df.to_csv(TAB + f"/train_{k}_steps.csv", index=False)
    ax[0].plot(df.step, df.loss.rolling(10, min_periods=1).mean(), color=col, label=lab)
    ax[1].plot(df.step, df.l1_loss.rolling(10, min_periods=1).mean(), color=col)
    ax[2].plot(df.step, df.lr, color=col)
    M["act"][k] = {"steps": int(df.step.max()), "final_loss": float(df.loss.tail(10).mean()), "final_l1": float(df.l1_loss.tail(10).mean()), "median_step_s": float(df.step_s.median())}
ax[0].set_yscale("log"); ax[0].set_title("ACT total loss (L1 + KL), 10-pt mean"); ax[1].set_yscale("log"); ax[1].set_title("ACT action L1 loss")
ax[2].set_title("learning rate (constant 1e-5, ACT default)"); [a.set_xlabel("step") for a in ax]; ax[0].legend(fontsize=7)
fig.suptitle("ACT per-skill policies · 30k steps each · no validation loss was logged during ACT training (held-out offline check: Fig. 4)", fontsize=9)
fig.tight_layout(); save(fig, "fig02_act_training")

# ---------------------------------------------------------------- 3. LiLa-WAM training
lila = {"lila_xarm_serve100_t25_v1": "xArm S1–S4, 25%, absolute", "lila_xarm_serve100_t25_delta_v1": "xArm S1–S4, 25%, delta", "lila_g1_tray_delta_v1": "G1 tray delivery, delta"}
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4)); M["lila"] = {}; rows = []
for (k, lab), col in zip(lila.items(), (C["act"], C["pi05"], C["act3"])):
    L = [json.loads(x) for x in open(RAW + f"/spark_wam_{k}.jsonl") if x.strip()]
    st = pd.DataFrame([x for x in L if x.get("event") is None and "loss" in x]); ep = [x for x in L if x.get("event") == "epoch_end"]
    ax[0].plot(st.step, st.loss.rolling(5, min_periods=1).mean(), color=col, label=lab)
    v = [(x["step"], x["raw"]["val_l1_exec_mean"]) for x in ep]; ax[1].plot(*zip(*v), "o-", color=col, ms=4, label=lab)
    done = next((x for x in L if x.get("event") == "done"), {})
    M["lila"][k] = {"best_val_l1_exec_mean": done.get("best", {}).get("val_l1_exec_mean"), "steps": done.get("global_step"), "hours": done.get("elapsed_h")}
    rows += [{"run": k, "epoch": x["epoch"], "step": x["step"], "stage": x["stage"], **{kk: vv for kk, vv in x["raw"].items() if not isinstance(vv, list)}} for x in ep]
pd.DataFrame(rows).to_csv(TAB + "/train_lila_wam_epochs.csv", index=False)
ax[0].set_yscale("log"); ax[0].set_title("LiLa-WAM training loss"); ax[1].set_yscale("log"); ax[1].set_title("held-out validation: executed-action L1 (rad)")
[a.set_xlabel("step") for a in ax]; ax[1].legend(fontsize=7); fig.suptitle("LiLa-WAM (0.5B, frozen DINOv3) · 10 epochs, 2 stages", fontsize=9); fig.tight_layout(); save(fig, "fig03_lila_training")

# ---------------------------------------------------------------- 4. offline action error
off = []
for f, lab, split in (("spark_s1_val.json", "ACT S1 full, absolute, 100 steps/chunk", "held-out val (10 ep)"), ("spark_s1_train5.json", "ACT S1 full, absolute, 100 steps/chunk", "training (5 ep)"),
                      ("spark_s1_t25_delta_val.json", "ACT S1 25% delta, 100 steps/chunk", "held-out val (10 ep)"), ("spark_s1_t25_delta_val_nas10.json", "ACT S1 25% delta, 10 steps/chunk", "held-out val (10 ep)"),
                      ("spark_s1_t25_delta_val_nas3.json", "ACT S1 25% delta, 3 steps/chunk", "held-out val (10 ep)")):
    s = json.load(open(RAW + "/" + f))["summary"]
    off.append({"model": lab, "skill": 1, "episodes": split, "deploy_mae_rad": s["deploy_arm_left"], "hold_mae_rad": s["hold_arm_left"], "source": f})
for f, n in (("offline_003000.json", 50), ("offline_003000_nas10.json", 10), ("offline_003000_nas1.json", 1)):
    j = json.load(open(RAW + "/" + f))
    for name, k in (("pick_cup_and_place_under_outlet", 1), ("press_button", 2), ("take_cup_from_machine_and_place_on_table", 3), ("pick_cup_and_place_on_tray", 4)):
        off.append({"model": f"π0.5 ckpt 3000, {n} step{'s' if n > 1 else ''}/chunk", "skill": k, "episodes": f"training (ep {j[name]['episode']})", "deploy_mae_rad": j[name]["deploy_mae_rad"], "hold_mae_rad": j[name]["hold_mae_rad"], "source": f})
for k, v in M["lila"].items():
    off.append({"model": "LiLa-WAM " + lila[k], "skill": "all", "episodes": "held-out val", "deploy_mae_rad": v["best_val_l1_exec_mean"], "hold_mae_rad": None, "source": "metrics.jsonl best"})
O = pd.DataFrame(off); O.to_csv(TAB + "/offline_action_error.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.1, 1.3]})
a = ax[0]; s1 = O[O.skill == 1].reset_index(drop=True)
lbl = [m + "  [" + e + "]" for m, e in zip(s1.model, s1.episodes)]
a.barh(range(len(s1)), s1.deploy_mae_rad, color=[C["pi05"] if "π0.5" in m else C["act"] for m in s1.model])
a.scatter(s1.hold_mae_rad, range(len(s1)), marker="|", s=200, color="k", zorder=3, label="hold-still baseline")
a.set_yticks(range(len(s1))); a.set_yticklabels(lbl, fontsize=7); a.set_xscale("log"); a.invert_yaxis(); a.set_xlabel("mean |predicted − recorded| arm joint, rad (log)")
a.set_title("S1 offline replay error"); a.legend(fontsize=7, loc="lower right")
a = ax[1]; p = O[O.model.str.startswith("π0.5")]; w = 0.26
for i, n in enumerate((50, 10, 1)):
    q = p[p.model.str.contains(f", {n} steps?/chunk", regex=True)].sort_values("skill"); a.bar(np.arange(4) + (i - 1) * w, q.deploy_mae_rad, w, label=f"{n} step{'s' if n > 1 else ''} executed per prediction", color=plt.cm.Blues(0.9 - 0.25 * i))
h = p[p.model.str.contains(", 1 step/chunk", regex=False)].sort_values("skill"); a.scatter(np.arange(4), h.hold_mae_rad, color="k", marker="_", s=300, zorder=3, label="hold-still baseline")
a.set_xticks(range(4)); a.set_xticklabels([SK[k] for k in range(1, 5)], fontsize=7.5); a.set_yscale("log"); a.set_ylabel("rad (log)"); a.legend(fontsize=7)
a.set_title("π0.5 ckpt 3000 offline error per skill (training episodes)")
fig.suptitle("Offline (open-loop) action error on recorded episodes; not closed-loop, not a task result", fontsize=9); fig.tight_layout(); save(fig, "fig04_offline_action_error")

# ---------------------------------------------------------------- 5. closed loop
D = pd.DataFrame(json.load(open(RAW + "/closed_loop_distances.json")))
RUNLAB = {"tsc_act_s1_delta": "ACT", "tsc_act_s2": "ACT", "tsc_act_s3": "ACT", "tsc_act_s4": "ACT", "tsc_replay_s1": "Replay of recorded actions", "tsc_act_s1_delta_nas3": "ACT (3 steps/chunk)"}
def method(run): return "π0.5 ckpt 3000" if run.startswith("pi05_003000") else RUNLAB.get(run, run)
D["method"] = D.run.map(method)
succ = []
for f in glob.glob(RAW + "/eval_*_summary.json"):
    run = os.path.basename(f)[5:-13]; run = run.replace("pi05_003000_", "pi05_003000/")
    k = int(re.search(r"s(\d)", run.split("/")[-1].replace("tsc_act_", "").replace("tsc_replay_", "")).group(1))
    for e in json.load(open(f, encoding="utf-8"))["episodes"]:
        idx = int(re.search(r"__(\d{4})__", e["episode"]).group(1)); stg = e["harness"]["stages"]
        x = next((x for x in stg if x.get("stage") == f"S{k}"), None); pre = [y for y in stg if y.get("stage") in ("S1", "S2", "S3", "S4", "brew") and y.get("stage") != f"S{k}"]
        valid = x is not None and all(y.get("ok") for y in pre)
        succ.append({"run": run, "method": method(run), "skill": k, "scene": idx, "valid": valid, "success": bool(x and x.get("ok")), "rule_ok": bool(x and x.get("rule_ok")),
                     "failure": None if x is None else x.get("failure"), "prefix_failed": None if valid else ",".join(str(y.get("stage")) for y in pre if not y.get("ok")) or "stage not reached"})
S = pd.DataFrame(succ).merge(D.drop(columns=["method"]), on=["run", "scene", "skill"], how="left")
S.to_csv(TAB + "/closed_loop_per_run.csv", index=False)
agg = S[S.valid].groupby(["method", "skill"]).agg(n=("success", "size"), successes=("success", "sum"), rule_ok=("rule_ok", "sum"),
      tcp_cup_min_m_median=("tcp_cup_min_m", "median"), cup_goal_xy_end_m_median=("cup_goal_xy_end_m", "median")).reset_index()
from math import sqrt
def wilson(s, n, z=1.96):
    if n == 0: return (None, None)
    p = s / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return (max(0.0, round((c - h) / d, 3)), min(1.0, round((c + h) / d, 3)))
agg["wilson95"] = [wilson(s, n) for s, n in zip(agg.successes, agg.n)]
agg.to_csv(TAB + "/closed_loop_summary.csv", index=False); M["closed_loop"] = agg.assign(wilson95=agg.wilson95.astype(str)).to_dict("records")
methods = [m for m in ("Replay of recorded actions", "ACT", "ACT (3 steps/chunk)", "π0.5 ckpt 3000") if m in set(S.method)]
scenes = [788, 700, 233, 55, 246]
fig, ax = plt.subplots(1, len(methods), figsize=(3.0 * len(methods), 2.6), squeeze=False)
for a, m in zip(ax[0], methods):
    G = np.full((4, 5), np.nan); T = [["" for _ in scenes] for _ in range(4)]
    for _, r in S[S.method == m].iterrows():
        i, j = r.skill - 1, scenes.index(r.scene)
        G[i, j] = -1 if not r.valid else (1 if r.success else 0); T[i][j] = "n/a" if not r.valid else ("✓" if r.success else "✗")
    a.imshow(np.nan_to_num(G, nan=-2), cmap=matplotlib.colors.ListedColormap(["#f4f4f5", "#d4d4d8", "#fbd5d5", "#c6f0d5"]), vmin=-2.5, vmax=1.5)
    for i in range(4):
        for j in range(5): a.text(j, i, T[i][j] or "·", ha="center", va="center", fontsize=9)
    a.set_xticks(range(5)); a.set_xticklabels(scenes, fontsize=7); a.set_yticks(range(4)); a.set_yticklabels([SK[k] for k in range(1, 5)], fontsize=7); a.set_title({"ACT": "ACT (S1 25% delta; S2–S4 25% absolute)", "ACT (3 steps/chunk)": "ACT S1 delta, 3 steps/chunk", "π0.5 ckpt 3000": "π0.5 ckpt 3000 (10 steps/chunk)"}.get(m, m), fontsize=8); a.grid(False)
fig.suptitle("Closed-loop, stage-isolated, 5 TRAINING scenes (training-scene check, not a result) · ✓ success ✗ fail · n/a earlier scripted stage failed · · not run yet", fontsize=8)
fig.tight_layout(); save(fig, "fig05_closed_loop_success")
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
ref = float(D[D.run == "tsc_replay_s1"].tcp_cup_min_m.median())
for a, col, ttl, yl in ((ax[0], "tcp_cup_min_m", "closest gripper (TCP) to cup centre", "m"), (ax[1], "cup_goal_xy_end_m", "final cup distance to the demonstration's goal (xy)", "m")):
    for i, m in enumerate(methods):
        for k in range(1, 5):
            v = S[(S.method == m) & (S.skill == k) & S.valid][col].dropna()
            if col == "cup_goal_xy_end_m": v = v.clip(lower=1e-3)
            a.scatter(np.full(len(v), k + (i - (len(methods) - 1) / 2) * 0.18), v, s=22, label=m if k == 1 else None,
                      color=(C["ref"], C["act"], C["act2"], C["pi05"])[("Replay of recorded actions", "ACT", "ACT (3 steps/chunk)", "π0.5 ckpt 3000").index(m)])
    a.set_xticks(range(1, 5)); a.set_xticklabels([SK[k] for k in range(1, 5)], fontsize=7.5); a.set_ylabel(yl); a.set_title(ttl, fontsize=9)
ax[0].axhline(ref, color=C["ref"], ls="--", lw=1); ax[0].text(2.5, ref - 0.004, f"successful grasp (replay): {ref:.3f} m", fontsize=7, color=C["ref"], va="top", ha="center")
ax[1].axhline(0.025, color="k", ls=":", lw=1); ax[1].text(4.45, 0.025, "success tol. 0.025 m", fontsize=7, va="bottom", ha="right")
ax[1].set_yscale("log"); ax[1].set_ylim(8e-4, 1.5); ax[0].legend(fontsize=7, loc="upper right")
fig.suptitle("How close each policy got · S2 does not move the cup (goal distance ≈ 0 by construction; press travel is in closed_loop_per_run.csv) · values < 1 mm drawn at 1 mm", fontsize=8.5); fig.tight_layout(); save(fig, "fig06_closed_loop_distances")

# ---------------------------------------------------------------- 6. data diagnostics (measured 2026-11-25 on the 60 training episodes per skill)
diag = pd.DataFrame([
    {"skill": 1, "posture_modes_end_raw": 10, "posture_modes_end_wrapped": 6, "largest_mode_raw": 15, "largest_mode_wrapped": 31, "ambiguous_pct_wrapped": 11, "still_tail_ge15": 58},
    {"skill": 2, "posture_modes_end_raw": 10, "posture_modes_end_wrapped": 6, "largest_mode_raw": 13, "largest_mode_wrapped": 28, "ambiguous_pct_wrapped": 0, "still_tail_ge15": 2},
    {"skill": 3, "posture_modes_end_raw": 16, "posture_modes_end_wrapped": 10, "largest_mode_raw": 18, "largest_mode_wrapped": 31, "ambiguous_pct_wrapped": 23, "still_tail_ge15": 4},
    {"skill": 4, "posture_modes_end_raw": 22, "posture_modes_end_wrapped": 16, "largest_mode_raw": 14, "largest_mode_wrapped": 16, "ambiguous_pct_wrapped": 12, "still_tail_ge15": 53}])
diag.to_csv(TAB + "/data_diagnostics.csv", index=False)
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2)); x = np.arange(4)
ax[0].bar(x - 0.2, diag.posture_modes_end_raw, 0.4, color=C["act"], label="raw joints"); ax[0].bar(x + 0.2, diag.posture_modes_end_wrapped, 0.4, color=C["pi05"], label="wrapped to ±π")
ax[0].set_title("posture modes at skill end (60 demos)"); ax[0].legend(fontsize=7)
ax[1].bar(x, diag.ambiguous_pct_wrapped, color=C["act2"]); ax[1].set_title("near-identical states, next 50 steps\ndiffer by > 1 rad (%, after wrap)", fontsize=8.5)
ax[2].bar(x, diag.still_tail_ge15, color=C["act3"]); ax[2].axhline(60, color="k", ls=":", lw=1); ax[2].set_title("demos ending with ≥ 15 still frames\n(harness stop rule), of 60", fontsize=8.5)
for a in ax: a.set_xticks(x); a.set_xticklabels(["S1", "S2", "S3", "S4"])
fig.suptitle("Demonstration consistency diagnostics (training split train60)", fontsize=9); fig.tight_layout(); save(fig, "fig07_data_diagnostics")
json.dump(M, open(B + "/metrics.json", "w"), indent=1, default=str)
print("figures", sorted(os.listdir(FIG))); print(agg.to_string())
