"""Render the policy-evaluation figures from results.json (written by analyze.py)."""
import argparse, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAL = {"cuRobo expert": "#3f3f46", "Demo replay": "#3f3f46", "GR00T N1.7 h2": "#0f766e", "GR00T N1.7 h8": "#14b8a6",
       "ACT s1 (delta)": "#b45309", "ACT s1 (delta, 3-step exec)": "#f59e0b", "ACT s1 (absolute)": "#fbbf24",
       "LiLa-WAM (delta)": "#7c3aed", "π0.5 LoRA60 ckpt3000": "#2563eb", "training demos": "#a1a1aa"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10})

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); ap.add_argument("--out", required=True); ap.add_argument("--trajectories", default=None)
    A = ap.parse_args(); os.makedirs(A.out, exist_ok=True); R = json.load(open(A.results))

    # 1 forest: paired reach-gap differences, dev scenes, unadjusted vs CUPED-adjusted
    C = pd.DataFrame(R["comparisons"]); c = C[(C.set == "dev") & (C.metric == "reach_gap_mm")].sort_values("p")
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(c) + 1.9)); y = np.arange(len(c))
    ax.hlines(y - 0.13, c.lo, c.hi, color="#a1a1aa", lw=1.5); ax.plot(c["mean"], y - 0.13, "o", color="#a1a1aa", ms=4, label="unadjusted 95% CI")
    ax.hlines(y + 0.13, c.adj_lo, c.adj_hi, color="#0f766e", lw=2.5); ax.plot(c.adj_mean, y + 0.13, "o", color="#0f766e", ms=5, label="CUPED-adjusted 95% CI")
    ax.axvline(0, color="#52525b", ls="--", lw=0.8); ax.set_yticks(y); fp = lambda v: "<0.001" if v < 0.001 else f"{v:.3f}"
    ax.set_yticklabels([f"{a} vs {b} (n={n}, p {fp(p)} → {fp(q)})" for a, b, n, p, q in zip(c.A, c.B, c.n, c.p, c.adj_p)])
    ax.invert_yaxis(); ax.set_xlabel("reach gap A − B (mm); negative = A gets closer to the cup"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
    ax.set_title("Paired reach-gap differences, dev scenes (S1)", loc="left"); fig.tight_layout(); fig.savefig(os.path.join(A.out, "ab_forest_reach_dev.png"), dpi=160); plt.close(fig)

    # 2 drift over time: distance to nearest training state (standardized joints), S1 dev
    D = pd.DataFrame(R["drift_curves"]); thr = R["support"]["S1"]["p99"]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for pol, g in D[(D.set == "dev") & (D.skill == "S1")].groupby("policy"):
        g = g[g.n >= 3].sort_values("sec"); ax.plot(g.sec, g.med, color=PAL.get(pol, "#71717a"), lw=1.8, label=pol)
        ax.fill_between(g.sec, g.p25, g.p75, color=PAL.get(pol, "#71717a"), alpha=0.12, lw=0)
    ax.axhline(thr, color="#b91c1c", ls="--", lw=0.9); ax.text(0.99, thr * 0.82, "edge of training data (99th pct demo-to-demo distance)", color="#b91c1c", fontsize=8, ha="right", va="top", transform=ax.get_yaxis_transform())
    ax.set_xlabel("seconds since the policy took control"); ax.set_ylabel("distance to nearest training state"); ax.set_yscale("log")
    ax.set_title("Drift away from the training data during S1 rollouts (dev scenes; median and IQR)"); ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout(); fig.savefig(os.path.join(A.out, "drift_over_time_s1_dev.png"), dpi=160); plt.close(fig)

    # 3 joint histograms, S1 dev
    H = R["joint_hist"]; fig, axs = plt.subplots(2, 4, figsize=(11, 5)); axs = axs.ravel()
    for k, ax in enumerate(axs):
        if str(k + 1) not in H: ax.axis("off"); continue
        h = H[str(k + 1)]; x = np.array(h["x"])
        for name, ys in h["series"].items():
            if name == "training demos": ax.fill_between(x, ys, color="#d4d4d8", step="mid", label=name)
            else: ax.step(x, ys, where="mid", color=PAL.get(name, "#71717a"), lw=1.2, label=name)
        ax.axvspan(x.min(), h["train_lo"], color="#fee2e2", alpha=0.5, lw=0); ax.axvspan(h["train_hi"], x.max(), color="#fee2e2", alpha=0.5, lw=0)
        ax.set_title(f"left joint {k + 1} (rad)"); ax.set_yticks([])
    axs[-1].axis("off"); h0, l0 = axs[0].get_legend_handles_labels(); axs[-1].legend(h0, l0, loc="center", frameon=False, fontsize=8)
    fig.suptitle("Joint positions during S1: training demonstrations vs closed-loop rollouts (dev scenes; red = outside 0.5–99.5% of training)")
    fig.tight_layout(); fig.savefig(os.path.join(A.out, "joint_distributions_s1_dev.png"), dpi=160); plt.close(fig)

    # 4 scene novelty: cup start positions
    S = R["scenes"]; T = pd.DataFrame(S["train_starts"]); EV = pd.DataFrame(S["eval"])
    fig, ax = plt.subplots(figsize=(7.4, 4.6)); ax.scatter(T.sx, T.sy, s=14, color="#d4d4d8", label="100 training demos")
    for st, col, mk in (("train", "#2563eb", "s"), ("dev", "#0f766e", "o")):
        e = EV[EV.set == st]; ax.scatter(e.sx, e.sy, s=36, color=col, marker=mk, label=f"{st} evaluation scenes ({len(e)})")
    ax.set_aspect("equal"); ax.set_xlabel("cup start x (m)"); ax.set_ylabel("cup start y (m)"); ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    ax.set_title(f"Every eval scene lies inside the training spread\n(nearest demo {EV.nn_mm.min():.0f}–{EV.nn_mm.max():.0f} mm; demo spacing p95 {S['train_spacing_mm']['p95']:.0f} mm)")
    fig.tight_layout(); fig.savefig(os.path.join(A.out, "scene_novelty_cup_start.png"), dpi=160); plt.close(fig)

    # 5 action shift
    AC = pd.DataFrame(R["action_shift"]); a = AC[(AC.skill == "S1") & AC.set.isin(["demos", "dev"])].sort_values("jump_p99")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    axs[0].barh(a.policy, a.jump_p99, color=[PAL.get(p, "#71717a") for p in a.policy]); axs[0].set_xlabel("99th pct step-to-step command change (rad)")
    axs[0].axvline(a[a.policy == "training demos"].jump_max.iloc[0], color="#b91c1c", ls="--", lw=0.8); axs[0].text(a[a.policy == "training demos"].jump_max.iloc[0] + 0.01, -0.45, "largest step in training", color="#b91c1c", fontsize=7)
    axs[1].barh(a.policy, a.dq_p95, color=[PAL.get(p, "#71717a") for p in a.policy]); axs[1].set_xlabel("95th pct |commanded target − current joint| (rad)")
    axs[1].set_yticklabels([])
    fig.suptitle("Commands during S1 (dev scenes) vs the training demonstrations"); fig.tight_layout(); fig.savefig(os.path.join(A.out, "action_shift_s1_dev.png"), dpi=160); plt.close(fig)

    # 6 joint-state distributions: scripted demonstrations vs the expert vs each fine-tuned model (S1, dev scenes)
    LIM = {1: (-6.283, 6.283), 2: (-2.059, 2.094), 3: (-6.283, 6.283), 4: (-0.192, 3.927), 5: (-6.283, 6.283), 6: (-1.693, 3.142), 7: (-6.283, 6.283)}  # xArm7
    JS = pd.DataFrame(R["joint_stats"]); s = JS[(JS.skill == "S1") & JS.set.isin(["demos", "dev"])]
    order = ["scripted demos (training)", "cuRobo expert", "GR00T N1.7 h2", "GR00T N1.7 h8", "ACT s1 (delta)", "ACT s1 (absolute)", "LiLa-WAM (delta)"]
    order = [p for p in order if p in set(s.policy)]
    fig, axs = plt.subplots(1, 7, figsize=(15, 4.4), sharey=False)
    for j, ax in enumerate(axs, start=1):
        g = s[s.joint == j].set_index("policy").loc[order]; y = np.arange(len(order))[::-1]
        for yi, (pol, r) in zip(y, g.iterrows()):
            col = PAL.get(pol, "#a1a1aa") if pol != "scripted demos (training)" else "#52525b"
            ax.hlines(yi, r.p5, r.p95, color=col, lw=1.2); ax.hlines(yi, r.p25, r.p75, color=col, lw=6, alpha=0.55); ax.plot(r.med, yi, "|", color="black", ms=10)
        lo, hi = LIM[j]; ax.axvline(lo, color="#b91c1c", ls=":", lw=0.9); ax.axvline(hi, color="#b91c1c", ls=":", lw=0.9)
        ax.set_title(f"joint {j}"); ax.set_yticks(y if j == 1 else []); ax.set_xlim(lo - 0.3, hi + 0.3)
        if j == 1: ax.set_yticklabels(order, fontsize=8)
    fig.suptitle("Joint positions in S1 (rad): scripted demonstrations vs fine-tuned models on the dev scenes. Bar = 25–75%, line = 5–95%, tick = median, red dotted = xArm7 joint limit", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(A.out, "joint_states_scripted_vs_models_s1.png"), dpi=160); plt.close(fig)

    # 7 deviation from the scripted run of the same scene, over time
    C2 = pd.DataFrame(R["sv_curves"]); c = C2[(C2.set == "dev") & (C2.skill == "S1") & (C2.n >= 3)]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for pol, g in c.groupby("policy"):
        g = g.sort_values("sec"); axs[0].plot(g.sec, g.joint_dev, color=PAL.get(pol), lw=1.8, label=pol); axs[1].plot(g.sec, g.tcp_dev_mm, color=PAL.get(pol), lw=1.8)
    axs[0].set_ylabel("‖joint difference‖ (rad, wrapped)"); axs[1].set_ylabel("gripper-tip distance to scripted (mm)")
    for ax in axs: ax.set_xlabel("seconds since the policy took control"); ax.axvline(np.median(pd.DataFrame(R["episodes"]).query("policy == 'cuRobo expert'").n) / 15, color="#71717a", ls="--", lw=0.8)
    axs[0].legend(frameon=False, fontsize=8); fig.suptitle("Each model run vs the scripted (cuRobo) run of the same dev scene, S1 (median over scenes; dashed = scripted run finishes)")
    fig.tight_layout(); fig.savefig(os.path.join(A.out, "deviation_from_scripted_s1_dev.png"), dpi=160); plt.close(fig)

    # 8 one scene, joint by joint: scripted run vs every model
    if A.trajectories:
        T = json.load(open(A.trajectories)); key = "dev_S1_60001" if "dev_S1_60001" in T else sorted(T)[0]; sc = T[key]
        fig, axs = plt.subplots(2, 4, figsize=(14, 6)); axs = axs.ravel()
        for j in range(7):
            ax = axs[j]; ref = sc["reference"]
            ax.plot(ref["t"], [q[j] for q in ref["q"]], color="black", lw=2.2, label="scripted (" + ref["name"] + ")")
            for run in sc["runs"]: ax.plot(run["t"], [q[j] for q in run["q"]], color=PAL.get(run["policy"]), lw=1.2, label=run["policy"])
            ax.set_title(f"joint {j + 1} (rad)"); ax.set_xlim(0, 30)
        ax = axs[7]; ref = sc["reference"]
        ax.plot([p[0] for p in ref["tcp"]], [p[1] for p in ref["tcp"]], color="black", lw=2.2)
        for run in sc["runs"]: ax.plot([p[0] for p in run["tcp"]], [p[1] for p in run["tcp"]], color=PAL.get(run["policy"]), lw=1.2)
        ax.set_title("gripper tip, top view (mm)"); ax.set_aspect("equal", "datalim")
        h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, fontsize=8)
        fig.suptitle(f"Scene {sc['scene']} ({sc['set']}, {sc['skill']}): scripted run vs fine-tuned models, first 30 s"); fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(os.path.join(A.out, "scene_" + key + "_joints.png"), dpi=150); plt.close(fig)
    print("figures written to", A.out)

if __name__ == "__main__":
    main()
