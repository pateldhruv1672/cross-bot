"""Policy evaluation from recorded runs: paired A/B tests (with CUPED variance reduction),
training-vs-inference distribution shift / drift, and each model run against the scripted run of the same scene.

Inputs (see reduce_episodes.py and reduce_training.py):
  --rollouts DIR   reduced evaluation runs (*.json.gz, one per run root)
  --train NPZ      reduced training dataset (crossbot-serve100: state, action, cup pose, skill id, episode)
  --train-eps JSON per-episode metadata of the training dataset
  --out DIR        writes results.json, episodes.csv, comparisons.csv, drift.csv and figures/*.png

No simulation is run: every metric is computed from the per-step logs the harness already records.
"""
import argparse, glob, gzip, json, os, re
from collections import Counter
from itertools import product
import numpy as np, pandas as pd
from scipy import stats
from scipy.spatial import cKDTree, Delaunay
from scipy.stats import wasserstein_distance, spearmanr

# run root -> policy label (by source file stem and run folder prefix)
POLICY_OF = {
    ("spark_s1", "act"): "ACT s1 (delta)", ("spark_s1", "expert"): "cuRobo expert",
    ("spark_s1", "groot"): "GR00T N1.7 h8", ("spark_s1", "groot_h2"): "GR00T N1.7 h2",
    ("ns_dev_c2_act_s1", ""): "ACT s1 (absolute)", ("ns_dev_c3_lila_s1", ""): "LiLa-WAM (delta)",
    ("ns_tsc_lila_chain", ""): "LiLa-WAM (delta)",
    ("laptop", "pi05_003000"): "π0.5 LoRA60 ckpt3000", ("laptop", "tsc_act_s1_delta"): "ACT s1 (delta)",
    ("laptop", "tsc_act_s1_delta_nas3"): "ACT s1 (delta, 3-step exec)", ("laptop", "tsc_act_s2"): "ACT s2",
    ("laptop", "tsc_act_s3"): "ACT s3", ("laptop", "tsc_act_s4"): "ACT s4", ("laptop", "tsc_replay_s1"): "Demo replay",
}
REFERENCES = ("cuRobo expert", "Demo replay")
PHASE_SKILL = {"policy_pick_cup_and_place_under_outlet": "S1", "policy_press_button": "S2",
               "policy_take_cup_from_machine_and_place_on_table": "S3", "policy_pick_cup_and_place_on_tray": "S4"}
SKILL_ID = {2: "S1", 0: "S2", 4: "S3", 8: "S4"}          # crossbot-serve100 skill.id
MIN_POLICY_STEPS = 100                                   # shorter = aborted at start, excluded
TIP_DEG, BUTTON_M = 30.0, 0.003
# per-step record: [t, stage, phase, arm, tcpL, tcpR, gripL, gripR, qL, qR, cup_pos, cup_quat(w,x,y,z), buttons, fill, aL, aR, agL, agR]

def policy_of(src, run):
    head = run.split("/")[0] if run else ""
    for (s, h), name in POLICY_OF.items():
        if s == src and (h == head or (h == "" and s != "laptop" and s != "spark_s1")): return name
    return None

def tilt_deg(q):
    w, x, y, z = q
    return float(np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))))

def scene_of(rel):
    m = re.search(r"make_coffee__0*(\d+)__", rel)
    return int(m.group(1)) if m else None

def load_rollouts(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "*.json.gz"))):
        src = os.path.basename(f).replace(".json.gz", "")
        blob = json.load(gzip.open(f, "rt"))
        outcome = {}
        for sk, s in blob["summaries"].items():
            base = sk.rsplit("/batch_000", 1)[0]
            for e in s.get("episodes", []):
                st = (e.get("harness") or {}).get("stages") or []
                name = e.get("episode") or ""
                outcome[(base, scene_of(name) if name else None)] = (e.get("ok"), e.get("failure"))
        for rel, T in blob["steps"].items():
            if not T: continue
            parts = rel.split("/")
            run = "/".join(parts[:parts.index("batch_000")]) if "batch_000" in parts else ""
            pol = policy_of(src, run)
            if pol is None: continue
            ref = pol in REFERENCES
            idx = list(range(len(T))) if ref else [i for i, t in enumerate(T) if isinstance(t[2], str) and t[2].startswith("policy_")]
            if not idx: continue
            skill = "S1" if ref else PHASE_SKILL.get(T[idx[0]][2])
            sc = scene_of(rel)
            ok, fail = outcome.get((run, sc), (None, None))
            rows.append(dict(src=src, run=run, rel=rel, policy=pol, skill=skill, scene=sc, ok=bool(ok), failure=fail,
                             steps=[T[i] for i in idx]))
    return rows

def episode_metrics(r):
    sub = [t for t in r["steps"] if t[10] is not None]
    C = np.array([t[10] for t in sub], float); L = np.array([t[4] for t in sub], float); R = np.array([t[5] for t in sub], float)
    tilts = np.array([tilt_deg(t[11]) for t in sub])
    dtcp = np.minimum(np.linalg.norm(L - C, axis=1), np.linalg.norm(R - C, axis=1))
    B = [t[12] or {} for t in sub]
    one = max(float(b.get("one_cup") or 0) for b in B)
    other = max([float(v or 0) for b in B for k, v in b.items() if k != "one_cup"] or [0])
    right = r["skill"] == "S4"
    q = np.array([t[9] if right else t[8] for t in sub], float)
    a = np.array([(t[15] if right else t[14]) or (t[9] if right else t[8]) for t in sub], float)
    tt = np.array([t[0] for t in sub], float); tt -= tt[0]
    tcp = R if right else L
    grip = np.array([(t[7] if right else t[6]) or 0.0 for t in sub], float)
    return dict(n=len(sub), tcp=tcp, grip=grip, c0=C[0], cend=C[-1], min_tcp=float(dtcp.min()), lift=float(C[:, 2].max() - C[0, 2]),
                max_disp=float(np.linalg.norm(C[:, :2] - C[0, :2], axis=1).max()), tilt_end=float(tilts[-1]),
                pressed=one >= BUTTON_M, wrong_btn=other >= BUTTON_M, q=q, a=a, t=tt)

def signflip_p(d):
    d = np.asarray(d, float); n = len(d)
    if n == 0 or np.allclose(d, 0): return 1.0
    s = np.array(list(product([-1, 1], repeat=n))) if n <= 16 else np.random.default_rng(0).choice([-1, 1], size=(200000, n))
    return float((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())

def t_ci(x, dfl=1):
    x = np.asarray(x, float); n = len(x); m = x.mean()
    if n - dfl < 1: return m, np.nan, np.nan
    h = stats.t.ppf(0.975, n - dfl) * x.std(ddof=dfl) / np.sqrt(n); return m, m - h, m + h

def cuped(d, x):
    d = np.asarray(d, float); x = np.asarray(x, float)
    th = np.cov(d, x, ddof=1)[0, 1] / x.var(ddof=1) if x.var() > 0 else 0.0
    return d - th * (x - x.mean()), th

def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)

def n80(d):
    d = np.asarray(d, float); m = abs(d.mean())
    return int(np.ceil(((1.96 + 0.8416) * d.std(ddof=1) / m) ** 2)) if m > 0 else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True); ap.add_argument("--train", required=True)
    ap.add_argument("--train-eps", required=True); ap.add_argument("--out", required=True)
    A = ap.parse_args(); os.makedirs(os.path.join(A.out, "figures"), exist_ok=True)

    # ---------- episodes ----------
    rows = load_rollouts(A.rollouts)
    for r in rows: r.update(episode_metrics(r))
    E = pd.DataFrame([{k: v for k, v in r.items() if k != "steps"} for r in rows])
    E["set"] = np.where(E.scene >= 60000, "dev", "train")
    excluded = E[E.n < MIN_POLICY_STEPS][["policy", "scene", "n", "src", "run"]]
    E = E[E.n >= MIN_POLICY_STEPS].copy()
    ref = E[E.policy.isin(REFERENCES)].set_index("scene")
    E["ref_min_tcp"] = E.scene.map(ref.min_tcp); E["ref_dur"] = E.scene.map(lambda s: ref.t[s][-1] if s in ref.index else np.nan)
    def s1(r):
        if r.skill != "S1" or r.scene not in ref.index: return pd.Series(dict(start_mm=np.nan, final_mm=np.nan, progress_c=np.nan))
        tg = ref.cend[r.scene][:2]; s = np.linalg.norm(r.c0[:2] - tg); f = np.linalg.norm(r.cend[:2] - tg)
        return pd.Series(dict(start_mm=s * 1000, final_mm=f * 1000, progress_c=float(np.clip(1 - f / s, -1, 1))))
    E[["start_mm", "final_mm", "progress_c"]] = E.apply(s1, axis=1)
    E["reach_gap_mm"] = (E.min_tcp - E.ref_min_tcp) * 1000; E["tipped"] = E.tilt_end > TIP_DEG

    # ---------- A/B: paired comparisons ----------
    comps = []
    for st in ("dev", "train"):
        sub = E[(E.skill == "S1") & (E.set == st) & ~E.policy.isin(REFERENCES + ("ACT s1 (absolute)",))]
        pols = sorted(sub.policy.unique())
        for i in range(len(pols)):
            for j in range(i + 1, len(pols)):
                a, b = sub[sub.policy == pols[i]].set_index("scene"), sub[sub.policy == pols[j]].set_index("scene")
                sc = sorted(set(a.index) & set(b.index))
                if len(sc) < 3: continue
                for met in ("reach_gap_mm", "progress_c"):
                    d = (a.loc[sc, met] - b.loc[sc, met]).values
                    row = dict(set=st, A=pols[i], B=pols[j], metric=met, n=len(sc), scenes=sc)
                    m, lo, hi = t_ci(d); row.update(mean=m, lo=lo, hi=hi, p=signflip_p(d), n80_raw=n80(d))
                    for cov in ("start_mm", "ref_dur"):
                        x = a.loc[sc, cov].values; da, th = cuped(d, x); ma, la, ha = t_ci(da, 2)
                        vr = 1 - da.var(ddof=1) / d.var(ddof=1) if d.var() > 0 else 0.0
                        if cov == "start_mm": row.update(adj_mean=ma, adj_lo=la, adj_hi=ha, adj_p=signflip_p(da), theta=th, var_red=vr, n80_adj=n80(da), rho=float(np.corrcoef(d, x)[0, 1]) if d.std() > 0 else 0.0)
                        else: row.update(adj_p_dur=signflip_p(da), var_red_dur=vr)
                    comps.append(row)
    C = pd.DataFrame(comps)
    summ = []
    for (st, sk, pol), g in E.groupby(["set", "skill", "policy"]):
        k, n = int(g.ok.sum()), len(g); wl, wh = wilson(k, n)
        row = dict(set=st, skill=sk, policy=pol, n=n, ok=k, wil_lo=wl, wil_hi=wh, tipped=int(g.tipped.sum()),
                   min_tcp_med=float(g.min_tcp.median() * 1000), lift_med=float(g.lift.median() * 1000))
        if sk == "S1": row.update(reach_gap_mm_mean=float(g.reach_gap_mm.mean()), progress_c_mean=float(g.progress_c.mean()))
        if sk == "S2": row.update(pressed=int(g.pressed.sum()), wrong_btn=int(g.wrong_btn.sum()))
        summ.append(row)

    # ---------- training data ----------
    Z = np.load(A.train); TR = {k.replace("__", "."): Z[k] for k in Z.files}
    tr_eps = {e["episode_index"]: e for e in json.load(open(A.train_eps))}
    tr = {}
    for sid, sk in SKILL_ID.items():
        m = TR["skill.id"] == sid; off = 8 if sk == "S4" else 0
        tr[sk] = dict(q=TR["observation.state"][m][:, off:off + 7], a=TR["action"][m][:, off:off + 7],
                      ep=TR["episode_index"][m], cup=TR["privileged.object_pose"][m][:, :3])

    # (a) scene novelty: cup start xy of each evaluation scene vs the 100 S1 demonstrations
    t1 = tr["S1"]; starts = []
    for e in np.unique(t1["ep"]):
        c = t1["cup"][t1["ep"] == e]; starts.append(dict(ep=int(e), run=tr_eps[int(e)]["index"], sx=float(c[0, 0]), sy=float(c[0, 1])))
    TS = pd.DataFrame(starts); Xs = TS[["sx", "sy"]].values; treeS = cKDTree(Xs); hull = Delaunay(Xs)
    self_mm = treeS.query(Xs, k=2)[0][:, 1] * 1000
    EV = []
    for _, r in E[(E.skill == "S1") & E.policy.isin(REFERENCES)].iterrows():
        d, i = treeS.query(r.c0[:2], k=3)
        nn = next(float(dj * 1000) for dj, ij in zip(d, i) if not (r.set == "train" and TS.run.iloc[ij] == r.scene))
        EV.append(dict(set=r.set, scene=int(r.scene), sx=float(r.c0[0]), sy=float(r.c0[1]), nn_mm=nn, inside_hull=bool(hull.find_simplex(r.c0[:2]) >= 0)))
    EV = pd.DataFrame(EV)

    # (b) per-step drift: distance to the nearest training state of the same skill (standardized joint space)
    rng = np.random.default_rng(0); SUP = {}
    for sk in tr:
        q = tr[sk]["q"]; mu, sd = q.mean(0), q.std(0) + 1e-6; Zt = (q - mu) / sd; tree = cKDTree(Zt)
        samp = rng.choice(len(Zt), size=min(3000, len(Zt)), replace=False); dd, ii = tree.query(Zt[samp], k=200)
        other = tr[sk]["ep"][ii] != tr[sk]["ep"][samp][:, None]
        first = np.where(other.any(1), dd[np.arange(len(samp)), other.argmax(1)], np.nan)
        SUP[sk] = dict(tree=tree, mu=mu, sd=sd, p50=float(np.nanmedian(first)), p99=float(np.nanpercentile(first, 99)))
    ED, DR = [], []
    for r in rows:
        if r.get("n", 0) < MIN_POLICY_STEPS or r["skill"] not in SUP: continue
        S = SUP[r["skill"]]; d = S["tree"].query((r["q"] - S["mu"]) / S["sd"], k=1)[0]; out = d > S["p99"]
        run = np.convolve(out.astype(int), np.ones(8, int), "valid"); k = int(np.argmax(run >= 8)) if (run >= 8).any() else None
        st = "dev" if r["scene"] >= 60000 else "train"
        ED.append(dict(policy=r["policy"], set=st, skill=r["skill"], scene=r["scene"], frac_out=float(out.mean()),
                       t_exit=float(r["t"][k]) if k is not None else None, d_med=float(np.median(d))))
        sec = np.floor(r["t"]).astype(int)
        for s in np.unique(sec): DR.append(dict(policy=r["policy"], set=st, skill=r["skill"], scene=r["scene"], sec=int(s), d=float(np.median(d[sec == s]))))
    ED, DR = pd.DataFrame(ED), pd.DataFrame(DR)
    curves = DR.groupby(["set", "skill", "policy", "sec"]).d.agg(med="median", p25=lambda x: x.quantile(.25), p75=lambda x: x.quantile(.75), n="size").reset_index()

    # (c) joint-state distributions: out-of-range share and Wasserstein-1 per joint
    JB, HIST = [], {}
    for (st, sk), g in pd.DataFrame([dict(set="dev" if r["scene"] >= 60000 else "train", skill=r["skill"], policy=r["policy"], q=r["q"]) for r in rows if r.get("n", 0) >= MIN_POLICY_STEPS]).groupby(["set", "skill"]):
        qt = tr[sk]["q"]; lo, hi = np.percentile(qt, 0.5, axis=0), np.percentile(qt, 99.5, axis=0)
        for pol, gp in g.groupby("policy"):
            qr = np.vstack(gp.q.values)
            for j in range(7):
                JB.append(dict(set=st, skill=sk, policy=pol, joint=j + 1, w1=float(wasserstein_distance(qt[:, j], qr[:, j])),
                               out=float(((qr[:, j] < lo[j]) | (qr[:, j] > hi[j])).mean())))
        if st == "dev" and sk == "S1":
            for j in range(7):
                allv = np.concatenate([qt[:, j]] + [np.vstack(gp.q.values)[:, j] for _, gp in g.groupby("policy")])
                b0, b1 = np.percentile(allv, [0.5, 99.5]); bins = np.linspace(b0, b1, 41)
                ser = {"training demos": np.histogram(qt[:, j], bins=bins, density=True)[0]}
                for pol, gp in g.groupby("policy"): ser[pol] = np.histogram(np.clip(np.vstack(gp.q.values)[:, j], b0, b1), bins=bins, density=True)[0]
                HIST[str(j + 1)] = dict(x=((bins[:-1] + bins[1:]) / 2).round(3).tolist(), series={k: v.round(4).tolist() for k, v in ser.items()},
                                        train_lo=float(lo[j]), train_hi=float(hi[j]))
    JB = pd.DataFrame(JB)

    # (d) action distributions: commanded offset from the current state and step-to-step jump (max over joints)
    AC = []
    for sk in tr:
        dq = np.abs(tr[sk]["a"] - tr[sk]["q"]).max(1); jump = np.abs(np.diff(tr[sk]["a"], axis=0)).max(1)[tr[sk]["ep"][1:] == tr[sk]["ep"][:-1]]
        AC.append(dict(set="demos", skill=sk, policy="training demos", dq_med=np.median(dq), dq_p95=np.percentile(dq, 95), jump_p95=np.percentile(jump, 95), jump_p99=np.percentile(jump, 99), jump_max=float(jump.max())))
    for (st, sk, pol), g in pd.DataFrame([dict(set="dev" if r["scene"] >= 60000 else "train", skill=r["skill"], policy=r["policy"], q=r["q"], a=r["a"]) for r in rows if r.get("n", 0) >= MIN_POLICY_STEPS]).groupby(["set", "skill", "policy"]):
        dq = np.concatenate([np.abs(x.a - x.q).max(1) for x in g.itertuples()]); jump = np.concatenate([np.abs(np.diff(x.a, axis=0)).max(1) for x in g.itertuples()])
        AC.append(dict(set=st, skill=sk, policy=pol, dq_med=np.median(dq), dq_p95=np.percentile(dq, 95), jump_p95=np.percentile(jump, 95), jump_p99=np.percentile(jump, 99), jump_max=float(jump.max())))
    AC = pd.DataFrame(AC)


    # ---------- scripted vs model ----------
    # (e) joint-state distributions: scripted demonstrations (training data), the cuRobo expert on the same scenes, each fine-tuned model
    def qstats(x):
        p = np.percentile(x, [5, 25, 50, 75, 95]); return dict(p5=p[0], p25=p[1], med=p[2], p75=p[3], p95=p[4], mean=float(x.mean()), sd=float(x.std()))
    JS = []
    for sk in tr:
        for j in range(7): JS.append(dict(set="demos", skill=sk, policy="scripted demos (training)", joint=j + 1, frames=len(tr[sk]["q"]), **qstats(tr[sk]["q"][:, j])))
    pooled = {}
    for r in rows:
        if r.get("n", 0) < MIN_POLICY_STEPS: continue
        key = ("dev" if r["scene"] >= 60000 else "train", r["skill"], r["policy"]); pooled.setdefault(key, []).append(r["q"])
    for (st, sk, pol), qs in pooled.items():
        q = np.vstack(qs)
        for j in range(7): JS.append(dict(set=st, skill=sk, policy=pol, joint=j + 1, frames=len(q), **qstats(q[:, j])))
    JS = pd.DataFrame(JS)

    # (f) each model run against the scripted run of the SAME scene, step by step
    #     reference: cuRobo expert (dev scenes), replayed demo (training scenes, S1), recorded demo of that run (S2-S4, joints only)
    wrapd = lambda a, b: (a - b + np.pi) % (2 * np.pi) - np.pi
    demo = {}
    for e in np.unique(TR["episode_index"]):
        m = TR["episode_index"] == e; sk = SKILL_ID[int(Counter(TR["skill.id"][m].tolist()).most_common(1)[0][0])]; off = 8 if sk == "S4" else 0
        demo[(tr_eps[int(e)]["index"], sk)] = dict(q=TR["observation.state"][m][:, off:off + 7].astype(float), t=TR["time.sim_s"][m] - TR["time.sim_s"][m][0], tcp=None, grip=None)
    valid = [r for r in rows if r.get("n", 0) >= MIN_POLICY_STEPS]
    refs = {(r["scene"], "S1"): r for r in valid if r["policy"] in REFERENCES}
    def ref_of(r):
        if r["skill"] == "S1" and (r["scene"], "S1") in refs: x = refs[(r["scene"], "S1")]; return dict(q=x["q"], t=x["t"], tcp=x["tcp"], grip=x["grip"], kind=x["policy"])
        d = demo.get((r["scene"], r["skill"])); return None if d is None else dict(d, kind="recorded demo")
    SV, SVC, FIRST = [], [], []
    for r in valid:
        if r["policy"] in REFERENCES: continue
        ref = ref_of(r)
        if ref is None: continue
        rel = r["skill"] != "S1"          # S2-S4 start after an expert prefix that can end in another arm configuration: compare motion from each run's own start
        n, m = len(r["q"]), len(ref["q"]); idx = np.minimum(np.arange(n), m - 1)
        dq = wrapd(r["q"] - (r["q"][0] if rel else 0), ref["q"][idx] - (ref["q"][0] if rel else 0))
        jd = np.linalg.norm(dq, axis=1)
        td = np.linalg.norm(r["tcp"] - ref["tcp"][idx], axis=1) * 1000 if ref["tcp"] is not None else None
        pdv = cKDTree(ref["tcp"]).query(r["tcp"])[0] * 1000 if ref["tcp"] is not None else None
        def first_sustained(mask):
            run = np.convolve(mask.astype(int), np.ones(8, int), "valid"); return float(r["t"][int(np.argmax(run >= 8))]) if (run >= 8).any() else None
        k = int(np.argmax((np.abs(dq) > 0.25).any(1))) if (np.abs(dq) > 0.25).any() else None
        w = r["t"] <= max(20.0, ref["t"][-1]); st = "dev" if r["scene"] >= 60000 else "train"
        SV.append(dict(policy=r["policy"], set=st, skill=r["skill"], scene=r["scene"], reference=ref["kind"], relative_to_start=rel,
                       t_joint_split=first_sustained(jd > 0.5), first_joint=(int(np.argmax(np.abs(dq[k]))) + 1 if k is not None else None),
                       t_path_split=(first_sustained(pdv > 50) if pdv is not None else None), joint_dev_mean=float(jd[w].mean()),
                       tcp_dev_mean_mm=(float(td[w].mean()) if td is not None else None), path_dev_mean_mm=(float(pdv[w].mean()) if pdv is not None else None),
                       **{f"j{j + 1}_dev": float(np.abs(dq[w, j]).mean()) for j in range(7)}))
        sec = np.floor(r["t"]).astype(int)
        for s in np.unique(sec[sec <= 40]):
            mm = sec == s
            SVC.append(dict(policy=r["policy"], set=st, skill=r["skill"], scene=r["scene"], sec=int(s), joint_dev=float(np.median(jd[mm])),
                            tcp_dev_mm=(float(np.median(td[mm])) if td is not None else None), **{f"j{j + 1}": float(np.median(np.abs(dq[mm, j]))) for j in range(7)}))
    SV, SVC = pd.DataFrame(SV), pd.DataFrame(SVC)
    agg = {"joint_dev": "median", "tcp_dev_mm": "median", **{f"j{j}": "median" for j in range(1, 8)}}
    sv_curves = SVC.groupby(["set", "skill", "policy", "sec"]).agg({**agg, "scene": "size"}).rename(columns={"scene": "n"}).reset_index()

    # (g) per-scene trajectories at 5 Hz for side-by-side plots (reference + every model on that scene)
    TRAJ = {}
    def pack(t, q, tcp=None, grip=None):
        s = slice(None, None, 3); o = dict(t=np.round(t[s], 2).tolist(), q=np.round(q[s], 3).tolist())
        if tcp is not None: o["tcp"] = np.round(tcp[s] * 1000).astype(int).tolist()
        if grip is not None: o["grip"] = np.round(grip[s], 3).tolist()
        return o
    for r in valid:
        if r["policy"] in REFERENCES: continue
        ref = ref_of(r)
        if ref is None: continue
        st = "dev" if r["scene"] >= 60000 else "train"; key = f"{st}_{r['skill']}_{r['scene']}"
        if key not in TRAJ: TRAJ[key] = dict(set=st, skill=r["skill"], scene=int(r["scene"]), reference=dict(name=ref["kind"], **pack(ref["t"], ref["q"], ref["tcp"], ref["grip"])), runs=[])
        TRAJ[key]["runs"].append(dict(policy=r["policy"], **pack(r["t"], r["q"], r["tcp"], r["grip"])))

    M = ED.merge(E[["policy", "set", "skill", "scene", "reach_gap_mm"]], on=["policy", "set", "skill", "scene"])
    L = M[(M.set == "dev") & (M.skill == "S1") & ~M.policy.isin(REFERENCES)]
    rho, p_rho = spearmanr(L.frac_out, L.reach_gap_mm)

    # ---------- write ----------
    E.drop(columns=["q", "a", "t", "c0", "cend", "tcp", "grip"]).to_csv(os.path.join(A.out, "episodes.csv"), index=False)
    C.to_csv(os.path.join(A.out, "comparisons.csv"), index=False)
    ED.to_csv(os.path.join(A.out, "drift_episodes.csv"), index=False); curves.to_csv(os.path.join(A.out, "drift_curves.csv"), index=False)
    JB.to_csv(os.path.join(A.out, "joint_shift.csv"), index=False); AC.to_csv(os.path.join(A.out, "action_shift.csv"), index=False)
    JS.to_csv(os.path.join(A.out, "joint_stats.csv"), index=False); SV.to_csv(os.path.join(A.out, "scripted_vs_model.csv"), index=False)
    sv_curves.to_csv(os.path.join(A.out, "scripted_vs_model_curves.csv"), index=False)
    json.dump(TRAJ, open(os.path.join(A.out, "trajectories.json"), "w"))
    res = dict(comparisons=C.to_dict("records"), summary=summ, excluded=excluded.to_dict("records"),
               episodes=E.drop(columns=["q", "a", "t", "c0", "cend", "tcp", "grip", "steps"], errors="ignore").to_dict("records"),
               scenes=dict(train_starts=TS.to_dict("records"), eval=EV.to_dict("records"), train_spacing_mm=dict(p50=float(np.median(self_mm)), p95=float(np.percentile(self_mm, 95)))),
               support={k: dict(p50=v["p50"], p99=v["p99"]) for k, v in SUP.items()}, drift_episodes=ED.to_dict("records"),
               drift_curves=curves.to_dict("records"), joint_shift=JB.to_dict("records"), joint_hist=HIST, action_shift=AC.to_dict("records"),
               drift_vs_reach=dict(spearman_rho=float(rho), p=float(p_rho), n=int(len(L))),
               joint_stats=JS.to_dict("records"), scripted_vs_model=SV.to_dict("records"), sv_curves=sv_curves.to_dict("records"))
    json.dump(res, open(os.path.join(A.out, "results.json"), "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("episodes", len(E), "comparisons", len(C), "drift rows", len(DR))

if __name__ == "__main__":
    main()
