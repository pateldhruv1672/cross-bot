"""Offline ("training") entrypoints of the RoboHarness baseline. RoboHarness trains no orchestration network and never
retrains its policies; what is built or learned offline is:

  build-banks        policy-specific episodic memory banks M_i from each policy's successful dataset trajectories
                     (paper Sec. 5: banks are initialised from the corresponding datasets): states s~ via FK,
                     gripper z, frozen SigLIP2/DINOv2 image and BGE text embeddings.
  calibrate-bridge   select the paper-unspecified Memory Bridge settings (C_svm, K_vis, segment radius, eps) on the
                     VALIDATION runs only: held-out pairwise ranking accuracy of the local progress estimator and
                     support coverage. Paper-fixed values (lambda 0.2, theta 0.9 / 0.02 / 10 s) are never tuned.
  evolve             the evolution phase: run development episodes with evolution enabled and save the validated
                     state (cards, parameters, routing code, grown banks) for a frozen test evaluation.
  download-behavior  fetch the BEHAVIOR 2025 challenge demonstrations of the six tasks for the pi0.5 banks.

  python -m crossbot.roboharness.train build-banks --config configs/roboharness/coffee_isaac.yaml
  python -m crossbot.roboharness.train calibrate-bridge --config configs/roboharness/coffee_isaac.yaml
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

from .bridge import MemoryBridge
from .cards import load_cards
from .config import load_config, resolve
from .encoders import make_encoders
from .memory import EpisodicBank, Node
from .ranksvm import pairwise_accuracy


def _coffee_nodes(data, ep, stride, enc, fk, cams, text_cache):
    S = data.states(ep); task = data.task(ep)
    if task not in text_cache:
        text_cache[task] = enc.text([task])[0]
    idx = list(range(0, len(S), stride))
    if idx[-1] != len(S) - 1:
        idx.append(len(S) - 1)
    frames = [[data.image(ep, f, c) for c in cams] for f in idx]
    E = enc.images_batch(frames)
    nodes = []
    for j, f in enumerate(idx):
        s, z = fk.raw_state(S[f])
        nodes.append(Node(task, s, z, {"siglip": E["siglip"][j], "dino": E["dino"][j]},
                          {"dataset": str(data.root), "episode": int(ep), "frame": int(f)}, text_cache[task]))
    return nodes


def build_banks(cfg: Dict[str, Any], limit: int = 0, only: str = "") -> Dict[str, Any]:
    tc = cfg["train"]["banks"]; enc = make_encoders(cfg.get("encoders", {}))
    cards = load_cards(cfg["cards"], resolve("."))
    report = {"started": time.time(), "encoders_fake": bool(getattr(enc, "fake", False)), "banks": {}}
    for pol, spec in tc.items():
        if only and pol not in only.split(","):
            continue
        out = resolve(cfg["banks"][pol])
        if spec["source"] == "coffee_lerobot":
            from .envs.lerobot_data import CAMS, LeRobotEpisodes
            from .kinematics import BimanualXArmFK
            data = LeRobotEpisodes(spec["root"]); fk = BimanualXArmFK(); cams = spec.get("cameras", list(CAMS))
            eps = sorted(data.split[spec.get("split", "train_all")])
            caps = set(cards[pol].subtasks)
            eps = [e for e in eps if "*" in caps or data.task(e) in caps]
            if spec.get("only_success", True):
                eps = [e for e in eps if _episode_success(data, e)]
            if limit:
                eps = eps[:limit]
            bank = EpisodicBank(pol, 28, 2, {"siglip": enc.dims["siglip"], "dino": enc.dims["dino"]}, enc.dims["text"])
            tcache = {}
            for i, e in enumerate(eps):
                bank.add_trajectory(_coffee_nodes(data, e, int(spec.get("stride", 3)), enc, fk, cams, tcache),
                                    source=f"dataset:{data.root.name}:{e}", meta={"episode": int(e), "task": data.task(e)})
                if (i + 1) % 10 == 0:
                    print(json.dumps({"policy": pol, "episodes": i + 1, "of": len(eps), "nodes": len(bank)}), flush=True)
        elif spec["source"] == "behavior_lerobot":
            bank = _behavior_bank(pol, spec, enc, limit)
        else:
            raise ValueError(f"unknown bank source {spec['source']}")
        bank.save(out)
        report["banks"][pol] = {"path": str(out), "nodes": len(bank), "trajectories": len(bank.trajs), "subtasks": bank.subtasks}
        print(json.dumps({"saved": pol, **report["banks"][pol]}), flush=True)
    return report


def _episode_success(data, ep) -> bool:
    """crossbot_episodes.jsonl labels.success (all serve100 skill episodes passed the segment verifier)."""
    if not hasattr(data, "_succ"):
        data._succ = {}
        p = data.root / "meta/crossbot_episodes.jsonl"
        if p.exists():
            for l in open(p, encoding="utf-8"):
                r = json.loads(l); data._succ[int(r["episode_index"])] = bool((r.get("labels") or {}).get("success", True))
    return data._succ.get(int(ep), True)


def _behavior_bank(pol, spec, enc, limit):
    """BEHAVIOR 2025 challenge demos (LeRobot v2.1 layout): proprio slices from OmniGibson PROPRIOCEPTION_INDICES."""
    import glob, pandas as pd
    from .state import raw_state
    root = resolve(spec["root"]); PI = spec["proprio_indices"]
    bank = EpisodicBank(pol, 28, 2, {"siglip": enc.dims["siglip"], "dino": enc.dims["dino"]}, enc.dims["text"])
    files = sorted(glob.glob(str(root / "data/task-*/episode_*.parquet")))
    tasks = set(spec.get("task_ids", []))
    files = [f for f in files if not tasks or int(Path(f).parent.name.split("-")[1]) in tasks]
    if limit:
        files = files[:limit]
    sl = lambda k: slice(*PI[k])
    for f in files:
        d = pd.read_parquet(f); P = np.stack(d[spec.get("proprio_key", "observation.state")].to_numpy())
        tid = int(Path(f).parent.name.split("-")[1]); text = spec["task_text"][str(tid)]
        g = enc.text([text])[0]; nodes = []
        vids = spec.get("video_glob")
        for i in range(0, len(P), int(spec.get("stride", 10))):
            p = P[i]; q = lambda x: np.array([x[3], x[0], x[1], x[2]])
            s = raw_state([{"pos": p[sl("eef_left_pos")], "quat": q(p[sl("eef_left_quat")])},
                           {"pos": p[sl("eef_right_pos")], "quat": q(p[sl("eef_right_quat")])}],
                          [p[sl("arm_left_qpos")], p[sl("arm_right_qpos")]])
            z = np.array([p[sl("gripper_left_qpos")].mean(), p[sl("gripper_right_qpos")].mean()])
            img = _behavior_frame(root, f, i, spec) if vids else None
            e = enc.image([img]) if img is not None else {"siglip": np.zeros(enc.dims["siglip"]), "dino": np.zeros(enc.dims["dino"])}
            nodes.append(Node(text, s, z, e, {"file": f, "frame": i}, g))
        bank.add_trajectory(nodes, source=f"behavior:{Path(f).name}")
    return bank


def _behavior_frame(root, parquet, i, spec):
    from .envs.lerobot_data import _decoder
    vp = Path(str(parquet).replace("/data/", "/videos/").replace(".parquet", ".mp4"))
    vp = vp.parent.parent / spec.get("video_key", "observation.images.rgb.head") / vp.parent.name / vp.name if spec.get("video_key") else vp
    dec = _decoder(str(vp)); t = i / float(spec.get("fps", 30))
    fr = dec.get_frames_played_at(seconds=[t]).data[0]
    return fr.permute(1, 2, 0).numpy()


def calibrate_bridge(cfg: Dict[str, Any], n_queries: int = 40) -> Dict[str, Any]:
    """Held-out check of the local progress estimator: for frames of VALIDATION episodes, retrieve anchors from the
    training bank, fit f_score, and measure pairwise ranking accuracy on the query's own held-out local segment, plus
    support coverage (fraction of held-out segment states within eps of S_ret)."""
    from .envs.lerobot_data import CAMS, LeRobotEpisodes
    from .kinematics import BimanualXArmFK
    cc = cfg["train"]["calibrate"]; enc = make_encoders(cfg.get("encoders", {}))
    pol = cc["policy"]; bank = EpisodicBank.load(resolve(cfg["banks"][pol]))
    data = LeRobotEpisodes(cc["root"]); fk = BimanualXArmFK(); rng = np.random.default_rng(int(cc.get("seed", 0)))
    val = sorted(data.split[cc.get("split", "val_all")]); queries = []
    for _ in range(n_queries):
        e = int(rng.choice(val)); L = data.length(e); f = int(rng.integers(5, max(L - 5, 6)))
        queries.append((e, f))
    grid = [dict(zip(cc["grid"].keys(), v)) for v in _product(cc["grid"].values())]
    rows = []
    tcache = {}
    qcache = {}
    for e, f in queries:
        S = data.states(e); task = data.task(e)
        if task not in tcache:
            tcache[task] = enc.text([task])[0]
        o = enc.image([data.image(e, f, c) for c in cc.get("cameras", list(CAMS))])
        lo, hi = max(0, f - 30), min(len(S), f + 31)
        Sq = np.stack([fk.raw_state(S[i])[0] for i in range(lo, hi)]); yq = np.arange(lo, hi) - f
        qcache[(e, f)] = (task, o, Sq, yq)
    for g in grid:
        br = MemoryBridge(dict(cfg.get("bridge", {}), **g))
        accs, covs = [], []
        for (e, f), (task, o, Sq, yq) in qcache.items():
            m = br.build(bank, task, tcache[task], o)
            if m is None:
                continue
            Sn = m.norm(Sq); a, n = pairwise_accuracy(m.raw_score(Sn), yq)
            if n:
                accs.append(a)
            covs.append(float(m.in_support(Sn).mean()))
        rows.append({**g, "val_pair_acc_mean": float(np.mean(accs)) if accs else None, "support_coverage_mean": float(np.mean(covs)) if covs else None,
                     "n": len(accs)})
        print(json.dumps(rows[-1]), flush=True)
    best = max((r for r in rows if r["val_pair_acc_mean"] is not None), key=lambda r: (r["val_pair_acc_mean"], r["support_coverage_mean"]), default=None)
    return {"policy": pol, "queries": len(queries), "rows": rows, "selected": best, "encoders_fake": bool(getattr(enc, "fake", False)),
            "note": "selection on validation runs only; paper-fixed lambda/theta/time limit untouched"}


def _product(lists):
    lists = [list(x) for x in lists]
    if not lists:
        yield (); return
    for v in lists[0]:
        for rest in _product(lists[1:]):
            yield (v,) + rest


def download_behavior(cfg):
    from huggingface_hub import snapshot_download
    dc = cfg["train"]["download_behavior"]
    pats = []
    for t in dc["task_ids"]:
        pats += [f"data/task-{t:04d}/*", f"meta/*"] + [f"videos/task-{t:04d}/{k}/*" for k in dc.get("video_keys", [])]
    return snapshot_download(dc["repo"], repo_type="dataset", local_dir=str(resolve(dc["local_dir"])), allow_patterns=pats, max_workers=8)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build-banks", "calibrate-bridge", "evolve", "download-behavior"])
    ap.add_argument("--config", required=True); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--queries", type=int, default=40); ap.add_argument("--out", default="")
    ap.add_argument("--policies", default="", help="build-banks: comma-separated subset")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.cmd == "build-banks":
        rep = build_banks(cfg, a.limit, a.policies)
    elif a.cmd == "calibrate-bridge":
        rep = calibrate_bridge(cfg, a.queries)
    elif a.cmd == "download-behavior":
        rep = {"path": download_behavior(cfg)}
    else:
        from .run_eval import evaluate
        cfg = dict(cfg); cfg["evolution"] = dict(cfg.get("evolution", {}), enabled=True)
        rep = evaluate(cfg, split="dev", save_state=True)
    out = Path(a.out) if a.out else resolve(cfg.get("train", {}).get("report_dir", "runs/roboharness")) / f"{a.cmd}_{int(time.time())}.json"
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({"report": str(out)}))


if __name__ == "__main__":
    main()
