#!/usr/bin/env python
"""E3 / S6 synthetic bench runner: every scenario x seed x condition through the real perception path
(crossbot.experiments.e3_object_memory). Writes per-episode JSONL + summary JSON (and hypothesis tests on held-out).

  python tools/experiments/e3_synthetic.py --split dev|heldout --out <dir> [--workers 8]"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
import numpy as np  # noqa: E402

from crossbot.experiments import e3_object_memory as E3  # noqa: E402

SPLITS = {"dev": list(range(0, 10)), "heldout": list(range(1000, 1050))}
NONVIS = ("occluded", "out_of_view", "contained")


def _one(args):
    sc, seed, c = args
    o = E3.run_synthetic_episode(sc, seed, c)
    s = o["score"]
    # keep the per-episode file small: drop per-row lists, keep the per-episode summaries the analysis needs
    o["summary"] = {"idsw": s["idsw"], "fn": s["fn"], "fp": s["fp"], "matches": s["matches"], "gt_instances": s["gt_instances"],
                    "final_memory_success": s["final_memory_success"], "pra": E3.episode_pra(s),
                    "pra_nonvisible": E3.episode_pra(s, NONVIS),
                    "pra_by_state": {st: E3.episode_pra(s, [st]) for st in E3.STATES},
                    "pos_err_xy_median": float(np.median([r["err_xy_m"] for r in s["pos_rows"]])) if s["pos_rows"] else None,
                    "switches": s["switches"][:20]}
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=list(SPLITS)); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(sc, seed, c) for sc in E3.SCENARIOS for seed in SPLITS[a.split] for c in E3.CONDITIONS]
    t0 = time.time()
    with Pool(a.workers) as p:
        res = p.map(_one, jobs, chunksize=4)
    head = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", REPO, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    with open(os.path.join(a.out, f"episodes_{a.split}.jsonl"), "w") as f:
        for o in res:
            s = o.pop("score")
            o["pra_rows_n"] = len(s["pra_rows"])
            f.write(json.dumps(o) + "\n")
            o["score"] = s
    summary = {}
    for sc in list(E3.SCENARIOS) + ["ALL"]:
        for c in E3.CONDITIONS:
            sel = [o["score"] for o in res if o["condition"] == c and (sc == "ALL" or o["scenario"] == sc)]
            ag = E3.aggregate(sel)
            ag["assoc_ms_per_step_mean"] = float(np.mean([o["assoc_ms_per_step"] for o in res if o["condition"] == c and (sc == "ALL" or o["scenario"] == sc)]))
            summary[f"{sc}|{c}"] = ag
    tests = {}

    def paired(sc_list, ca, cb, key, name):
        A = sorted([o for o in res if o["condition"] == ca and o["scenario"] in sc_list], key=lambda o: (o["scenario"], o["seed"]))
        B = sorted([o for o in res if o["condition"] == cb and o["scenario"] in sc_list], key=lambda o: (o["scenario"], o["seed"]))
        assert [(x["scenario"], x["seed"]) for x in A] == [(x["scenario"], x["seed"]) for x in B]
        tests[name] = E3.bootstrap_diff([x["summary"] for x in A], [x["summary"] for x in B], key=key)
    allsc = list(E3.SCENARIOS)
    paired(allsc, "stateless", "persistent", lambda s: s["pra_nonvisible"], "H1 PRA non-visible: persistent - stateless")
    paired(allsc, "persistent", "stateless", lambda s: s["idsw"], "H2 IDSW per episode: stateless - persistent")
    paired(["cover_shuffle", "cover_carry"], "persistent", "persistent+containment", lambda s: s["pra_by_state"]["contained"],
           "H3 PRA contained: (persistent+containment) - persistent")
    paired(allsc, "persistent", "persistent+containment", lambda s: s["pos_err_xy_median"] if s["pos_err_xy_median"] is not None else float("nan"),
           "H4 median position error: (persistent+containment) - persistent")
    paired(["cover_shuffle", "cover_carry"], "persistent+motion", "persistent+containment+motion", lambda s: s["pra_by_state"]["contained"],
           "D1 PRA contained: (persistent+containment+motion) - (persistent+motion)")
    paired(allsc, "persistent", "persistent+motion", lambda s: s["idsw"], "D2 IDSW per episode: (persistent+motion) - persistent")
    out = {"schema": "crossbot-e3/synthetic-v1", "evidence_class": "synthetic bench", "split": a.split,
           "seeds": SPLITS[a.split], "scenarios": list(E3.SCENARIOS), "conditions": list(E3.CONDITIONS),
           "motion_q_m_s": E3.MOTION_Q, "match_gate_m": E3.MATCH_GATE_M, "pra_tol_m": E3.PRA_TOL_M,
           "repo_head": head, "repo_dirty": bool(dirty), "wall_s": round(time.time() - t0, 1), "episodes": len(res),
           "summary": summary, "tests": tests}
    json.dump(out, open(os.path.join(a.out, f"summary_{a.split}.json"), "w"), indent=1)
    print(json.dumps({"episodes": len(res), "wall_s": out["wall_s"], "head": head, "dirty": bool(dirty), "tests": tests}, indent=1))


if __name__ == "__main__":
    main()
