"""Summarize collector-throughput benchmark runs (docs/assets/collector_throughput/PREREG.md). Reads only files the
collector wrote (run_log.jsonl, batch_*/summary.json, packed_stats.json, episode steps.jsonl) plus launch.json from
run_bench.sh. Never estimates: a metric that a run did not record is reported as null.

    python bench_summary.py --run base_r1=<dir> --run treat_r1=<dir> ... --pair base_r1:treat_r1 --out summary.json
"""
import argparse, json
from pathlib import Path
import numpy as np


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()] if Path(p).exists() else []


def run_metrics(d):
    d = Path(d); L = jl(d / "run_log.jsonl"); launch = json.loads((d / "launch.json").read_text()) if (d / "launch.json").exists() else {}
    t_play = next((r["t"] for r in L if r["kind"] == "phase" and r.get("name") in ("batch_play", "epoch_play")), None)
    t_done = next((r["t"] for r in L if r["kind"] == "run_done"), None); built = next((r for r in L if r["kind"] == "built"), None)
    eps = [r for r in L if r["kind"] == "episode"]; ticks = [r for r in L if r["kind"] == "tick"]
    bd = [r for r in L if r["kind"] == "batch_done"]; pd_ = next((r for r in L if r["kind"] == "pack_done"), None)
    calls = [r for r in L if r["kind"] == "planner_call"]
    wall = (t_done - t_play) if (t_play and t_done) else None; wall_launch = (t_done - launch["t_launch"]) if (t_done and launch.get("t_launch")) else None
    per = {}
    for e in eps:
        k = e["variant"]; s = per.setdefault(k, {"attempts": 0, "ok": 0}); s["attempts"] += 1; s["ok"] += bool(e.get("ok"))
    h = wall / 3600 if wall else None
    m = {"dir": str(d), "attempts": len(eps), "ok": sum(bool(e.get("ok")) for e in eps), "collection_wall_s": round(wall, 1) if wall else None,
         "wall_incl_launch_build_s": round(wall_launch, 1) if wall_launch else None, "build_s": built.get("s") if built else None,
         "attempts_per_h": round(len(eps) / h, 1) if h else None, "successes_per_h": round(sum(bool(e.get("ok")) for e in eps) / h, 1) if h else None,
         "attempts_per_h_incl_launch": round(len(eps) / (wall_launch / 3600), 1) if wall_launch else None,
         "per_skill": {k: dict(v, successes_per_h=round(v["ok"] / h, 1) if h else None) for k, v in sorted(per.items())},
         "stop_reason": next((r.get("stop_reason") for r in L if r["kind"] == "run_done"), "no run_done")}
    if pd_:                      # packed
        m.update({"mode": "continuous", "physics_s": pd_["sums_s"]["physics"], "render_s": pd_["sums_s"]["render"], "rounds_s": pd_["sums_s"]["rounds"],
                  "physics_step_ms": pd_["physics_step_ms"], "render_ms": pd_["render_ms"], "table_busy_fraction": pd_.get("table_busy_fraction"),
                  "idle_alignment_ticks": pd_.get("idle_alignment_ticks"), "instrument": pd_.get("instrument")})
    else:
        tk = sum(b["ticks"] for b in bd) or None
        busy = [((b.get("instrument") or {}).get("table_busy_fraction"), b["ticks"]) for b in bd]
        m.update({"mode": "barrier", "physics_s": round(sum((b.get("sums_s") or {}).get("physics", 0) for b in bd), 3) if bd and all("sums_s" in b for b in bd) else None,
                  "render_s": round(sum((b.get("sums_s") or {}).get("render", 0) for b in bd), 3) if bd and all("sums_s" in b for b in bd) else None,
                  "rounds_s": round(sum((b.get("sums_s") or {}).get("rounds", 0) for b in bd), 3) if bd and all("sums_s" in b for b in bd) else None,
                  "physics_step_ms_p50_by_batch": [b["physics_step_ms"]["p50"] for b in bd], "render_ms_p50_by_batch": [b["render_ms"]["p50"] for b in bd],
                  "table_busy_fraction": round(sum(f * t for f, t in busy) / tk, 4) if tk and all(f is not None for f, _ in busy) else None,
                  "instrument": (bd[-1].get("instrument") if bd else None)})
    ins = m.get("instrument") or {}
    m["record_write_s"] = ((ins.get("record") or {}).get("record_write") or {}).get("sum_s")
    m["planner_wall_s"] = round(sum(c["wall_s"] for c in calls), 3) if calls else None
    m["planner_service_s"] = round(sum(c.get("service_s") or 0 for c in calls), 3) if calls else None
    m["planner_calls"] = len(calls); m["planner_timeouts"] = sum(c["status"] == "timeout" for c in calls)
    av = [t["mem"]["avail_gib"] for t in ticks if "mem" in t]; sw = [t["mem"]["swap_used_gib"] for t in ticks if "mem" in t]
    m["mem_min_avail_gib"] = min(av) if av else None; m["swap_used_gib_first_max"] = [sw[0], max(sw)] if sw else None
    m["kit_error_count"] = sum(b.get("kit_error_count", 0) for b in bd)
    m["episodes"] = {f"t{e['table']}__{e['episode']}": {"ok": bool(e.get("ok")), "failure": e.get("failure"), "dir": e.get("dir"), "frames": e.get("frames")} for e in eps}
    return m


def traj_dev(da, db):
    ra = jl(Path(da) / "steps.jsonl"); rb = jl(Path(db) / "steps.jsonl"); n = min(len(ra), len(rb)); dq = 0.0; dob = 0.0
    for x, y in zip(ra[:n], rb[:n]):
        for s in x.get("arms", {}):
            dq = max(dq, float(np.max(np.abs(np.asarray(x["arms"][s]["q"]) - np.asarray(y["arms"].get(s, {}).get("q", x["arms"][s]["q"]))))))
        if x.get("object_pose") and y.get("object_pose"):
            dob = max(dob, float(np.max(np.abs(np.asarray(x["object_pose"]["pos"]) - np.asarray(y["object_pose"]["pos"])))))
    return {"steps": [len(ra), len(rb)], "max_abs_q_rad": round(dq, 6), "max_abs_object_pos_m": round(dob, 6)}


def agreement(A, Bm):
    keys = sorted(set(A["episodes"]) & set(Bm["episodes"])); same_ok = 0; same_fail = 0; dev = []; diff = []
    for k in keys:
        a_, b_ = A["episodes"][k], Bm["episodes"][k]
        same_ok += a_["ok"] == b_["ok"]; same_fail += (a_["failure"] == b_["failure"])
        if a_["ok"] != b_["ok"]:
            diff.append({"episode": k, "a": [a_["ok"], a_["failure"]], "b": [b_["ok"], b_["failure"]]})
        if a_.get("dir") and b_.get("dir") and Path(a_["dir"]).exists() and Path(b_["dir"]).exists():
            dev.append(dict(traj_dev(a_["dir"], b_["dir"]), episode=k))
    return {"matched": len(keys), "only_a": len(set(A["episodes"]) - set(Bm["episodes"])), "only_b": len(set(Bm["episodes"]) - set(A["episodes"])),
            "outcome_agree": same_ok, "failure_string_agree": same_fail, "disagreements": diff,
            "traj_max_abs_q_rad": max([x["max_abs_q_rad"] for x in dev] or [None]) if dev else None,
            "traj_max_abs_object_pos_m": max([x["max_abs_object_pos_m"] for x in dev] or [None]) if dev else None,
            "traj_identical_episodes": sum(x["max_abs_q_rad"] == 0 and x["max_abs_object_pos_m"] == 0 and x["steps"][0] == x["steps"][1] for x in dev),
            "traj": dev}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", action="append", default=[]); ap.add_argument("--pair", action="append", default=[]); ap.add_argument("--out", required=True)
    x = ap.parse_args(); R = {}
    for r in x.run:
        k, v = r.split("=", 1); R[k] = run_metrics(v)
    pairs = {p: agreement(R[p.split(":")[0]], R[p.split(":")[1]]) for p in x.pair}
    out = {"runs": {k: {kk: vv for kk, vv in v.items() if kk != "episodes"} for k, v in R.items()}, "pairs": pairs}
    Path(x.out).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: {kk: v.get(kk) for kk in ("mode", "attempts", "ok", "collection_wall_s", "attempts_per_h", "successes_per_h", "table_busy_fraction", "kit_error_count", "stop_reason")} for k, v in out["runs"].items()}, indent=1))
    print(json.dumps({p: {k: v for k, v in d.items() if k != "traj"} for p, d in pairs.items()}, indent=1)[:4000])
