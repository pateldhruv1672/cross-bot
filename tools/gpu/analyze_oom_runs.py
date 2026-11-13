"""Issue #68: analyse guarded runs (VRAM sampler CSV + label-free OOM screen) per the pre-registered criteria.

    python tools/gpu/analyze_oom_runs.py --runs DIR --ids A1,B1,A2,B2 [--extra name=vram.csv:err.log] --out results.json
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from crossbot.sim import vram_guard as VG  # noqa: E402

CRIT = Path(__file__).resolve().parents[2] / "docs" / "evidence" / "issue68_render_oom" / "analysis_criteria.json"


def viewpoint_windows(run_dir: Path):
    eps = sorted((run_dir / "capture").glob("*/steps.jsonl")) if (run_dir / "capture").exists() else []
    win = {}
    for ep in eps:
        for l in open(ep):
            s = json.loads(l); pv = s.get("perception_validation") or {}
            v = pv.get("viewpoint_id")
            if v:
                a = win.setdefault(v, [s["t_wall"], s["t_wall"]]); a[0] = min(a[0], s["t_wall"]); a[1] = max(a[1], s["t_wall"])
    return win


def per_run(run_dir: Path, crit):
    samples = VG.read_vram_csv(run_dir / "vram.csv")
    lines = open(run_dir / "stderr.log", encoding="utf-8", errors="replace").read().splitlines()
    scr = VG.screen_log(lines)
    an = VG.analyze(samples, scr, crit)
    g = json.loads((run_dir / "guarded_launch.json").read_text())
    pre = json.loads((run_dir / "vram_precheck.json").read_text())
    win = viewpoint_windows(run_dir)
    void = sorted(v for v, (a, b) in win.items() if any(bu["start"] - 2 <= b and bu["end"] + 2 >= a for bu in scr["bursts"]))
    wall_min = g["wall_s"] / 60.0
    hi = sum(1 for s in samples if s["used_mb"] >= 15500) * 5.0 / 60.0
    rows_needed = 0.9 * g["wall_s"] / 5.0
    t0 = samples[0]["t"] if samples else 0
    return {"precheck": pre["status"], "precheck_free_mb": pre["gpu"].get("free_mb"), "wall_s": g["wall_s"], "rc": g["rc"],
            "stopped_at_max_wall": g["stopped_at_max_wall"], "oom_lines": scr["n_errors"], "oom_lines_per_min": round(scr["n_errors"] / wall_min, 1),
            "bursts": len(scr["bursts"]), "burst_starts_s": [round(b["start"] - t0, 1) for b in scr["bursts"]],
            "median_used_mb": an.get("median_used_mb"), "peak_used_mb": an.get("peak_used_mb"), "minutes_ge_15500mb": round(hi, 2),
            "viewpoints_recorded": len(win), "viewpoints_voided": void, "sampler_rows": len(samples),
            "sampler_ok": len(samples) >= rows_needed and an.get("max_sample_gap_s", 99) <= 12, "analysis": an}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--ids", required=True)
    ap.add_argument("--extra", action="append", default=[]); ap.add_argument("--out", required=True)
    a = ap.parse_args(); crit = json.loads(CRIT.read_text())
    res = {"criteria": crit, "runs": {i: per_run(Path(a.runs) / i, crit) for i in a.ids.split(",")}}
    A = [r for k, r in res["runs"].items() if k.startswith("A")]; B = [r for k, r in res["runs"].items() if k.startswith("B")]
    red = bool(A and B and max(b["oom_lines_per_min"] for b in B) < min(x["oom_lines_per_min"] for x in A)
               and max(b["median_used_mb"] for b in B) <= min(x["median_used_mb"] for x in A) - 1000)
    elim = red and all(b["oom_lines"] == 0 for b in B)
    res["item1_headless"] = {"reduction_demonstrated": red, "oom_eliminated": elim,
                             "verdict": "oom_eliminated" if elim else ("reduction_demonstrated" if red else "not_demonstrated")}
    v = [r["analysis"]["verdict"] for r in res["runs"].values()]
    ref = sum(x.startswith("growth_refuted") for x in v); conf = sum(x == "growth_confirmed" for x in v)
    res["item3_growth"] = {"per_run": v, "verdict": "refuted" if ref >= 3 else ("confirmed" if conf >= 3 else "inconclusive")}
    extra = {}
    for e in a.extra:                                    # pre-existing data, labelled, not counted
        name, paths = e.split("=", 1); csvp, errp = paths.split(":")
        s = VG.read_vram_csv(csvp); scr = VG.screen_log(open(errp, encoding="utf-8", errors="replace").read().splitlines())
        extra[name] = VG.analyze(s, scr, crit)
    res["preexisting_not_counted"] = extra
    res["item2_guard"] = {"all_prechecks_ok": all(r["precheck"] == "ok" for r in res["runs"].values()),
                          "all_samplers_ok": all(r["sampler_ok"] for r in res["runs"].values())}
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("item1_headless", "item2_guard", "item3_growth")}))
    for k, r in res["runs"].items():
        print(k, {x: r[x] for x in ("wall_s", "oom_lines", "oom_lines_per_min", "bursts", "burst_starts_s", "median_used_mb", "peak_used_mb", "minutes_ge_15500mb", "viewpoints_recorded", "sampler_rows", "sampler_ok")},
              r["analysis"]["verdict"], "growth", r["analysis"].get("baseline_growth_mb"), "spikes", r["analysis"].get("n_spikes"), "/ret", r["analysis"].get("n_spikes_returned"),
              "in_spike", r["analysis"].get("bursts_in_spike"), "void", len(r["viewpoints_voided"]))


if __name__ == "__main__":
    main()
