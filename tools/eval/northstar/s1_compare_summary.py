"""Results table for the preregistered S1 comparison (configs/eval/groot_c2s_s1_prereg.json).
Usage: python3 tools/eval/northstar/s1_compare_summary.py <out_root>   ->  <out_root>/results.json and results.md
Reads <out_root>/<policy>/b*/batch_*/summary.json and decisions.jsonl. Success = harness S1 rule_ok at the end of S1.
Lists every fallback: non-forced decisions, recoveries, exceptions, server errors, statistics-guard overrides, privileged inputs."""
import glob, json, math, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PRE = json.loads((ROOT / "configs/eval/groot_c2s_s1_prereg.json").read_text())
OUT = Path(sys.argv[1])


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def mcnemar(a, b):
    """exact two-sided McNemar on paired booleans (dict scene -> bool)"""
    common = sorted(set(a) & set(b)); x = sum(1 for s in common if a[s] and not b[s]); y = sum(1 for s in common if b[s] and not a[s]); n = x + y
    if n == 0:
        return {"pairs": len(common), "discordant": 0, "p": 1.0}
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(x, y) + 1)) / 2 ** n)
    return {"pairs": len(common), "a_only": x, "b_only": y, "p": round(p, 4)}


POSTHOC = {"groot_h2": {"component": "groot.s1", "note": "POST-HOC variant (Dhruv 2026-11-26 23:07): GR00T with execution horizon 2; not part of the preregistered protocol"}}
res = {"prereg": PRE["id"], "policies": {}}
for pol in PRE["order"] + [p for p in POSTHOC if (OUT / p).exists()]:
    spec = PRE["policies"].get(pol) or POSTHOC[pol]
    eps, fb = [], []
    for sj in sorted(glob.glob(str(OUT / pol / "b*" / "batch_*" / "summary.json"))):
        s = json.load(open(sj)); run = Path(sj).parents[1]
        for e in s.get("episodes", []):
            st = ((e.get("harness") or {}).get("stages") or [{}])[0]; m = st.get("measure") or {}
            name = e.get("episode") or e.get("name") or ""
            scene = next((int(p) for p in str(name).split("__") if p.isdigit()), None)
            eps.append({"scene": scene, "episode": name, "batch": run.name, "ok": bool(st.get("rule_ok")), "component": st.get("component"),
                        "failure": st.get("failure"), "exception": st.get("exception"), "cup_pos": m.get("cup_pos"), "tilt_deg": m.get("tilt_deg"),
                        "sim_s": st.get("sim_s"), "wall_s": st.get("wall_s")})
        dj = run / "decisions.jsonl"
        if dj.exists():
            for l in open(dj):
                d = json.loads(l)
                if d.get("kind") == "decision" and d.get("reason") != "forced by condition config":
                    fb.append({"batch": run.name, "table": d.get("table"), "what": "non-forced decision", "detail": d.get("reason")})
                if "recovery" in str(d.get("kind")):
                    fb.append({"batch": run.name, "table": d.get("table"), "what": "recovery", "detail": d.get("kind")})
    for e in eps:
        if e["exception"]:
            fb.append({"scene": e["scene"], "what": "exception", "detail": str(e["exception"])[:200]})
        if e["component"] and e["component"] != spec["component"]:
            fb.append({"scene": e["scene"], "what": "component other than the preregistered one", "detail": e["component"]})
    for lg in glob.glob(str(OUT / pol / "server_*.log")):
        for l in open(lg, errors="replace"):
            if '"exception"' in l or '"warning"' in l or "Traceback" in l:
                fb.append({"what": "server log", "detail": l.strip()[:200], "file": os.path.basename(lg)})
    if pol == "expert":
        fb.append({"what": "privileged input", "detail": "cuRobo expert uses the true cup pose from the simulator (reference, by design)"})
    k = sum(e["ok"] for e in eps); n = len(eps)
    res["policies"][pol] = {"posthoc": pol in POSTHOC, "note": spec.get("note"), "component": spec["component"], "successes": k, "episodes": n, "expected": PRE["episodes_per_policy"],
                            "wilson95": [max(0.0, x) for x in wilson(k, n)] if n else None, "episodes_detail": eps, "fallbacks": fb}
ok = {p: {e["scene"]: e["ok"] for e in v["episodes_detail"]} for p, v in res["policies"].items()}
res["paired"] = {"groot_vs_act": mcnemar(ok.get("groot", {}), ok.get("act", {})), "groot_vs_expert": mcnemar(ok.get("groot", {}), ok.get("expert", {}))}
if "groot_h2" in ok:
    res["paired_posthoc"] = {"groot_h2_vs_groot": mcnemar(ok["groot_h2"], ok.get("groot", {})), "groot_h2_vs_act": mcnemar(ok["groot_h2"], ok.get("act", {})),
                             "groot_h2_vs_expert": mcnemar(ok["groot_h2"], ok.get("expert", {}))}
(OUT / "results.json").write_text(json.dumps(res, indent=1))
lines = ["| policy | successes | 95% interval | fallbacks |", "|---|---|---|---|"]
for p, v in res["policies"].items():
    lines.append(f"| {p}{' (post-hoc)' if v['posthoc'] else ''} | {v['successes']}/{v['episodes']} (expected {v['expected']}) | {v['wilson95']} | {len(v['fallbacks'])} |")
lines += [""] + [f"{k}: {v}" for k, v in res.get("paired_posthoc", {}).items()]
lines += ["", f"GR00T vs ACT: {res['paired']['groot_vs_act']}", f"GR00T vs expert: {res['paired']['groot_vs_expert']}"]
(OUT / "results.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
