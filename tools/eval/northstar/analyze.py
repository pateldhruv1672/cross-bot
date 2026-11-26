"""Results for docs/eval/PROTOCOL_coffee_northstar.md: per-stage and full-chain success with Wilson 95% intervals,
time, aborts, failed attempts, lookahead calibration (Brier, ECE 10 bins) and paired exact McNemar tests.
python tools/eval/northstar/analyze.py --runs <run_dir> [<run_dir> ...] --out results.json
Each run dir holds decisions.jsonl and batch_000/summary.json; condition = harness.json mode (C1 runs without harness)."""
import argparse, json, math
from collections import defaultdict
from pathlib import Path


def wilson(k, n, z=1.959964):
    if n == 0:
        return None
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value on discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c); p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def brier_ece(pairs, bins=10):
    pairs = [(float(p), int(y)) for p, y in pairs if p is not None]
    if not pairs:
        return None
    brier = sum((p - y) ** 2 for p, y in pairs) / len(pairs); ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        sel = [(p, y) for p, y in pairs if (lo <= p < hi) or (b == bins - 1 and p == 1.0)]
        if sel:
            ece += len(sel) / len(pairs) * abs(sum(p for p, _ in sel) / len(sel) - sum(y for _, y in sel) / len(sel))
    return {"n": len(pairs), "brier": round(brier, 4), "ece": round(ece, 4)}


def load_run(rd):
    rd = Path(rd); cfg = json.loads((rd / "harness.json").read_text()) if (rd / "harness.json").exists() else {}
    summ = json.loads((rd / "batch_000" / "summary.json").read_text())
    dec = [json.loads(l) for l in open(rd / "decisions.jsonl")] if (rd / "decisions.jsonl").exists() else []
    eps = [e for e in summ["episodes"] if e.get("role", "real") == "real"]
    return cfg, eps, dec, summ["stats"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); per = defaultdict(list); calib = defaultdict(list); look = defaultdict(list)
    for rd in a.runs:
        cfg, eps, dec, stats = load_run(rd); cond = cfg.get("mode", "C1"); group = cfg.get("scene_group", "?")
        for e in eps:
            h = e.get("harness") or {}
            if h:
                st = {}
                for s_ in h.get("stages", []):          # a recovered stage counts as ok if its last attempt succeeded
                    if s_.get("stage"):
                        st[s_["stage"]] = bool(s_.get("ok"))
            else:                                      # C1: collect.run_make_coffee stage names
                nm = {"to_spout": "S1", "press_one_cup": "S2", "wait_brew": "brew", "to_handover": "S3", "handover_to_tray": "S4"}
                st = {nm[s_["stage"]]: bool(s_.get("ok")) for s_ in e.get("stages", []) if s_.get("stage") in nm}
            per[cond].append({"scene": e["episode"], "group": group, "ok": bool(e.get("ok")), "stages": st, "sim_s": e.get("sim_s"), "wall_s": e.get("wall_s"),
                              "failed_attempts": h.get("failed_attempts"), "failure": e.get("failure"), "lookahead_wall_s": h.get("lookahead_wall_s"),
                              "invalid": bool(e.get("aborted") or e.get("invalid_reset")), "run": str(rd)})
        crit = {(d["request"], d["slot"]): d.get("p") for d in dec if d.get("kind") == "critic"}
        outs = [d for d in dec if d.get("kind") == "outcome" and d.get("stage") in ("S3", "S4")]
        for d in dec:
            if d.get("kind") == "lookahead":
                look[cond].append({"wall_s": d.get("wall_s"), "wait_sim_s": d.get("wait_sim_s"), "chosen": d.get("chosen"), "candidates": len(d.get("candidates", []))})
                ch = next((c for c in d.get("candidates", []) if c.get("offset") == d.get("chosen")), None)
                actual = all(o.get("ok") for o in outs) and len({o["stage"] for o in outs}) == 2
                if ch is not None:
                    calib[cond + ":rollout"].append((ch.get("pred"), actual))
                    calib[cond + ":critic"].append((crit.get((d.get("request"), ch.get("slot"))), actual))
    res = {"conditions": {}, "calibration": {k: brier_ece(v) for k, v in calib.items()}, "lookahead": dict(look), "paired": {}}
    for cond, rows in per.items():
        out = {}
        for grp in sorted({r["group"] for r in rows}):
            rr = [r for r in rows if r["group"] == grp and not r["invalid"]]; k = sum(r["ok"] for r in rr)
            stages = {}
            for s in ("S1", "S2", "brew", "S3", "S4"):
                att = [r["stages"][s] for r in rr if s in r["stages"]]
                stages[s] = {"n": len(att), "ok": sum(att), "wilson95": wilson(sum(att), len(att))}
            out[grp] = {"n": len(rr), "chain_ok": k, "chain_rate": round(k / len(rr), 4) if rr else None, "wilson95": wilson(k, len(rr)), "stages": stages,
                        "invalid": sum(r["invalid"] for r in rows if r["group"] == grp), "failed_attempts": sum(r["failed_attempts"] or 0 for r in rr)}
        res["conditions"][cond] = out
    for x, y in (("C4", "C1"), ("C5", "C4"), ("C6", "C4")):
        if x in per and y in per:
            A = {r["scene"]: r["ok"] for r in per[x] if not r["invalid"]}; B = {r["scene"]: r["ok"] for r in per[y] if not r["invalid"]}
            common = sorted(set(A) & set(B)); b = sum(A[s] and not B[s] for s in common); c = sum(B[s] and not A[s] for s in common)
            res["paired"][f"{x}_vs_{y}"] = {"n": len(common), f"{x}_only": b, f"{y}_only": c, "mcnemar_exact_p": round(mcnemar_exact(b, c), 4)}
    Path(a.out).write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)[:3000])


if __name__ == "__main__":
    main()
