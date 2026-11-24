"""Aggregate E5 allocation runs (crossbot/experiments/alloc_e5.py JSONL) into the pre-registered tables.
Usage: python tools/strategies/alloc_e5_report.py --runs a.jsonl b.jsonl ... --json out.json --md out.md --label heldout
Analysis per docs/strategies/alloc_PREREG.md: means per (workload, fleet, condition); paired difference vs claim with a
percentile bootstrap 95% CI (10,000 resamples, numpy seed 0) for operator completion and, on seeds where both runs
completed every operator task, mean operator latency."""
import argparse, collections, json, statistics
import numpy as np

ORDER = ["claim", "fixed", "discussion_det", "negotiation_det", "discussion_llm", "negotiation_llm"]


def load(paths):
    rows = []
    for p in paths:
        for line in open(p):
            if line.strip():
                rows.append(json.loads(line))
    return rows


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 3) if xs else None


def boot(d, n=10000, seed=0):
    d = np.asarray([x for x in d if x is not None], dtype=float)
    if len(d) == 0:
        return None
    rng = np.random.default_rng(seed)
    m = rng.choice(d, size=(n, len(d)), replace=True).mean(axis=1)
    return [round(float(d.mean()), 3), round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3), int(len(d))]


def summarise(rows):
    errs = [r for r in rows if r.get("harness_error")]
    ok = [r for r in rows if not r.get("harness_error")]
    groups = collections.defaultdict(list)
    for r in ok:
        groups[(r["workload"], r["fleet"], r["condition"])].append(r)
    by_seed = {(r["workload"], r["fleet"], r["condition"], r["seed"]): r for r in ok}
    out = []
    for (wl, fl, cond), v in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], ORDER.index(kv[0][2]))):
        c = collections.Counter()
        for r in v:
            for k, x in r["conflicts"].items():
                c[k] += int(x)
        ntask = sum(r["n_tasks"] for r in v)
        row = {"workload": wl, "fleet": fl, "condition": cond, "n_runs": len(v),
               "operator_completion": mean(r["operator_completion_rate"] for r in v),
               "all_task_completion": mean(r["completion_rate"] for r in v),
               "serve_delivered": round(sum(r["serve_delivered"] for r in v) / len(v), 3),
               "mean_operator_latency_s": mean(r["mean_operator_latency_s"] for r in v),
               "mean_alloc_latency_s": mean(r["mean_alloc_latency_s"] for r in v),
               "makespan_s": mean(r["makespan_s"] for r in v),
               "alloc_messages_per_run": mean(r["messages"]["alloc_total"] for r in v),
               "alloc_messages_per_task": round(sum(r["messages"]["alloc_total"] for r in v) / ntask, 3) if ntask else None,
               "llm_calls_per_run": mean(r["llm"]["calls"] for r in v), "llm_errors": sum(r["llm"]["errors"] for r in v),
               "llm_invalid": sum(r["llm"]["invalid"] for r in v), "llm_wall_s_per_run": mean(r["llm"]["wall_s"] for r in v),
               "llm_tokens_per_run": mean(r["llm"]["tokens"] for r in v),
               "conflicts_total": dict(c), "runtime_errors": sum(len(r.get("errors") or []) for r in v),
               "assignment": dict(collections.Counter(f"{k}->{rb}" for r in v for k, rb, st in r["assignment_list"] if st == "completed"))}
        if cond != "claim":
            dc, dl = [], []
            for r in v:
                b = by_seed.get((wl, fl, "claim", r["seed"]))
                if b is None:
                    continue
                dc.append(r["operator_completion_rate"] - b["operator_completion_rate"])
                if r["operator_completion_rate"] == 1.0 and b["operator_completion_rate"] == 1.0:
                    dl.append(r["mean_operator_latency_s"] - b["mean_operator_latency_s"])
            row["d_operator_completion_vs_claim"] = boot(dc)
            row["d_operator_latency_vs_claim_paired_complete"] = boot(dl)
        out.append(row)
    return out, errs


def md_table(summary, label):
    L = [f"| workload | fleet | condition | n | op. completion | serve delivered | op. latency s | alloc latency s | makespan s | alloc msgs/task | LLM calls/run | conflicts | Δcompletion vs claim [95% CI] | Δlatency vs claim [95% CI] (n) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in summary:
        cf = {k: v for k, v in r["conflicts_total"].items() if v}
        dc, dl = r.get("d_operator_completion_vs_claim"), r.get("d_operator_latency_vs_claim_paired_complete")
        f = lambda b: "" if b is None else f"{b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}]" + (f" ({b[3]})" if len(b) > 3 else "")
        L.append(f"| {r['workload']} | {r['fleet']} | {r['condition']} | {r['n_runs']} | {r['operator_completion']} | {r['serve_delivered']} | "
                 f"{r['mean_operator_latency_s']} | {r['mean_alloc_latency_s']} | {r['makespan_s']} | {r['alloc_messages_per_task']} | "
                 f"{r['llm_calls_per_run']} | {json.dumps(cf) if cf else '0'} | {f(dc)} | {f(dl)} |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--json"); ap.add_argument("--md"); ap.add_argument("--label", default="")
    a = ap.parse_args()
    rows = load(a.runs)
    summary, errs = summarise(rows)
    if a.json:
        json.dump({"label": a.label, "n_runs": len(rows), "harness_errors": [{k: e.get(k) for k in ("seed", "fleet", "workload", "condition", "harness_error")} for e in errs],
                   "summary": summary}, open(a.json, "w"), indent=1)
    t = md_table(summary, a.label)
    if a.md:
        open(a.md, "w").write(t + "\n")
    print(t)
    print(f"runs {len(rows)}, harness errors {len(errs)}")


if __name__ == "__main__":
    main()
