#!/usr/bin/env python
"""Render docs/results/strategies/S6_<date>.md tables from the E3 summary JSONs (synthetic + recorded)."""
import argparse
import json


def f(v, nd=3, pct=False):
    if v is None:
        return "–"
    return f"{100 * v:.1f}%" if pct else f"{v:.{nd}f}"


def mm(v):
    return "–" if v is None else f"{1000 * v:.1f}"


def table(summary, keys, conds, label):
    L = [f"| {label} | Condition | PRA all | PRA visible | PRA occluded | PRA out of view | PRA contained | PRA hidden+displaced | IDSW (eps with any) | FN | FP | MOTA | pos err med / p90 (mm) | final mem. success | assoc ms/step |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in keys:
        for c in conds:
            s = summary.get(f"{k}|{c}")
            if not s:
                continue
            b = s["pra_by_state"]
            g = lambda st: f"{f(b[st]['acc'], pct=True)} (n={b[st]['n']})" if st in b else "–"
            L.append(f"| {k} | {c} | {f(s['pra']['acc'], pct=True)} (n={s['pra']['n']}) | {g('visible')} | {g('occluded')} | {g('out_of_view')} | "
                     f"{g('contained')} | {g('not_visible_displaced')} | {s['idsw_total']} ({s['episodes_with_idsw']}/{s['episodes']}) | {s['fn']} | {s['fp']} | "
                     f"{f(s['mota'])} | {mm(s['pos_err_xy_m']['median'])} / {mm(s['pos_err_xy_m']['p90'])} | {f(s['final_memory_success'], pct=True)} | "
                     f"{f(s.get('assoc_ms_per_step_mean'), 2)} |")
    return "\n".join(L)


def tests_table(tests):
    L = ["| Test | n | mean diff | 95 % CI |", "|---|---|---|---|"]
    for k, v in tests.items():
        L.append(f"| {k} | {v.get('n')} | {f(v.get('mean_diff'), 4)} | [{f(v['ci95'][0], 4)}, {f(v['ci95'][1], 4)}] |" if v.get("n") else f"| {k} | 0 | – | – |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic"); ap.add_argument("--recorded")
    a = ap.parse_args()
    if a.synthetic:
        s = json.load(open(a.synthetic))
        print("### Synthetic bench (evidence class: synthetic bench)\n")
        print(table(s["summary"], ["ALL"], s["conditions"], "Scenario") + "\n")
        print(table(s["summary"], s["scenarios"], s["conditions"], "Scenario") + "\n")
        print(tests_table(s["tests"]) + "\n")
    if a.recorded:
        r = json.load(open(a.recorded))
        print("### Recorded sim data (evidence class: recorded sim data, Isaac + SAM 3, privileged GT for scoring only)\n")
        keys = sorted({k.split("|")[0] for k in r["summary"]})
        conds = []
        for k in r["summary"]:
            c = k.split("|")[1]
            if c not in conds:
                conds.append(c)
        print(table(r["summary"], keys, conds, "Cameras") + "\n")
        print(tests_table(r.get("tests", {})) + "\n")


if __name__ == "__main__":
    main()
