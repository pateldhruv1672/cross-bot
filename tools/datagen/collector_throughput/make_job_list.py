"""Benchmark job list for the collector-throughput A/B (docs/assets/collector_throughput/PREREG.md).

Fixed TRAIN-split jobs only: the six press_button variants + cup_place/table_to_spout, 1.00x cup, cycled over the
8 tables exactly like multitable.assignment() cycles SKILLS (skill = SEVEN[(table + 8*generation) % 7]); fills follow
the same rule as assignment() (FILLS[(g + table) % 3] for jobs that need a cup). The index of (g, table) is
index_base + 16*g + table, moved by +1000 steps until config.split_of(...) == 'train' and the (task, variant, index)
is unused. Deterministic: no clock, no randomness.

    python tools/datagen/collector_throughput/make_job_list.py --out docs/assets/collector_throughput/job_list_bench_v1.json
"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from crossbot.datagen import config

SEVEN = [("press_button", v) for v in ("power", "one_cup", "two_cups", "hot_water_steam", "rinse", "ground_coffee")] + [("cup_place", "table_to_spout")]
FILLS = ("empty", "half", "full")
LAYOUTS_LEFT = [f"L{i}" for i in range(8)]


def build(generations=6, index_base=9100, layouts=None):
    layouts = list(layouts or LAYOUTS_LEFT); cfg = config.load(); used = set(); gens = []; moved = []
    for g in range(generations):
        row = []
        for i in range(len(layouts)):
            task, var = SEVEN[(i + len(layouts) * g) % len(SEVEN)]
            idx = index_base + 16 * g + i
            while config.split_of(task, var, idx, cfg["splits"]) != "train" or (task, var, idx) in used:
                idx += 1000
            if idx != index_base + 16 * g + i:
                moved.append([g, i, index_base + 16 * g + i, idx])
            used.add((task, var, idx))
            vcfg = cfg["tasks"][task]["variants"].get(var, {})
            needs_cup = task == "cup_place" or vcfg.get("needs_cup_under_spout")
            row.append({"task": task, "variant": var, "index": idx, "fill": FILLS[(g + i) % 3] if needs_cup else None, "scale": 1.0})
        gens.append(row)
    return {"meta": {"purpose": "collector-throughput benchmark (train split only, 1.00x)", "generations": generations, "index_base": index_base,
                     "rule": "skill = SEVEN[(table + n_tables*g) % 7]; index = index_base + 16*g + table, +1000 until train and unused; fill as multitable.assignment",
                     "moved_indices": moved, "split": "train"},
            "layouts": layouts, "generations": gens}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--generations", type=int, default=6)
    ap.add_argument("--index-base", type=int, default=9100); ap.add_argument("--layouts", default=",".join(LAYOUTS_LEFT))
    x = ap.parse_args()
    J = build(x.generations, x.index_base, x.layouts.split(","))
    Path(x.out).write_text(json.dumps(J, indent=1) + "\n")
    print(json.dumps({"out": x.out, "jobs": sum(len(r) for r in J["generations"]), "moved": len(J["meta"]["moved_indices"])}))
