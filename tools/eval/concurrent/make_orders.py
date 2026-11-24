"""Order stream manifest for the concurrent coffee-lab protocol (docs/eval/PROTOCOL_coffee_concurrent.md, sections 2-3).
Deterministic from the seed only (never from a condition), no Isaac, no model. Per episode seed:
  K = 4 orders; order 1 arrives at t = 0 s (the episode starts with one pending order), each later order after an
  inter-arrival gap drawn uniform [20, 60] s simulated; each order's guest table is drawn uniformly from the layout's
  delivery tables (envs/coffee_lab/layout.yaml `deliveries`); each order gets a cup scene index for the xArm cell
  (seed * 10 + k), disjoint from training (<= 788) and from protocol v1 (50000-61xxx).
Groups: dev 70000-70009, test 71000-71019.
Usage: python tools/eval/concurrent/make_orders.py --out docs/eval/concurrent/orders_manifest.json"""
import argparse, hashlib, json, random
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[3]
K, GAP, GROUPS = 4, (20.0, 60.0), {"dev": range(70000, 70010), "test": range(71000, 71020)}


def tables():
    lay = yaml.safe_load((ROOT / "envs/coffee_lab/layout.yaml").read_text())
    return [d["table"] for d in lay["deliveries"]]


def episode(seed, tabs):
    rng = random.Random(f"crossbot-concurrent-v2/{seed}")      # string seed: stable across Python versions
    t, orders = 0.0, []
    for k in range(K):
        if k:
            t += rng.uniform(*GAP)
        orders.append({"k": k, "arrive_s": round(t, 3), "table": rng.choice(tabs), "cup_scene_index": seed * 10 + k})
    return {"seed": seed, "orders": orders}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    tabs = tables()
    man = {"protocol": "PROTOCOL_coffee_concurrent.md v2", "generator": "tools/eval/concurrent/make_orders.py",
           "K": K, "gap_s": list(GAP), "tables": tabs,
           "groups": {g: [episode(s, tabs) for s in r] for g, r in GROUPS.items()}}
    body = json.dumps(man, indent=1, sort_keys=True) + "\n"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(body)
    print(a.out, hashlib.sha256(body.encode()).hexdigest())


if __name__ == "__main__":
    main()
