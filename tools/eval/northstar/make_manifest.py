"""Held-out scene manifest for the North Star coffee-chain evaluation (docs/eval/PROTOCOL_coffee_northstar.md).
Deterministic, no Isaac. Scenes come from the same SceneSampler, layout L0 and variant (cup_place/make_coffee, open cup,
flat_v2 tray) as the serve100 training data, at job indices disjoint from every training and validation run
(serve100 used indices <= 788). Scenes are natural sampler draws (nothing is overridden); they are grouped by the side
of the sampled handover spot:
  in_range   handover spot x >= +0.013 m (the side covered by the training runs)
  left_side  handover spot x <  +0.013 m (under-represented in training; reported separately as a stress set)
Groups: test_in_range 20 + test_left_side 10 (indices from 50000), dev_in_range 10 + dev_left_side 5 (indices from
60000; repair loop only, never test). Scenes whose sampling reports an error are skipped, as in data collection, and so
are scenes whose sampler split label is 'test' (held-out colours and instruction wording), so appearance stays in-distribution.
Usage: python tools/eval/northstar/make_manifest.py --train-indices <json list> --out docs/eval/northstar/heldout_manifest.json"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "envs")]
from crossbot.datagen import multitable as MT, randomize, config as C
import coffee_station as cs

HS_X_SPLIT = 0.013
PLAN = [("test", 50000, {"in_range": 20, "left_side": 10}), ("dev", 60000, {"in_range": 10, "left_side": 5})]


def geometry():
    lay = [l for l in json.loads((ROOT / "docs/assets/tray_support/flat_v1/mt_check/layouts.json").read_text())["layouts"] if l["id"] == "L0"][0]
    geo = MT.table_geometry(*lay["pose"]); geo["stand"] = cs.stand_pose(json.loads(randomize.setup_path().read_text()))
    return lay, geo


def scene(S, geo, cfg, i):
    j = C.Job("cup_place", "make_coffee", i, C.split_of("cup_place", "make_coffee", i, cfg["splits"]))
    with MT.mirrored_lid_regions(geo):
        return j, S.sample(j)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--train-indices", required=True, help="JSON list of every scene index used by training/validation runs")
    a = ap.parse_args(); used = set(json.loads(Path(a.train_indices).read_text()))
    lay, geo = geometry(); cfg = C.load(); S = randomize.SceneSampler(cfg, geo)
    tr_hs = []
    for i in sorted(used):
        j, sc = scene(S, geo, cfg, i)
        if not sc.get("error") and "handover_spot" in sc["fixtures"]:
            tr_hs.append(sc["fixtures"]["handover_spot"]["pos"][0])
    out = {"version": 1, "layout": "L0", "layout_pose": lay["pose"], "task": "cup_place", "variant": "make_coffee", "chain": "then-tray, open cup (lid parked)",
           "tray_support": "flat_v2", "handover_x_split_m": HS_X_SPLIT, "training_indices_n": len(used), "training_index_max": max(used),
           "training_handover_x": {"n": len(tr_hs), "left_side_n": sum(x < HS_X_SPLIT for x in tr_hs), "min": min(tr_hs), "max": max(tr_hs)},
           "arm_a": S.arm_a(), "groups": {}, "skipped": []}
    for split, base, want in PLAN:
        got = {k: [] for k in want}; i = base
        while any(len(got[k]) < n for k, n in want.items()):
            j, sc = scene(S, geo, cfg, i); i += 1
            if i - base > 5000:
                raise SystemExit(f"{split}: not enough scenes")
            if sc.get("error") or not sc["objects"] or "handover_spot" not in sc["fixtures"]:
                out["skipped"].append({"index": j.index, "reason": sc.get("error") or "no handover spot"}); continue
            if j.split == "test":       # the sampler's test split changes colours and instruction wording; keep appearance in-distribution
                out["skipped"].append({"index": j.index, "reason": "sampler split label test (held-out colours/instruction)"}); continue
            hs = sc["fixtures"]["handover_spot"]["pos"]; side = "in_range" if hs[0] >= HS_X_SPLIT else "left_side"
            if len(got[side]) >= want[side]:
                continue
            assert j.index not in used
            got[side].append({"index": j.index, "seed": j.seed, "split_label": j.split, "name": j.name,
                              "cup_start": [round(v, 4) for v in sc["objects"][0]["pos"]], "handover_spot": [round(v, 4) for v in hs],
                              "tray": [round(v, 4) for v in sc["fixtures"]["tray"]["pos"]], "tray_yaw_deg": round(sc["fixtures"]["tray"]["yaw_deg"], 2),
                              "distractors": len(sc["objects"]) - 1, "instruction": sc.get("instruction")})
        for k in want:
            out["groups"][f"{split}_{k}"] = got[k]
    idx = [r["index"] for g in out["groups"].values() for r in g]
    assert len(idx) == len(set(idx)) and not (set(idx) & used)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({"training_handover_x": out["training_handover_x"], **{k: [r["index"] for r in v] for k, v in out["groups"].items()}}))


if __name__ == "__main__":
    main()
