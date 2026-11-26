"""40-of-90 stratified training sample per xArm skill (~44%) for the pi0.5 run, built as a SUPERSET of
split_train25.json so the 25% and 44% runs nest (Dhruv 2026-11-24 14:53 via coordinator).

Rule (same strata as split_train25.json): strata = collection shard batch (meta/crossbot_episodes.jsonl shard_batch).
Per skill, the per-stratum quota is the largest-remainder apportionment of N_PER_TASK over the strata in proportion
to their train-episode counts (ties in the remainder broken by random.Random(f"{seed}:{task}:quota")), then raised
to at least the stratum's count in split_train25.json; if raising overshoots N_PER_TASK, quotas are lowered again in
the strata with the largest surplus over their 25% count (random tie break), never below the 25% count.
Every split_train25 episode is kept; the extra episodes of a stratum are drawn from its remaining train episodes with
random.Random(f"{seed}:{task}:train44").sample. Validation is unchanged (split.json per_task val).
split.json and split_train25.json are not modified.

    python tools/pi05/make_train44.py --data <lerobot root with meta/ and split*.json> [--n-per-task 40 --seed 0]
"""
import argparse, collections, hashlib, json, math, os, random


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def apportion(counts, total, rng):
    """largest remainder: counts {stratum: n}, returns {stratum: q} with sum q == total"""
    n = sum(counts.values()); exact = {s: total * c / n for s, c in counts.items()}
    q = {s: math.floor(v) for s, v in exact.items()}
    left = total - sum(q.values())
    order = sorted(counts, key=lambda s: (-(exact[s] - q[s]), rng.random()))
    for s in order[:left]:
        q[s] += 1
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--n-per-task", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sp, s25p = os.path.join(a.data, "split.json"), os.path.join(a.data, "split_train25.json")
    split, s25 = json.load(open(sp)), json.load(open(s25p))
    assert s25["source_split_sha256"] == sha256(sp), "split_train25.json was made from a different split.json"
    meta = {int(json.loads(l)["episode_index"]): json.loads(l) for l in open(os.path.join(a.data, "meta", "crossbot_episodes.jsonl")) if l.strip()}
    out = {"_doc": __doc__.split("\n\n")[1].replace("\n", " "), "source_split": "split.json", "source_split_sha256": sha256(sp),
           "superset_of": "split_train25.json", "superset_of_sha256": sha256(s25p), "n_per_task": a.n_per_task,
           "seed": a.seed, "stratify_by": "shard_batch", "tasks": split["tasks"], "per_task": {}}
    for task in split["tasks"]:
        train = sorted(split["per_task"][task]["train"]); keep25 = set(s25["per_task"][task]["train"])
        assert keep25 <= set(train)
        strata = collections.defaultdict(list)
        for e in train:
            strata[meta[e]["shard_batch"]].append(e)
        counts = {s: len(v) for s, v in sorted(strata.items())}
        c25 = {s: sum(e in keep25 for e in v) for s, v in strata.items()}
        q = apportion(counts, a.n_per_task, random.Random(f"{a.seed}:{task}:quota"))
        q = {s: max(q[s], c25[s]) for s in q}
        rng_fix = random.Random(f"{a.seed}:{task}:fix")
        while sum(q.values()) > a.n_per_task:
            s = sorted([s for s in q if q[s] > c25[s]], key=lambda s: (-(q[s] - c25[s]), rng_fix.random()))[0]; q[s] -= 1
        rng = random.Random(f"{a.seed}:{task}:train44")
        chosen = []
        for s in sorted(strata):
            have = sorted(e for e in strata[s] if e in keep25)
            rest = sorted(e for e in strata[s] if e not in keep25)
            chosen += have + rng.sample(rest, q[s] - len(have))
        chosen = sorted(chosen)
        assert len(chosen) == a.n_per_task and keep25 <= set(chosen)
        out["per_task"][task] = {"n_train_full": len(train), "train": chosen, "val": split["per_task"][task]["val"],
                                 "added_over_train25": sorted(set(chosen) - keep25),
                                 "per_stratum": {s: [counts[s], q[s], c25[s]] for s in sorted(counts)}}
    out["train_all"] = sorted(e for t in out["per_task"].values() for e in t["train"])
    out["val_all"] = sorted(e for t in out["per_task"].values() for e in t["val"])
    dst = a.out or os.path.join(a.data, "split_train44.json")
    json.dump(out, open(dst, "w"), indent=1)
    print(json.dumps({"out": dst, "sha256": sha256(dst), "train": len(out["train_all"]), "val": len(out["val_all"])}))


if __name__ == "__main__":
    main()
