"""
Build the fixed-seed Cosmos-Reason2 pointing training subset from RoboPoint (wentao-yuan/robopoint-data, Apache-2.0).
Only rows whose image was extracted by extract_hash_sample.py are eligible (the archives are not fully unpacked; see the
extracted_*.json listings for which archive parts were read). Per category, rows are sampled with a fixed seed up to a
cap; 3% of the sampled rows are held out as a validation split for loss monitoring (the reported pointing metric uses
Where2Place and BEHAVIOR, never these rows). Writes robopoint_subset.json with exact row ids and image names.
"""
import argparse, json, random, hashlib
from pathlib import Path
SEED = 20261125


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-json", default="robopoint_1432k.json"); ap.add_argument("--images", default="images")
    ap.add_argument("--n-object-ref", type=int, default=7000); ap.add_argument("--n-region-ref", type=int, default=7000)
    ap.add_argument("--n-text-vqa", type=int, default=1500); ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--out", default="robopoint_subset.json")
    a = ap.parse_args(); rng = random.Random(SEED)
    avail = set()
    listings = sorted(Path(a.images).glob("extracted_*.json"))
    for f in listings: avail |= set(json.load(open(f, encoding="utf-8"))["kept"])
    rows = json.load(open(a.manifest_json, encoding="utf-8"))
    pools = {"object_ref": [], "region_ref": [], "text_vqa": []}
    for r in rows:
        img = r.get("image")
        if img and img in avail and img.split("/")[0] in pools: pools[img.split("/")[0]].append(r)
    caps = {"object_ref": a.n_object_ref, "region_ref": a.n_region_ref, "text_vqa": a.n_text_vqa}
    chosen = []
    for k, pool in pools.items():
        pool.sort(key=lambda r: r["id"]); rng.shuffle(pool); chosen += pool[: caps[k]]
        print(k, "eligible rows", len(pool), "chosen", min(len(pool), caps[k]))
    rng.shuffle(chosen); nv = int(len(chosen) * a.val_frac)
    sub = {"seed": SEED, "source": "wentao-yuan/robopoint-data (Apache-2.0)", "listings": [f.name for f in listings],
           "counts": {k: sum(1 for r in chosen if r["image"].startswith(k)) for k in pools},
           "val": chosen[:nv], "train": chosen[nv:]}
    sub["ids_sha256"] = hashlib.sha256(json.dumps([r["id"] for r in chosen]).encode()).hexdigest()
    json.dump(sub, open(a.out, "w", encoding="utf-8"))
    print("train", len(sub["train"]), "val", len(sub["val"]), sub["counts"], sub["ids_sha256"][:16])


if __name__ == "__main__":
    main()
