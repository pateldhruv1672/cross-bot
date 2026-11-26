"""
Prepare a RoboPoint (wentao-yuan/robopoint-data, Apache-2.0) training subset for Cosmos-Reason2-2B pointing fine-tune.

Full robopoint_1432k.json has 1432K conversations across several source folders (object_ref, region_ref, coco,
gqa, ocr_vqa, text_vqa, VG_100K). We mix:
  - object reference (folder "object_ref")  -> "point to the X" style
  - free-space reference (folder "region_ref") -> "point to free space ..." style
  - a small slice of general VQA (gqa/text_vqa/coco) to resist catastrophic forgetting, per the brief.

Only rows whose image file actually exists locally (after extracting the downloaded tar.gz parts) are kept, and
the subset is capped to fit roughly N training steps within the laptop's GPU-time budget. Fixed seed; exact
image filenames and row ids used are recorded in subset_manifest.json so the run is reproducible.
"""
import argparse, json, random, hashlib
from pathlib import Path

SEED = 20261125


def folder_of(item):
    return item["image"].split("/")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-json", default="robopoint_1432k.json")
    ap.add_argument("--images-root", default="images")
    ap.add_argument("--n-object-ref", type=int, default=6000)
    ap.add_argument("--n-free-space", type=int, default=6000)
    ap.add_argument("--n-general-vqa", type=int, default=1500)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--out", default="robopoint_subset.json")
    args = ap.parse_args()

    rng = random.Random(SEED)
    data = json.load(open(args.manifest_json, encoding="utf-8"))
    images_root = Path(args.images_root)

    by_folder = {}
    for item in data:
        by_folder.setdefault(folder_of(item), []).append(item)
    print({k: len(v) for k, v in by_folder.items()})

    def sample_existing(pool, n):
        rng.shuffle(pool)
        kept = []
        for item in pool:
            if (images_root / item["image"]).exists():
                kept.append(item)
            if len(kept) >= n:
                break
        return kept

    obj_ref = sample_existing(by_folder.get("object_ref", []), args.n_object_ref)
    free_space = sample_existing(by_folder.get("region_ref", []), args.n_free_space)
    general = []
    for src in ("gqa", "text_vqa", "coco"):
        pool = by_folder.get(src, [])
        n = args.n_general_vqa // 3
        general += sample_existing(pool, n)

    all_items = obj_ref + free_space + general
    rng.shuffle(all_items)
    n_val = int(len(all_items) * args.val_frac)
    val_items, train_items = all_items[:n_val], all_items[n_val:]

    subset = {
        "seed": SEED,
        "source": "wentao-yuan/robopoint-data (Apache-2.0)",
        "counts": {"object_ref": len(obj_ref), "free_space": len(free_space), "general_vqa": len(general)},
        "train_ids": [it["id"] for it in train_items],
        "val_ids": [it["id"] for it in val_items],
        "train": train_items,
        "val": val_items,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(subset, f)
    digest = hashlib.sha256(json.dumps(subset["train_ids"] + subset["val_ids"]).encode()).hexdigest()[:16]
    print(f"train={len(train_items)} val={len(val_items)} ids_digest={digest}")


if __name__ == "__main__":
    main()
