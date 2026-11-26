"""
BEHAVIOR-1K -> RoboPoint-style EVALUATION set builder (eval-only, no training data here).

Samples across MANY TASKS (behavior-1k/2025-challenge-demos, MIT) to build held-out pointing eval items in
RoboPoint's own answer format: a list of normalized (x, y) points in [0, 1].

Two label kinds, both derived purely from the per-frame segmentation mask + ins_id_mapping (no camera
intrinsics/extrinsics needed):
  (a) object reference: "point to <object name>" -> points sampled inside that object's instance mask.
  (b) free-space / placement reference: for a 'place on'/'put' skill segment, use a frame BEFORE the object is
      placed (never the end frame where it already rests there -> no leakage) and point to empty surface pixels
      near the target surface's mask.

Object names come from meta/episodes/.../episode_*.json 'ins_id_mapping' (pixel id -> USD prim path containing
the object instance name, e.g. /World/scene_0/radio_89/base_link/visuals -> "radio_89"), matched against the
annotation file's skill_annotation[*].object_id names.

Output: one JSON manifest (behavior_eval_manifest.json) with exact episode/frame/file provenance, a fixed seed,
and extracted PNG frames + mask overlays for eyeballing. Nothing here is used for training.
"""
import argparse, json, os, random, re, hashlib
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None
from huggingface_hub import HfApi, hf_hub_download

REPO = "behavior-1k/2025-challenge-demos"
SEED = 20261125

NAME_RE = re.compile(r"/World/scene_0/([A-Za-z0-9_]+)/")


def object_name_from_prim_path(path):
    m = NAME_RE.search(path)
    return m.group(1) if m else None


def load_episode(task_chunk, episode_idx, cache_token):
    ann_path = f"annotations/{task_chunk}/episode_{episode_idx:08d}.json"
    meta_path = f"meta/episodes/{task_chunk}/episode_{episode_idx:08d}.json"
    ann_local = hf_hub_download(REPO, ann_path, repo_type="dataset", token=cache_token)
    meta_local = hf_hub_download(REPO, meta_path, repo_type="dataset", token=cache_token)
    ann = json.load(open(ann_local, encoding="utf-8"))
    meta = json.load(open(meta_local, encoding="utf-8"))
    ins_map = json.loads(meta["ins_id_mapping"])  # str(pixel_id) -> usd prim path
    return ann, meta, ins_map, ann_path, meta_path


def extract_frame(task_chunk, episode_idx, video_key, frame_idx, cache_token, out_dir):
    """Extract one frame from an mp4 modality video with ffmpeg (no full video decode into memory)."""
    video_path = f"videos/{task_chunk}/{video_key}/episode_{episode_idx:08d}.mp4"
    local_mp4 = hf_hub_download(REPO, video_path, repo_type="dataset", token=cache_token)
    out_png = out_dir / f"{task_chunk}_{episode_idx:08d}_{video_key.replace('.', '_')}_{frame_idx:06d}.png"
    if not out_png.exists():
        import subprocess
        # fps=30 per meta/info.json; seek by frame index / fps
        ts = frame_idx / 30.0
        cmd = ["ffmpeg", "-y", "-ss", f"{ts:.3f}", "-i", local_mp4, "-frames:v", "1", str(out_png)]
        subprocess.run(cmd, check=True, capture_output=True)
    return out_png


def mask_from_seg(seg_png_path, instance_ids):
    img = cv2.imread(str(seg_png_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3:
        # seg_instance_id is typically encoded in one channel after render->video roundtrip; use first channel
        ids = img[..., 0].astype(np.int32)
    else:
        ids = img.astype(np.int32)
    mask = np.isin(ids, list(instance_ids))
    return mask


def points_in_mask(mask, n=4, rng=None):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return []
    rng = rng or random.Random(0)
    idxs = rng.sample(range(len(xs)), min(n, len(xs)))
    h, w = mask.shape
    return [(round(float(xs[i]) / w, 3), round(float(ys[i]) / h, 3)) for i in idxs]


def free_space_points(mask_target, mask_all_objects, n=4, rng=None, dilate_px=40):
    """Empty pixels near the target surface mask but not covered by any object mask."""
    h, w = mask_target.shape
    ys, xs = np.nonzero(mask_target)
    if len(xs) == 0:
        return []
    y0, y1 = max(0, ys.min() - dilate_px), min(h, ys.max() + dilate_px)
    x0, x1 = max(0, xs.min() - dilate_px), min(w, xs.max() + dilate_px)
    region_free = ~mask_all_objects[y0:y1, x0:x1] & mask_target[y0:y1, x0:x1]
    ys2, xs2 = np.nonzero(region_free)
    if len(xs2) == 0:
        return []
    rng = rng or random.Random(0)
    idxs = rng.sample(range(len(xs2)), min(n, len(xs2)))
    return [(round(float(xs2[i] + x0) / w, 3), round(float(ys2[i] + y0) / h, 3)) for i in idxs]


def build_manifest(task_chunks, episodes_per_task, out_dir, token):
    out_dir = Path(out_dir)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    items = []
    api = HfApi(token=token)
    files = set(api.list_repo_files(REPO, repo_type="dataset"))

    for task_chunk in task_chunks:
        ep_files = sorted(f for f in files if f.startswith(f"annotations/{task_chunk}/"))
        ep_idxs = []
        for f in ep_files:
            m = re.search(r"episode_(\d+)\.json", f)
            if m:
                ep_idxs.append(int(m.group(1)))
        rng.shuffle(ep_idxs)
        chosen = ep_idxs[:episodes_per_task]
        for ep in chosen:
            try:
                ann, meta, ins_map, ann_path, meta_path = load_episode(task_chunk, ep, token)
            except Exception as e:
                items.append({"error": str(e), "task_chunk": task_chunk, "episode": ep})
                continue
            # --- object reference items: pick a skill segment, use its START frame, point to its object(s) ---
            for seg in ann.get("skill_annotation", [])[:3]:
                obj_names = [n for grp in seg.get("object_id", []) for n in grp]
                if not obj_names:
                    continue
                frame_start = seg["frame_duration"][0]
                try:
                    seg_png = extract_frame(task_chunk, ep, "observation.images.seg_instance_id.head",
                                             frame_start, token, frames_dir)
                except Exception as e:
                    continue
                target_name = obj_names[0]
                inst_ids = [int(k) for k, v in ins_map.items() if object_name_from_prim_path(v) == target_name]
                if not inst_ids:
                    continue
                mask = mask_from_seg(seg_png, inst_ids) if cv2 else None
                if mask is None or mask.sum() < 20:
                    continue
                pts = points_in_mask(mask, n=4, rng=rng)
                if not pts:
                    continue
                rgb_png = extract_frame(task_chunk, ep, "observation.images.rgb.head", frame_start, token, frames_dir)
                items.append({
                    "kind": "object_reference",
                    "task_chunk": task_chunk, "episode": ep, "skill_idx": seg["skill_idx"],
                    "object_name": target_name, "frame": frame_start,
                    "image": str(rgb_png), "seg_image": str(seg_png),
                    "points": pts, "provenance": {"ann_path": ann_path, "meta_path": meta_path},
                })

            # --- free-space / placement items: for 'place on'/'put' segments, label the frame BEFORE
            #     placement (seg start), pointing to empty surface near the target, not the final rest frame ---
            for seg in ann.get("skill_annotation", []):
                if seg.get("skill_description") and "place" in seg["skill_description"][0]:
                    names = [n for grp in seg.get("object_id", []) for n in grp]
                    if len(names) < 2:
                        continue
                    surface_name = names[-1]  # e.g. ["radio_89", "coffee_table_koagbh_0"] -> surface
                    moving_name = names[0]
                    frame_before = seg["frame_duration"][0]  # BEFORE placement completes; object not yet resting
                    try:
                        seg_png = extract_frame(task_chunk, ep, "observation.images.seg_instance_id.head",
                                                 frame_before, token, frames_dir)
                    except Exception:
                        continue
                    surf_ids = [int(k) for k, v in ins_map.items() if object_name_from_prim_path(v) == surface_name]
                    all_obj_ids = [int(k) for k, v in ins_map.items()
                                   if object_name_from_prim_path(v) not in (None, "background", "unlabelled")]
                    if not surf_ids or cv2 is None:
                        continue
                    mask_surf = mask_from_seg(seg_png, surf_ids)
                    mask_all = mask_from_seg(seg_png, all_obj_ids)
                    if mask_surf is None or mask_surf.sum() < 20:
                        continue
                    pts = free_space_points(mask_surf, mask_all, n=4, rng=rng)
                    if not pts:
                        continue
                    rgb_png = extract_frame(task_chunk, ep, "observation.images.rgb.head", frame_before, token, frames_dir)
                    items.append({
                        "kind": "free_space",
                        "task_chunk": task_chunk, "episode": ep, "skill_idx": seg["skill_idx"],
                        "surface_name": surface_name, "moving_object": moving_name, "frame": frame_before,
                        "image": str(rgb_png), "seg_image": str(seg_png),
                        "points": pts, "provenance": {"ann_path": ann_path, "meta_path": meta_path},
                    })

    manifest = {
        "seed": SEED, "repo": REPO, "license": "MIT", "purpose": "evaluation-only, not used for training",
        "n_items": len(items), "items": items,
    }
    with open(out_dir / "behavior_eval_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, default=20, help="number of distinct task-XXXX chunks to sample from")
    ap.add_argument("--episodes-per-task", type=int, default=5)
    ap.add_argument("--out", default="behavior_eval")
    args = ap.parse_args()
    rng = random.Random(SEED)
    all_chunks = [f"task-{i:04d}" for i in range(50)]
    rng.shuffle(all_chunks)
    chosen_chunks = all_chunks[: args.tasks]
    print("task chunks:", chosen_chunks)
    m = build_manifest(chosen_chunks, args.episodes_per_task, args.out, token=None)
    print("items:", m["n_items"])
