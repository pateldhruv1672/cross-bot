"""
BEHAVIOR-1K (behavior-1k/2025-challenge-demos, MIT) -> pointing EVALUATION set. Evaluation only; never used for training.

Seg decoding mirrors the dataset's own loader (OmniGibson v3.7.1 learning/utils/obs_utils.py, SegVideoLoader): each
episode's head-camera seg video stores pixel ids as an equidistant YUV palette over that episode's
`robot_r1::robot_r1:zed_link:Camera:0::unique_ins_ids`; a decoded rgb24 pixel maps to the nearest palette entry. Mesh
ids are merged to object instances via the prim path (/World/scene_0/<instance>/...), as in instance_id_to_instance.

Item kinds (ground truth = binary mask PNG, metric = fraction of predicted points inside the mask, as in RoboPoint):
  object_ref: "Point to the <category>." Only categories with exactly ONE visible instance in the frame (unambiguous),
              mask area between 0.05% and 30% of the image.
  place_surface: at the START frame of a "place on"/"place in" skill (object still held, so its final resting place is
              not visible -> no answer leakage): "Point to where the <object> should be placed on the <surface>."
              Region = visible pixels of that surface instance. This is a lenient surface-reference proxy, not
              RoboPoint's strict free-space label (no support-normal or occupancy reasoning).
Sampling: all 50 task chunks, a fixed-seed sample of episodes per task, frames at non-navigation skill starts.
Masks are eroded by 2 px before use and objects must cover >=0.3% of the image after erosion.
"""
import argparse, json, random, re, os
from pathlib import Path
import numpy as np
import av
from PIL import Image
from huggingface_hub import hf_hub_download

REPO = "behavior-1k/2025-challenge-demos"
SEED = 20261125
CAM = "robot_r1::robot_r1:zed_link:Camera:0::unique_ins_ids"


def yuv_palette(n):
    k = int(np.ceil(n ** (1 / 3)))
    Y, U, V = np.linspace(16, 235, k), np.linspace(16, 240, k), np.linspace(16, 240, k)
    pal = [[y, u, v] for y in Y for u in U for v in V][:n]
    return np.array(pal, dtype=np.uint8).astype(np.float32)


def read_frames(path, wanted):
    """Decode the requested frame indices (30 fps) from an mp4, sequentially from a seek point."""
    wanted = sorted(set(wanted)); out = {}
    with av.open(path) as c:
        st = c.streams.video[0]
        for fi in wanted:
            ts = int(fi / 30.0 / st.time_base)
            c.seek(max(ts - int(1 / st.time_base), 0), stream=st, backward=True)
            for fr in c.decode(st):
                idx = int(round(float(fr.pts * st.time_base) * 30))
                if idx >= fi:
                    out[fi] = fr.to_ndarray(format="rgb24"); break
    return out


def decode_seg(rgb, id_list, pal):
    flat = rgb.reshape(-1, 3).astype(np.float32)
    d = ((flat[:, None, :] - pal[None, :, :]) ** 2).sum(-1)
    return np.asarray(id_list)[d.argmin(1)].reshape(rgb.shape[:2])


def inst_name(path):
    parts = path.split("/")
    return parts[3] if len(parts) > 3 else path


def flat(x):
    if isinstance(x, (list, tuple)):
        for y in x: yield from flat(y)
    elif isinstance(x, str):
        yield x


def category(inst):
    if "robot" in inst: return None
    m = re.match(r"^(.*?)_[a-z]{6}_\d+$", inst)  # category_model_id
    cat = m.group(1) if m else re.sub(r"_\d+$", "", inst)
    return cat.replace("_", " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes-per-task", type=int, default=2)
    ap.add_argument("--max-items-per-frame", type=int, default=2)
    ap.add_argument("--out", default="behavior_eval")
    ap.add_argument("--task-limit", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(SEED); out = Path(a.out); (out / "img").mkdir(parents=True, exist_ok=True); (out / "mask").mkdir(exist_ok=True)
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    anns = [f for f in files if f.startswith("annotations/")]
    by_task = {}
    for f in anns:
        by_task.setdefault(f.split("/")[1], []).append(f)
    part = out / "partial.json"
    state = json.load(open(part, encoding="utf-8")) if part.exists() else {"done": [], "items": []}
    items = state["items"]; done_eps = set(state["done"])
    for task in sorted(by_task)[: a.task_limit or None]:
        eps = sorted(by_task[task]); rng.shuffle(eps)
        for af in eps[: a.episodes_per_task]:
            ep = int(re.search(r"episode_(\d+)", af).group(1))
            if f"{task}/{ep}" in done_eps: continue
            try:
                ann = json.load(open(hf_hub_download(REPO, af, repo_type="dataset"), encoding="utf-8"))
                meta = json.load(open(hf_hub_download(REPO, f"meta/episodes/{task}/episode_{ep:08d}.json", repo_type="dataset"), encoding="utf-8"))
                rgbv = hf_hub_download(REPO, f"videos/{task}/observation.images.rgb.head/episode_{ep:08d}.mp4", repo_type="dataset")
                segv = hf_hub_download(REPO, f"videos/{task}/observation.images.seg_instance_id.head/episode_{ep:08d}.mp4", repo_type="dataset")
            except Exception as e:
                print("skip", task, ep, repr(e)[:150], flush=True); continue
            idmap = {int(k): v for k, v in json.loads(meta["ins_id_mapping"]).items()}
            id_list = meta[CAM]; pal = yuv_palette(len(id_list))
            skills = [s for s in ann.get("skill_annotation", []) if "navigation" not in s.get("skill_type", [])]
            frames = sorted({min(s["frame_duration"][0] + 5, s["frame_duration"][1] - 1) for s in skills})
            if len(frames) > 3: frames = sorted(rng.sample(frames, 3))
            place = {}
            for s in skills:
                desc = s["skill_description"][0]
                ids = list(flat(s.get("object_id", [])))
                if desc in ("place on", "place on next to") and len(ids) >= 2 and category(ids[-1]) not in (None, "floors"):
                    f0 = min(s["frame_duration"][0] + 5, s["frame_duration"][1] - 1)
                    place[f0] = (ids[0], ids[-1]); frames.append(f0)
            frames = sorted(set(frames))
            rgbs, segs = read_frames(rgbv, frames), read_frames(segv, frames)
            for fi in frames:
                if fi not in rgbs or fi not in segs: continue
                ids = decode_seg(segs[fi], id_list, pal)
                inst = np.full(ids.shape, "", dtype=object)
                names = {i: inst_name(idmap.get(int(i), "")) for i in np.unique(ids)}
                masks = {}
                for i, n in names.items():
                    if int(i) in (0, 1) or not n: continue
                    masks.setdefault(n, np.zeros(ids.shape, bool)); masks[n] |= ids == i
                area = ids.size
                stem = f"{task}_{ep:08d}_{fi:05d}"
                img_path = out / "img" / f"{stem}.png"
                saved = False
                def save_item(kind, q, m, extra):
                    nonlocal saved
                    if not saved: Image.fromarray(rgbs[fi]).save(img_path); saved = True
                    mp = out / "mask" / f"{stem}_{len(items):05d}.png"
                    Image.fromarray((m * 255).astype(np.uint8)).save(mp)
                    items.append({"kind": kind, "question": q, "image": str(img_path), "mask": str(mp), "task": task, "episode": ep,
                                  "frame": fi, "task_name": ann.get("task_name"), **extra})
                cats = {}
                from PIL import ImageFilter
                for n in list(masks):  # erode 2 px: drop compression-edge pixels misassigned by nearest-palette decoding
                    er = Image.fromarray((masks[n] * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(5))
                    masks[n] = np.array(er) > 0
                for n, m in masks.items():
                    c_ = category(n)
                    if c_: cats.setdefault(c_, []).append(n)
                cand = [(c_, ns[0]) for c_, ns in cats.items() if len(ns) == 1 and 0.003 < masks[ns[0]].sum() / area < 0.30
                        and c_ not in ("floors", "walls", "ceilings", "background")]
                task_objs = set(flat([s.get("object_id", []) for s in skills]))
                cand.sort(key=lambda x: (x[1] not in task_objs, rng.random()))
                for c_, n in cand[: a.max_items_per_frame]:
                    save_item("object_ref", f"Point to the {c_}.", masks[n], {"instance": n})
                if fi in place:
                    obj, surf = place[fi]
                    if surf in masks and masks[surf].sum() / area > 0.002 and category(obj) and category(surf):
                        save_item("place_surface", f"Point to where the {category(obj)} should be placed on the {category(surf)}.",
                                  masks[surf], {"object": obj, "surface": surf})
            done_eps.add(f"{task}/{ep}")
            json.dump({"done": sorted(done_eps), "items": items}, open(part, "w", encoding="utf-8"))
            print(task, ep, "items", len(items), flush=True)
    json.dump({"seed": SEED, "repo": REPO, "license": "MIT", "purpose": "evaluation only", "n": len(items), "items": items},
              open(out / "manifest.json", "w", encoding="utf-8"), indent=1)
    print("DONE", len(items))


if __name__ == "__main__":
    main()
