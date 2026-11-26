"""Decode the xArm serve100 LeRobot v3 dataset once into the pi0.5 frame cache: for each selected episode, the three
480x848 cameras resized with openpi's resize_with_pad to 224x224 (the pi0.5 input; aspect kept, zero padding, PIL
bilinear, exactly what the policy server applies at inference) plus state/action/task.

    python tools/pi05/precompute_frames.py --src ~/Dhruv/data/crossbot-serve100-rgb --split-file split_train44.json \
        --out ~/Dhruv/pi05/cache/xarm_serve100 [--workers 8]
Writes <out>/{train,val}/ep_XXXX/{bird_eye,left_wrist,right_wrist}.npy + lowdim.npz and <out>/cache_meta.json.
Size: ~0.45 MB per frame (3 x 224x224x3); 160 train + 40 val episodes ~ 46k frames ~ 21 GB."""
import argparse, glob, hashlib, json, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd, av
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crossbot_pi05 import CAMERAS, FPS, IMAGE_SIZE, install_rlc


def decode(root, ep, key):
    ci, fi = int(ep[f"videos/{key}/chunk_index"]), int(ep[f"videos/{key}/file_index"])
    t0, t1 = float(ep[f"videos/{key}/from_timestamp"]), float(ep[f"videos/{key}/to_timestamp"])
    n = int(ep["length"]); out = [None] * n
    with av.open(os.path.join(root, "videos", key, f"chunk-{ci:03d}", f"file-{fi:03d}.mp4")) as c:
        s = c.streams.video[0]
        c.seek(int(max(0.0, t0 - 1.0) / s.time_base), stream=s, backward=True, any_frame=False)
        for fr in c.decode(s):
            t = float(fr.pts * s.time_base); k = int(round((t - t0) * FPS))
            if t < t0 - 0.5 / FPS:
                continue
            if k >= n or t >= t1 - 0.5 / FPS:
                break
            out[k] = fr.to_ndarray(format="rgb24")
    miss = [i for i, x in enumerate(out) if x is None]
    if miss:
        raise RuntimeError(f"episode {int(ep['episode_index'])} {key}: {len(miss)} frames missing")
    return np.stack(out)


def one(job):
    root, dst, ep, rlc = job
    install_rlc(rlc)
    from openpi_client.image_tools import resize_with_pad
    idx = int(ep["episode_index"]); n = int(ep["length"])
    if os.path.exists(os.path.join(dst, "lowdim.npz")):
        return {"ep": idx, "T": n, "skipped": True}
    tmp = dst + ".tmp"; os.makedirs(tmp, exist_ok=True)
    for cam, _ in CAMERAS:
        fr = decode(root, ep, f"observation.images.{cam}")
        np.save(os.path.join(tmp, f"{cam}.npy"), resize_with_pad(fr, IMAGE_SIZE, IMAGE_SIZE).astype(np.uint8))
    p = os.path.join(root, "data", f"chunk-{int(ep['data/chunk_index']):03d}", f"file-{int(ep['data/file_index']):03d}.parquet")
    d = pd.read_parquet(p, columns=["observation.state", "action", "frame_index", "episode_index", "task_index"])
    d = d[d.episode_index == idx].sort_values("frame_index")
    assert len(d) == n and (d.frame_index.values == np.arange(n)).all()
    np.savez(os.path.join(tmp, "lowdim.npz"), state=np.stack(d["observation.state"].values).astype(np.float32),
             action=np.stack(d["action"].values).astype(np.float32), task_index=int(d.task_index.iloc[0]), episode_index=idx)
    os.replace(tmp, dst)
    return {"ep": idx, "T": n, "task_index": int(d.task_index.iloc[0])}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--split-file", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--rlc-root", default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    sp = json.load(open(a.split_file))
    eps = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(a.src, "meta/episodes/*/*.parquet")))]).set_index("episode_index", drop=False)
    jobs = [(a.src, os.path.join(a.out, split, f"ep_{e:04d}"), eps.loc[e], a.rlc_root)
            for split, key in (("train", "train_all"), ("val", "val_all")) for e in sp[key]]
    if a.limit:
        jobs = jobs[: a.limit]
    os.makedirs(a.out, exist_ok=True); t0 = time.time(); rows = []
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(one, jobs):
            rows.append(r)
            if len(rows) % 20 == 0 or len(rows) == len(jobs):
                print(json.dumps({"done": len(rows), "of": len(jobs), "s": round(time.time() - t0)}), flush=True)
    json.dump({"src": a.src, "split_file": os.path.abspath(a.split_file), "split_sha256": hashlib.sha256(open(a.split_file, "rb").read()).hexdigest(),
               "image": f"openpi resize_with_pad {IMAGE_SIZE}x{IMAGE_SIZE} (PIL bilinear, zero pad)", "cameras": [c for c, _ in CAMERAS],
               "episodes": sorted(rows, key=lambda r: r["ep"]), "seconds": round(time.time() - t0, 1)},
              open(os.path.join(a.out, "cache_meta.json"), "w"), indent=1)
    print("PRECOMPUTE_DONE", len(rows), round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
