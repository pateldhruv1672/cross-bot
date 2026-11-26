"""Convert the Cross-Bot G1 tray-delivery LeRobot v3 export (50 episodes, g1_29dof_revo2, 10 Hz, head_d435 RGB-D,
state 51-D, action 44-D) into LiLa-WAM's HDF5 task layout, with the recorder's camera lag corrected.

Source: the local export that was uploaded to dhruv1672/crossbot-g1-tray-delivery-rgbd (HF upload verification: all
60 dataset files identical by SHA-256 / git blob id), ~/Dhruv/data/lerobot_g1_slide_v1/ds, plus its QA evidence
camera_delay.json and card/docs/batch/repeated_frames.json.

Camera lag. The recorder stored the RGB-D image of frame i ~1.7 steps (0.17 s) BEFORE the state/action at frame i
(2.7 steps in seeds 2307, 2312, 2313), measured per episode from the projected serving-table corner during the first
walk (camera_delay.json walk_lag_steps_median, residual ~2 px). Correction: pair state/action i with image i + k,
k = round(-walk_lag_steps_median) (2 or 3), and drop the last k state/action rows. The remaining misalignment is the
fractional part, about 0.3 step (30 ms) late in the other direction. t_sensor in the source does not reflect the lag.
Repeated frames. repeated_frames.json lists image indices identical to the previous image (stale renders). They stay
in the sequence (action chunks and future targets need the time axis) but are marked anchor_valid = 0, and the
training dataset skips them as anchors.

Output: <out>/<split>/g1_tray_delivery/demo_clean/data/episode_XXXX.hdf5
  joint_action/vector (T,44)  state/vector (T,51)  observation/head_rgb/rgb (T,) JPEG (RGB channel order, see the
  xArm converter)  anchor_valid (T,) uint8  phase (T,) bytes  action_mask (T,44)  timestamp (T,)
State is read by tools/wam/lila_data.py (state/vector; LiLa-WAM's stock loader expects endpose/*).
RGB only: depth is not used by LiLa-WAM (frozen DINOv3 RGB encoder); documented as a limitation.
Split: 45 train / 5 val by seed, validation = first 5 seeds by sha1(seed) (same rule style as the xArm split).
"""
import argparse, hashlib, json, os, time, glob
from multiprocessing import Pool
import numpy as np, pandas as pd, h5py, cv2, av

TASK = "g1_tray_delivery"
IMG_WH = (368, 208)        # 848x480 aspect 1.767 -> 1.769, 23x13 = 299 DINOv3 patches
FPS = 10
KEY = "observation.images.head_d435"


def decode(root, ep):
    ci, fi = int(ep[f"videos/{KEY}/chunk_index"]), int(ep[f"videos/{KEY}/file_index"])
    t0, t1 = float(ep[f"videos/{KEY}/from_timestamp"]), float(ep[f"videos/{KEY}/to_timestamp"])
    n = int(ep["length"]); out = [None] * n
    with av.open(os.path.join(root, "videos", KEY, f"chunk-{ci:03d}", f"file-{fi:03d}.mp4")) as c:
        s = c.streams.video[0]
        c.seek(int(max(0.0, t0 - 1.0) / s.time_base), stream=s, backward=True, any_frame=False)
        for fr in c.decode(s):
            t = float(fr.pts * s.time_base); k = int(round((t - t0) * FPS))
            if t < t0 - 0.5 / FPS:
                continue
            if k >= n or t >= t1 - 0.5 / FPS:
                break
            out[k] = cv2.resize(fr.to_ndarray(format="rgb24"), IMG_WH, interpolation=cv2.INTER_AREA)
    miss = [i for i, x in enumerate(out) if x is None]
    if miss:
        raise RuntimeError(f"ep {int(ep['episode_index'])}: {len(miss)} frames missing")
    return out


def convert_one(job):
    root, dst, ep, seed, lag_k, rep, split = job
    idx = int(ep["episode_index"]); n = int(ep["length"])
    p = os.path.join(root, "data", f"chunk-{int(ep['data/chunk_index']):03d}", f"file-{int(ep['data/file_index']):03d}.parquet")
    d = pd.read_parquet(p, columns=["observation.state", "action", "aux.action_mask", "aux.phase", "timestamp", "frame_index", "episode_index"])
    d = d[d.episode_index == idx].sort_values("frame_index")
    assert len(d) == n and (d.frame_index.values == np.arange(n)).all()
    st = np.stack(d["observation.state"].values).astype(np.float32); ac = np.stack(d["action"].values).astype(np.float32)
    am = np.stack(d["aux.action_mask"].values).astype(np.float32)
    imgs = decode(root, ep)
    T = n - lag_k
    img_idx = np.arange(T) + lag_k
    valid = np.array([0 if int(j) in rep else 1 for j in img_idx], np.uint8)
    os.makedirs(os.path.dirname(dst), exist_ok=True); tmp = dst + ".tmp"
    with h5py.File(tmp, "w") as f:
        f.create_dataset("joint_action/vector", data=ac[:T]); f.create_dataset("state/vector", data=st[:T])
        f.create_dataset("action_mask", data=am[:T]); f.create_dataset("anchor_valid", data=valid)
        f.create_dataset("timestamp", data=d["timestamp"].values[:T].astype(np.float32))
        f.create_dataset("source_image_index", data=img_idx.astype(np.int32))
        f.create_dataset("phase", data=np.array([str(x).encode() for x in d["aux.phase"].values[:T]]))
        ds = f.create_dataset("observation/head_rgb/rgb", (T,), dtype=h5py.vlen_dtype(np.uint8))
        for i, j in enumerate(img_idx):
            ok, buf = cv2.imencode(".jpg", imgs[j], [cv2.IMWRITE_JPEG_QUALITY, 95]); assert ok
            ds[i] = buf.reshape(-1)
        f.attrs.update(episode_index=idx, seed=seed, split=split, fps=FPS, lag_steps_applied=lag_k, task=str(ep["tasks"][0]),
                       anchors_invalid=int((valid == 0).sum()), img_wh=json.dumps(IMG_WH))
    os.replace(tmp, dst)
    return {"ep": idx, "seed": seed, "T": T, "lag": lag_k, "stale_anchors": int((valid == 0).sum()), "split": split}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.expanduser("~/Dhruv/data/lerobot_g1_slide_v1"))
    ap.add_argument("--out", default=os.path.expanduser("~/Dhruv/wam/data/g1_tray"))
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--n-val", type=int, default=5)
    a = ap.parse_args()
    root = os.path.join(a.src, "ds")
    lag = {str(r["seed"]): r for r in json.load(open(os.path.join(a.src, "camera_delay.json")))}
    rep = json.load(open(os.path.join(a.src, "card/docs/batch/repeated_frames.json")))
    eps = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(root, "meta/episodes/*/*.parquet")))]).sort_values("episode_index")
    meta = {json.loads(l)["episode_index"]: json.loads(l) for l in open(os.path.join(root, "meta/crossbot_episodes.jsonl"))}
    seeds = {int(e): str(meta[int(e)]["seed"]) for e in eps.episode_index}
    val = set(sorted(seeds.values(), key=lambda s: hashlib.sha1(s.encode()).hexdigest())[: a.n_val])
    jobs = []
    for _, ep in eps.iterrows():
        s = seeds[int(ep.episode_index)]; split = "val" if s in val else "train"
        k = int(round(-float(lag[s]["walk_lag_steps_median"])))
        dst = os.path.join(a.out, split, TASK, "demo_clean", "data", f"episode_{int(ep.episode_index):04d}.hdf5")
        jobs.append((root, dst, ep, s, k, set(int(x) for x in rep[s]["repeated"]), split))
    t0 = time.time(); rows = []
    with Pool(a.workers) as p:
        for r in p.imap_unordered(convert_one, jobs):
            rows.append(r); print(json.dumps(r), flush=True)
    json.dump({"source": root, "hf_repo": "dhruv1672/crossbot-g1-tray-delivery-rgbd", "img_wh": IMG_WH, "fps": FPS,
               "val_seeds": sorted(val), "split_rule": "val = first 5 seeds by sha1(seed)", "episodes": sorted(rows, key=lambda r: r["ep"]),
               "lag_rule": "image index = state index + round(-walk_lag_steps_median)", "seconds": round(time.time() - t0, 1)},
              open(os.path.join(a.out, "convert_meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
