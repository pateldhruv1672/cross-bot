"""Convert the Cross-Bot xArm-7 coffee-serving LeRobot v3 dataset into LiLa-WAM's HDF5 task layout.

Source: ~/Dhruv/data/crossbot-serve100-rgb (400 episodes = 100 runs x 4 skills, 15 Hz, 16-D state/action
[L q1-7, L grip, R q1-7, R grip], three 480x848 RGB cameras, split.json with the same 360/40 by-run split as ACT).

Output layout (what LiLa-WAM's dataloader/dataset.py reads):
  <out>/<split>/<skill>/demo_clean/data/episode_XXXX.hdf5
    joint_action/vector        (T, 16) float32   dataset `action` (commanded joint/gripper targets)
    endpose/left_endpose       (T, 7)  float32   dataset `observation.state`[0:7]  (LEFT JOINT POSITIONS, rad; the
    endpose/left_gripper       (T,)    float32   [7]                                key names are LiLa-WAM's, the
    endpose/right_endpose      (T, 7)  float32   [8:15]                             content is joint state, not an
    endpose/right_gripper      (T,)    float32   [15]                               end-effector pose)
    observation/mosaic3/rgb    (T,) vlen uint8   JPEG of a 3-camera mosaic, channels stored so cv2.imdecode returns RGB
                                                 (LiLa-WAM's loader skips BGR->RGB), see MOSAIC below
    timestamp                  (T,)    float32
LiLa-WAM conditions on a single image per step (camera_names[0]); to keep all three views without changing the
model, each step's image is a horizontal mosaic [bird_eye | left_wrist | right_wrist], each view resized
848x480 -> 256x144 (aspect 1.778 vs 1.767, <1% distortion), total 768x144 (48x9 = 432 DINOv3 patches).
The future-feature (world-model) target is the same mosaic at t + offset, i.e. all three views.
"""
import argparse, json, os, time
from multiprocessing import Pool
import numpy as np, pandas as pd, h5py, cv2, av

SKILLS = ["s1_table_to_outlet", "s2_press_button", "s3_outlet_to_handover", "s4_handover_to_tray"]
CAMS = ["bird_eye", "left_wrist", "right_wrist"]          # mosaic order, left to right
VIEW_WH = (256, 144)
FPS = 15


def mosaic(frames):
    return np.concatenate([cv2.resize(frames[c], VIEW_WH, interpolation=cv2.INTER_AREA) for c in CAMS], axis=1)


def decode_episode_frames(root, ep, cam):
    key = f"observation.images.{cam}"
    ci, fi = int(ep[f"videos/{key}/chunk_index"]), int(ep[f"videos/{key}/file_index"])
    t0, t1 = float(ep[f"videos/{key}/from_timestamp"]), float(ep[f"videos/{key}/to_timestamp"])
    n = int(ep["length"])
    path = os.path.join(root, "videos", key, f"chunk-{ci:03d}", f"file-{fi:03d}.mp4")
    out = [None] * n
    with av.open(path) as c:
        s = c.streams.video[0]
        c.seek(int(max(0.0, t0 - 1.0) / s.time_base), stream=s, backward=True, any_frame=False)
        for fr in c.decode(s):
            t = float(fr.pts * s.time_base)
            k = int(round((t - t0) * FPS))
            if t < t0 - 0.5 / FPS:
                continue
            if k >= n or t >= t1 - 0.5 / FPS:
                break
            out[k] = fr.to_ndarray(format="rgb24")
    missing = [i for i, x in enumerate(out) if x is None]
    if missing:
        raise RuntimeError(f"episode {int(ep['episode_index'])} cam {cam}: {len(missing)} frames missing, first {missing[:5]}")
    return out


def convert_one(args):
    root, out_root, ep, split, skill, quality = args
    idx = int(ep["episode_index"])
    dst = os.path.join(out_root, split, skill, "demo_clean", "data", f"episode_{idx:04d}.hdf5")
    if os.path.exists(dst):
        return idx, "exists"
    d = pd.read_parquet(os.path.join(root, "data", f"chunk-{int(ep['data/chunk_index']):03d}", f"file-{int(ep['data/file_index']):03d}.parquet"))
    d = d[d.episode_index == idx].sort_values("frame_index")
    n = int(ep["length"])
    assert len(d) == n and (d.frame_index.values == np.arange(n)).all(), f"ep {idx}: parquet rows {len(d)} != {n}"
    st = np.stack(d["observation.state"].values).astype(np.float32)
    ac = np.stack(d["action"].values).astype(np.float32)
    frames = {c: decode_episode_frames(root, ep, c) for c in CAMS}
    jpgs = []
    for i in range(n):
        m = mosaic({c: frames[c][i] for c in CAMS})
        ok, buf = cv2.imencode(".jpg", m, [cv2.IMWRITE_JPEG_QUALITY, quality])   # RGB bytes as-is: imdecode gives RGB back
        assert ok
        jpgs.append(buf.reshape(-1))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    with h5py.File(tmp, "w") as f:
        f.create_dataset("joint_action/vector", data=ac)
        f.create_dataset("endpose/left_endpose", data=st[:, 0:7]); f.create_dataset("endpose/left_gripper", data=st[:, 7])
        f.create_dataset("endpose/right_endpose", data=st[:, 8:15]); f.create_dataset("endpose/right_gripper", data=st[:, 15])
        ds = f.create_dataset("observation/mosaic3/rgb", (n,), dtype=h5py.vlen_dtype(np.uint8))
        for i, b in enumerate(jpgs):
            ds[i] = b
        f.create_dataset("timestamp", data=d["timestamp"].values.astype(np.float32))
        f.attrs.update(episode_index=idx, skill=skill, task=str(ep["tasks"][0]), split=split, fps=FPS,
                       state_semantics="endpose/* hold JOINT positions (rad) + normalized grippers, not EE poses",
                       mosaic=json.dumps({"order": CAMS, "view_wh": VIEW_WH, "channels": "RGB"}))
    os.replace(tmp, dst)
    return idx, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.expanduser("~/Dhruv/data/crossbot-serve100-rgb"))
    ap.add_argument("--out", default=os.path.expanduser("~/Dhruv/wam/data/xarm_serve100"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--limit", type=int, default=0, help="convert only the first N episodes (smoke)")
    a = ap.parse_args()
    split = json.load(open(os.path.join(a.src, "split.json")))
    tasks = split["tasks"]
    ep_split = {}
    for ti, t in enumerate(tasks):
        for s in ("train", "val"):
            for e in split["per_task"][t][s]:
                ep_split[int(e)] = (s, SKILLS[ti])
    assert len(ep_split) == 400 and sum(1 for v in ep_split.values() if v[0] == "train") == 360
    import glob
    eps = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(a.src, "meta/episodes/*/*.parquet")))])
    jobs = []
    for _, ep in eps.sort_values("episode_index").iterrows():
        s, sk = ep_split[int(ep["episode_index"])]
        assert tasks.index(ep["tasks"][0]) == SKILLS.index(sk), "task text/skill mismatch"
        jobs.append((a.src, a.out, ep, s, sk, a.quality))
    if a.limit:
        jobs = jobs[: a.limit]
    t0 = time.time(); done = 0
    with Pool(a.workers) as p:
        for idx, n in p.imap_unordered(convert_one, jobs):
            done += 1
            if done % 20 == 0 or done == len(jobs):
                print(json.dumps({"done": done, "of": len(jobs), "last": idx, "s": round(time.time() - t0, 1)}), flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump({"source": a.src, "split_rule": split["rule"], "skills": SKILLS, "tasks": tasks, "cams": CAMS,
               "view_wh": VIEW_WH, "image_wh": [VIEW_WH[0] * 3, VIEW_WH[1]], "jpeg_quality": a.quality, "fps": FPS},
              open(os.path.join(a.out, "convert_meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
