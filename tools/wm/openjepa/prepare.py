"""Prepare Cross-Bot coffee skills for an OpenJEPA / LeWM world model (pixels -> latent, latent + action -> next latent).

Reads the LeRobot v3 export dhruv1672/crossbot-coffee-serving-100-skills (local copy) and writes one .npz per skill:
  frames  uint8 (N, 224, 224, 3)  bird's-eye RGB, full 848x480 view resized to 224x224 (same resize as the policy server)
  state   float32 (N, 16)         joint state (left arm 7, left gripper, right arm 7, right gripper)
  action  float32 (N, 16)         recorded commanded targets
  ep_index / ep_start / ep_len / ep_split / ep_seed per episode
Split: the frozen scene split crossbot-s1-v1 (sha256 of "crossbot-s1-v1:<seed>", 50 train / 10 validation / 10 test /
30 reserve). Skill 4 uses the SAME scene partition, so no scene in either test set is seen in training. Reserve scenes
are not exported.
Usage: python prepare.py --root <dataset root> --skill {1,4} --out <dir>"""
import argparse, glob, hashlib, json, os
import numpy as np, pyarrow.parquet as pq, torch, torch.nn.functional as F
from torchcodec.decoders import VideoDecoder

SKILLS = {1: "pick_cup_and_place_under_outlet", 4: "pick_cup_and_place_on_tray"}
CAM = "observation.images.bird_eye"


def split_of_seeds(seeds):
    order = sorted(set(seeds), key=lambda s: hashlib.sha256(f"crossbot-s1-v1:{s}".encode()).hexdigest())
    lab = ["train"] * 50 + ["validation"] * 10 + ["test"] * 10 + ["reserve"] * 30
    return dict(zip(order, lab))


def resize(rgb):  # (T, 3, H, W) uint8 -> (T, 224, 224, 3) uint8
    x = F.interpolate(rgb.float(), size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
    return x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--skill", type=int, required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    meta = [json.loads(l) for l in open(os.path.join(a.root, "meta/crossbot_episodes.jsonl"))]
    eps = [m for m in meta if m["skill"]["name"] == SKILLS[a.skill]]
    assert len(eps) == 100, len(eps)
    split = split_of_seeds([m["seed"] for m in eps]); assert len(split) == 100
    em = pq.read_table(glob.glob(os.path.join(a.root, "meta/episodes/*/*.parquet"))[0]).to_pandas().set_index("episode_index")
    data = {}
    for p in sorted(glob.glob(os.path.join(a.root, "data/*/*.parquet"))):
        t = pq.read_table(p, columns=["episode_index", "frame_index", "observation.state", "action"]).to_pandas()
        for e, g in t.groupby("episode_index"):
            if e % 4 == a.skill - 1:
                g = g.sort_values("frame_index"); data[e] = (np.stack(g["observation.state"].values), np.stack(g["action"].values))
    F_, S_, A_, info = [], [], [], []; n = 0; decs = {}
    for m in sorted(eps, key=lambda m: m["episode_index"]):
        e = m["episode_index"]; sp = split[m["seed"]]
        if sp == "reserve":
            continue
        r = em.loc[e]; f = os.path.join(a.root, "videos", CAM, f"chunk-{int(r[f'videos/{CAM}/chunk_index']):03d}", f"file-{int(r[f'videos/{CAM}/file_index']):03d}.mp4")
        if f not in decs:
            decs = {f: VideoDecoder(f)}
        st, ac = data[e]; L = len(st); t0 = float(r[f"videos/{CAM}/from_timestamp"])
        fr = decs[f].get_frames_played_at([t0 + i / 15.0 for i in range(L)]).data
        F_.append(resize(fr)); S_.append(st.astype(np.float32)); A_.append(ac.astype(np.float32))
        info.append((e, n, L, sp, m["seed"], m["index"])); n += L
        print(e, sp, L, flush=True)
    os.makedirs(a.out, exist_ok=True)
    np.savez(os.path.join(a.out, f"s{a.skill}.npz"), frames=np.concatenate(F_), state=np.concatenate(S_), action=np.concatenate(A_),
             ep_index=np.array([i[0] for i in info]), ep_start=np.array([i[1] for i in info]), ep_len=np.array([i[2] for i in info]),
             ep_split=np.array([i[3] for i in info]), ep_seed=np.array([i[4] for i in info]), ep_scene=np.array([i[5] for i in info]))
    print("wrote", n, "frames", {s: sum(1 for i in info if i[3] == s) for s in ("train", "validation", "test")})


if __name__ == "__main__":
    main()
