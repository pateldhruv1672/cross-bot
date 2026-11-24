"""Policy-server check with trained weights, xArm or G1 (no simulation).

Starts tools/eval/policy_server_lila.py on a private port with a throwaway auth key, then for N validation episodes
replays the whole episode OPEN-LOOP through the real server protocol: at every recorded step t it sends the recorded
state s[t] and the RAW source camera frames (decoded from the LeRobot videos, as the simulator would send them; G1
uses the lag-corrected image index stored by the converter), and gets one action back. The server predicts a chunk
every `action_execution_horizon` calls and executes its first H steps, so this is receding-horizon replay with the
recorded states, not closed loop.
Checks:
  1. server == direct model: an in-process LilaPolicy with the same seed predicts the chunk at every chunk start from
     the same inputs; the H returned server actions must equal direct chunk[:H] (bit-for-bit up to float32 transport).
  2. delta decode: the normalized model output of each direct chunk is decoded independently in numpy from the stats
     file (x * scale + offset, plus s[t] on delta_state dims) and must equal LilaPolicy's absolute chunk. LilaPolicy (and
     training) pass the state in bf16, so s[t] is compared both bf16-rounded (must be ~0) and exact (shows the rounding).
  3. image path: build_image(raw frames) equals the converted training image after the same JPEG round trip (xArm:
     mean abs pixel difference reported; G1 identical resize + JPEG as the converter).
  4. offline replay error in absolute units vs recorded actions, per group, next to hold-position: joints with a
     state counterpart hold s[t0] (state at the chunk start), command dims without one repeat a[t0].
  5. latency: server ms on chunk-predicting calls and on queue calls.
Usage: check_policy_server_replay.py --server-config s.json --port P --out report.json [--episodes 2]"""
import argparse, json, os, sys, subprocess, secrets, glob, time
import numpy as np, pandas as pd, h5py, cv2, av, torch
from multiprocessing.connection import Client
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from omegaconf import OmegaConf
from lila_data import read_state_action, _decode  # noqa: E402
from lila_policy import LilaPolicy, build_image, jpeg_roundtrip  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--server-config", required=True); ap.add_argument("--port", type=int, default=18799)
ap.add_argument("--out", required=True); ap.add_argument("--episodes", type=int, default=2)
a = ap.parse_args()
sc = json.load(open(a.server_config)); cfg = OmegaConf.load(os.path.join(sc["run_dir"], "config.yaml"))
cam = list(cfg.dataset.camera_names)[0]; H = int(cfg.common.action_execution_horizon); L = int(cfg.common.action_chunk_size)
groups = {k: list(v) for k, v in cfg.eval.dim_groups.items()}
asp = cfg.get("action_space", {}) or {}
didx = np.array(list(asp.get("delta_state_index", [-1] * int(cfg.common.action_dim))))


def raw_frames(root, ep, key, fps):
    ci, fi = int(ep[f"videos/{key}/chunk_index"]), int(ep[f"videos/{key}/file_index"])
    t0, t1 = float(ep[f"videos/{key}/from_timestamp"]), float(ep[f"videos/{key}/to_timestamp"])
    n = int(ep["length"]); out = [None] * n
    with av.open(os.path.join(root, "videos", key, f"chunk-{ci:03d}", f"file-{fi:03d}.mp4")) as c:
        s = c.streams.video[0]
        c.seek(int(max(0.0, t0 - 1.0) / s.time_base), stream=s, backward=True, any_frame=False)
        for fr in c.decode(s):
            t = float(fr.pts * s.time_base); k = int(round((t - t0) * fps))
            if t < t0 - 0.5 / fps:
                continue
            if k >= n or t >= t1 - 0.5 / fps:
                break
            out[k] = fr.to_ndarray(format="rgb24")
    assert all(x is not None for x in out), "missing frames"
    return out


def episodes_xarm(n):
    src = os.path.expanduser("~/Dhruv/data/crossbot-serve100-rgb"); conv = os.path.expanduser("~/Dhruv/wam/data/xarm_serve100")
    split = json.load(open(os.path.join(src, "split.json")))
    meta = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(src, "meta/episodes/*/*.parquet")))]).set_index("episode_index", drop=False)
    skills = [sc["skills"][k] for k in sorted(sc["skills"], key=int)]
    picks = [(0, 0), (3, 0), (1, 0), (2, 0)][:n]          # first val run of s1, then s4, then s2, s3
    for ti, vi in picks:
        task = split["tasks"][ti]; e = int(split["per_task"][task]["val"][vi]); ep = meta.loc[e]
        h5 = os.path.join(conv, "val", skills[ti], "demo_clean", "data", f"episode_{e:04d}.hdf5")
        fr = {c: raw_frames(src, ep, f"observation.images.{c}", 15) for c in ("bird_eye", "left_wrist", "right_wrist")}
        S, A = read_state_action(h5)
        with h5py.File(h5) as f:
            conv_img = [f["observation/mosaic3/rgb"][i] for i in range(len(A))]
        imgs = lambda t: {f"observation.images.{c}": fr[c][t] for c in fr}
        yield {"episode": e, "skill_key": str(ti + 1), "skill": skills[ti], "S": S.astype(np.float32), "A": A.astype(np.float32), "imgs": imgs, "conv_img": conv_img}


def episodes_g1(n):
    src = os.path.expanduser("~/Dhruv/data/lerobot_g1_slide_v1/ds"); conv = os.path.expanduser("~/Dhruv/wam/data/g1_tray")
    meta = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(src, "meta/episodes/*/*.parquet")))]).set_index("episode_index", drop=False)
    files = sorted(glob.glob(os.path.join(conv, "val", "*", "demo_clean", "data", "*.hdf5")))[:n]
    for h5 in files:
        S, A = read_state_action(h5)
        with h5py.File(h5) as f:
            e = int(f.attrs["episode_index"]); sidx = f["source_image_index"][:]; conv_img = [f["observation/head_rgb/rgb"][i] for i in range(len(A))]
            mask = f["action_mask"][:] if "action_mask" in f else np.ones_like(A)
        fr = raw_frames(src, meta.loc[e], "observation.images.head_d435", 10)
        imgs = lambda t, fr=fr, sidx=sidx: {"observation.images.head_d435": fr[int(sidx[t])]}
        yield {"episode": e, "skill_key": "1", "skill": sc["skills"]["1"], "S": S.astype(np.float32), "A": A.astype(np.float32), "imgs": imgs, "conv_img": conv_img, "mask": mask}


def np_decode(x, s):
    """independent numpy decode of a normalized chunk (L, D) with state s, from the run's stats file"""
    norm = str(asp.get("norm", "minmax")); target = str(asp.get("target", "absolute"))
    if target == "absolute" and norm == "minmax":
        st = json.load(open(cfg.dataset.norm_stats_path))["robotwin2"]["action"]
    else:
        full = json.load(open(asp.stats_path)); st = full["action_delta_state" if target == "delta_state" else "action"]
    if norm == "std":
        off, sc_ = np.array(st["mean"]), np.array(st["std"]); sc_ = np.where(sc_ < 1e-6, 1, sc_)
    else:
        lo, hi = (np.array(st["min"]), np.array(st["max"])) if norm == "minmax" else (np.array(st["p01"]), np.array(st["p99"]))
        den = np.where(hi - lo < 1e-6, 1, hi - lo); off, sc_ = lo + den / 2, den / 2
    y = x.astype(np.float64) * sc_ + off
    if target == "delta_state":
        m = didx >= 0; y[:, m] += s[didx[m]]
    return y


keyf = os.path.join(os.path.dirname(os.path.abspath(a.out)), ".check_key_%d" % a.port)
open(keyf, "wb").write(secrets.token_hex(16).encode()); os.chmod(keyf, 0o600)
srv = subprocess.Popen([sys.executable, os.path.join(HERE, "..", "eval", "policy_server_lila.py"), "--config", a.server_config,
                        "--port", str(a.port), "--authkey-file", keyf], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
try:
    while True:
        line = srv.stdout.readline()
        if not line:
            raise RuntimeError("server exited")
        if "POLICY_SERVER_LISTENING" in line:
            break
    direct = LilaPolicy(sc["run_dir"], sc.get("ckpt", "ema_best.pt"), sc.get("device", "cuda"), int(sc.get("seed", 0)))
    captured = {}
    if direct.space is not None:
        _dec = direct.space.decode
        def _cap(x, s):
            captured["x"] = x.detach().float().cpu().numpy()[0]; return _dec(x, s)
        direct.space.decode = _cap
    else:
        _dn = direct.w.denormalize_action
        def _cap2(x):
            captured["x"] = x.detach().float().cpu().numpy()[0]; return _dn(x)
        direct.w.denormalize_action = _cap2
    conn = Client(("127.0.0.1", a.port), authkey=open(keyf, "rb").read().strip()); conn.send({"op": "hello"}); hello = conn.recv()
    eps = episodes_xarm(a.episodes) if cam == "mosaic3" else episodes_g1(a.episodes)
    report = {"hello": hello, "server_config": sc, "action_space": OmegaConf.to_container(asp) if asp else "upstream", "episodes": []}
    for ep in eps:
        S, A = ep["S"], ep["A"]; T = len(A); M = ep.get("mask", np.ones_like(A))
        conn.send({"op": "start", "skill": ep["skill_key"], "task": ep["skill"]}); conn.recv(); direct.set_task(ep["skill"])
        pred = np.zeros_like(A); hold = np.zeros_like(A); ms_chunk, ms_q = [], []
        srv_vs_direct, dec_err, dec_err_exact, bf16_round, img_diff = 0.0, 0.0, 0.0, 0.0, []
        chunk = None
        for t in range(T):
            im = ep["imgs"](t)
            conn.send({"op": "act", "state": S[t].tolist(), "images": {k: [np.ascontiguousarray(v).tobytes(), list(v.shape)] for k, v in im.items()}})
            r = conn.recv(); act = np.asarray(r["action"], np.float32)
            k = t % H
            if k == 0:
                mimg = build_image(direct.cfg, im)
                chunk = direct.predict_chunk(mimg, S[t]); ms_chunk.append(r["ms"]); t0 = t
                s_bf16 = torch.tensor(S[t]).to(torch.bfloat16).float().numpy().astype(np.float64)   # LilaPolicy passes the state as bf16
                dec_err = max(dec_err, float(np.abs(np_decode(captured["x"], s_bf16) - chunk).max()))
                dec_err_exact = max(dec_err_exact, float(np.abs(np_decode(captured["x"], S[t].astype(np.float64)) - chunk).max()))
                bf16_round = max(bf16_round, float(np.abs(s_bf16 - S[t])[didx[didx >= 0]].max()) if (didx >= 0).any() else 0.0)
                if t % (H * 10) == 0:
                    cimg = cv2.imdecode(np.frombuffer(ep["conv_img"][t], np.uint8), cv2.IMREAD_COLOR)   # stored JPEG, decoded as in training
                    img_diff.append(float(np.abs(mimg.astype(np.int16) - cimg.astype(np.int16)).mean()))
            else:
                ms_q.append(r["ms"])
            srv_vs_direct = max(srv_vs_direct, float(np.abs(act - chunk[k]).max()))
            pred[t] = act
            if S.shape[1] == A.shape[1]:
                hb = S[t0].copy()                                    # xArm: action = current state
            else:
                hb = A[t0].copy(); jm = didx >= 0; hb[jm] = S[t0][didx[jm]]   # G1: joints hold s[t0], commands repeat a[t0]
            hold[t] = hb
        e_m = (np.abs(pred - A) * M).sum(0) / np.maximum(M.sum(0), 1); e_h = (np.abs(hold - A) * M).sum(0) / np.maximum(M.sum(0), 1)
        rep = {"episode": ep["episode"], "skill": ep["skill"], "steps": T, "chunks": len(ms_chunk),
               "server_vs_direct_max_abs": srv_vs_direct, "np_decode_vs_policy_max_abs": dec_err, "np_decode_exact_state_vs_policy_max_abs": dec_err_exact, "state_bf16_rounding_max_abs": bf16_round,
               "image_path_mean_abs_px_vs_converted": round(float(np.mean(img_diff)), 3) if img_diff else None,
               "ms_chunk_median": float(np.median(ms_chunk)), "ms_chunk_p90": float(np.percentile(ms_chunk, 90)), "ms_queue_median": float(np.median(ms_q)) if ms_q else None,
               "l1_mean": float(e_m.mean()), "l1_hold_mean": float(e_h.mean()),
               "groups": {g: {"model": round(float(e_m[idx].mean()), 5), "hold": round(float(e_h[idx].mean()), 5)} for g, idx in groups.items()},
               "l1_per_dim": [round(float(x), 5) for x in e_m]}
        if cam == "mosaic3":
            rep["gripper_open_close_agree"] = {side: float(((pred[:, d] > 0.5) == (A[:, d] > 0.5)).mean()) for side, d in (("left", 7), ("right", 15))}
        report["episodes"].append(rep); print("EP " + json.dumps({k: v for k, v in rep.items() if k != "l1_per_dim"}), flush=True)
    conn.send({"op": "bye"}); conn.recv(); conn.close()
    E = report["episodes"]
    report["summary"] = {"episodes": [e["episode"] for e in E], "server_vs_direct_max_abs": max(e["server_vs_direct_max_abs"] for e in E),
                         "np_decode_vs_policy_max_abs": max(e["np_decode_vs_policy_max_abs"] for e in E),
                         "np_decode_exact_state_vs_policy_max_abs": max(e["np_decode_exact_state_vs_policy_max_abs"] for e in E),
                         "state_bf16_rounding_max_abs": max(e["state_bf16_rounding_max_abs"] for e in E),
                         "ms_chunk_median": float(np.median([e["ms_chunk_median"] for e in E])), "ms_queue_median": float(np.median([e["ms_queue_median"] for e in E])),
                         "l1_mean": float(np.mean([e["l1_mean"] for e in E])), "l1_hold_mean": float(np.mean([e["l1_hold_mean"] for e in E])),
                         "groups": {g: {"model": round(float(np.mean([e["groups"][g]["model"] for e in E])), 5), "hold": round(float(np.mean([e["groups"][g]["hold"] for e in E])), 5)} for g in groups}}
    json.dump(report, open(a.out, "w"), indent=1)
    print("SUMMARY " + json.dumps(report["summary"]))
finally:
    srv.terminate(); srv.wait(timeout=30); os.remove(keyf)
