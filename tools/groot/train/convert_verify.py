"""AV1 -> H.264 per-episode conversion with frame-exact selection and pairing checks (CPU only, nice 19).
Usage: python convert_verify.py <dataset_dir> <src_root> <workers>"""
import json, os, sys, subprocess, numpy as np, pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor
DS, SRC, W = sys.argv[1], sys.argv[2], int(sys.argv[3])
H, Wd = 480, 848; FB = H * Wd * 3
man = json.load(open(f"{DS}/meta/crossbot_manifest_v1.json"))
CAMS = ["bird_eye", "left_wrist", "right_wrist"]

def decode(cmd_in, n_expected):
    p = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2"] + cmd_in + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True)
    a = np.frombuffer(p.stdout, np.uint8)
    assert a.size % FB == 0, "partial frame"
    return a.reshape(-1, H, Wd, 3)

def psnr(a, b):
    m = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 99.0 if m == 0 else float(10 * np.log10(255 ** 2 / m))

def job(args):
    ep, cam = args
    vs = ep["video_source"][cam]; i = ep["episode_index"]; n_src = ep["source_frames"]; n = ep["frames"]; lead = ep.get("lead_drop", 0)
    start = vs["from_timestamp"] * 15; s0 = int(round(start))
    src_file = f"{SRC}/{vs['file']}"
    # frame-exact selection by frame number (no timestamp seeking)
    seg = decode(["-i", src_file, "-vf", f"select=between(n\\,{s0}\\,{s0 + n_src - 1})", "-vsync", "0"], n_src)
    out = f"{DS}/videos/chunk-000/observation.images.{cam}/episode_{i:06d}.mp4"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    enc = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{Wd}x{H}", "-r", "15", "-i", "-",
                          "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-g", "15", "-bf", "0", "-threads", "2", "-an", out],
                         input=seg[lead:lead + n].tobytes(), capture_output=True)
    if enc.returncode: return {"episode_index": i, "cam": cam, "error": enc.stderr.decode()[-400:]}
    dec = decode(["-i", out], n)
    seg = seg[lead:lead + n + 1]
    ps = [psnr(dec[k], seg[k]) for k in range(len(dec))] if len(dec) == n else []
    # neighbour check on the frame with the largest motion: converted k must match source k better than k-1 and k+1
    diffs = [float(np.abs(seg[k + 1].astype(np.int16) - seg[k].astype(np.int16)).mean()) for k in range(n - 1)]
    kmax = int(np.argmax(diffs[1:-1])) + 1 if n > 3 else 1
    nb = {"k": kmax, "same": psnr(dec[kmax], seg[kmax]), "prev": psnr(dec[kmax], seg[kmax - 1]), "next": psnr(dec[kmax], seg[kmax + 1])}
    return {"episode_index": i, "cam": cam, "source_frame_start": s0, "start_exact": abs(start - s0) < 1e-3, "src_frames_decoded": int(len(seg)),
            "src_frames_expected": n_src, "out_frames": int(len(dec)), "frames_expected": n, "psnr_min": round(min(ps), 2) if ps else None,
            "first_two_identical": bool(np.array_equal(seg[0], seg[1])), "psnr_mean": round(float(np.mean(ps)), 2) if ps else None, "neighbour": nb, "image_change": [round(x, 3) for x in diffs[: n - 1]],
            "out_bytes": os.path.getsize(out)}

jobs = [(ep, c) for ep in man["episodes"] for c in CAMS]
with ProcessPoolExecutor(W) as ex:
    res = list(ex.map(job, jobs))
# pairing: correlate image change with joint speed (left arm, state) at lags -3..3
out = {"per_video": [], "sync": []}
for r in res:
    ch = r.pop("image_change", None); out["per_video"].append(r)
    if ch is None or r["cam"] == "right_wrist": continue
    df = pq.read_table(f"{DS}/data/chunk-000/episode_{r['episode_index']:06d}.parquet", columns=["observation.state"]).to_pandas()
    S = np.stack(df["observation.state"].values)[:, :7]; sp = np.linalg.norm(np.diff(S, axis=0), axis=1)
    ch = np.array(ch); L = min(len(ch), len(sp))
    cors = {}
    for lag in range(-3, 4):
        a, b = (ch[lag:L], sp[:L - lag]) if lag >= 0 else (ch[:L + lag], sp[-lag:L])
        cors[lag] = float(np.corrcoef(a, b)[0, 1])
    best = max(cors, key=cors.get)
    out["sync"].append({"episode_index": r["episode_index"], "cam": r["cam"], "best_lag_frames": best, "corr_at_best": round(cors[best], 3), "corr_lag0": round(cors[0], 3)})
json.dump(out, open(f"{DS}/meta/crossbot_video_checks_v2.json", "w"), indent=1)
bad = [r for r in out["per_video"] if r.get("error") or r["out_frames"] != r["frames_expected"] or r["src_frames_decoded"] != r["src_frames_expected"] or not r["start_exact"]
       or (r["psnr_min"] or 0) < 30 or not (r["neighbour"]["same"] > max(r["neighbour"]["prev"], r["neighbour"]["next"]))]
print(json.dumps({"videos": len(out["per_video"]), "bad": len(bad), "bad_list": bad[:5],
                  "psnr_min_all": min(r["psnr_min"] or 0 for r in out["per_video"]),
                  "sync_lags": sorted(set((s["cam"], s["best_lag_frames"]) for s in out["sync"])),
                  "sync_corr_min": min(s["corr_at_best"] for s in out["sync"])}))
