"""Build the GR00T held-out dataset for the xArm cup-to-spout skill from the original LeRobot v3 recordings
(dhruv1672/crossbot-coffee-serving-100-skills @ b5a6b5f), with exactly the pairing used for training
(tools/groot/data/crossbot_manifest_v1.json, pairing field):
  row t = measured state of source frame s = t + 2, action = commanded target of source frame s + 1,
  video frame t = source frame s; the first 2 source frames (stale render) and the last frame (no next target) are dropped.
Videos: AV1 -> H.264 on the CPU only (libdav1d decode, libx264 encode, no hardware codecs, low process priority), same
resolution (848x480) and fps (15), one file per episode and camera. The original files are never modified.
Checks per video: frame-number selection (no timestamp seeking), decoded frame count == parquet rows, source timestamps
of the selected frames == parquet row times + 2/15 s, PSNR of every converted frame against its source frame, and the
neighbour test on the frame with the most motion. Statistics are copied from the training metadata, never refit here.

  python tools/groot/convert_heldout_h264.py --src <hf snapshot dir> --manifest tools/groot/data/heldout_manifest_v1.json \
      --train-meta tools/groot/data/train_meta --out <dataset dir> --ffmpeg <ffmpeg> [--lowdim-only] [--threads 4]
"""
import argparse, hashlib, json, os, shutil, subprocess, sys
import numpy as np, pyarrow as pa, pyarrow.parquet as pq

H, W = 480, 848; FB = H * W * 3; FPS = 15; LEAD = 2
CAMS = ["bird_eye", "left_wrist", "right_wrist"]
TASK = "pick up the cup from the table and place it under the coffee outlet"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def low_priority():
    if os.name == "nt":
        return {"creationflags": 0x00000040}          # IDLE_PRIORITY_CLASS
    return {"preexec_fn": lambda: os.nice(19)}


def build_lowdim(src_table, out_path, episode_index, index0):
    """src_table: the source episode (any column subset incl. observation.state, action). Returns rows written."""
    S0 = np.array(src_table.column("observation.state").to_pylist(), np.float32)
    A0 = np.array(src_table.column("action").to_pylist(), np.float32)
    S, A = S0[LEAD:-1], A0[LEAD + 1:]; n = len(S)
    tb = pa.table({"observation.state": [list(map(float, r)) for r in S], "action": [list(map(float, r)) for r in A],
                   "timestamp": pa.array((np.arange(n) / FPS).astype(np.float32)), "frame_index": pa.array(np.arange(n, dtype=np.int64)),
                   "episode_index": pa.array(np.full(n, episode_index, np.int64)), "index": pa.array(np.arange(index0, index0 + n, dtype=np.int64)),
                   "task_index": pa.array(np.zeros(n, np.int64)), "annotation.human.task_description": pa.array(np.zeros(n, np.int64)),
                   "next.done": pa.array(np.r_[np.zeros(n - 1, bool), True])})
    tb = tb.cast(pa.schema([pa.field("observation.state", pa.list_(pa.float32())), pa.field("action", pa.list_(pa.float32()))] + list(tb.schema)[2:]))
    pq.write_table(tb, out_path)
    return n


def episode_table(src, ep):
    """Rows of one source episode from its data file (only the columns needed)."""
    t = pq.read_table(os.path.join(src, ep["data_file"]), columns=["episode_index", "frame_index", "timestamp", "observation.state", "action"])
    m = np.array(t.column("episode_index").to_pylist()) == ep["source_episode_index"]
    t = t.filter(pa.array(m)); order = np.argsort(np.array(t.column("frame_index").to_pylist()))
    return t.take(pa.array(order))


def decode(ffmpeg, args):
    p = subprocess.run([ffmpeg, "-v", "error", "-hwaccel", "none", "-c:v", "libdav1d"] + args + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                       capture_output=True, check=True, **low_priority())
    a = np.frombuffer(p.stdout, np.uint8); assert a.size % FB == 0
    return a.reshape(-1, H, W, 3)


def psnr(a, b):
    m = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 99.0 if m == 0 else float(10 * np.log10(255 ** 2 / m))


def convert(ffmpeg, src, ep, i, cam, out_dir, n, src_ts, threads):
    vs = ep["video_source"][cam]; s0 = int(round(vs["from_timestamp"] * FPS)); n_src = ep["source_frames"]
    seg = decode(ffmpeg, ["-threads", str(threads), "-i", os.path.join(src, vs["file"]), "-vf", f"select=between(n\\,{s0}\\,{s0 + n_src - 1})", "-vsync", "0"])
    out = os.path.join(out_dir, "videos", "chunk-000", f"observation.images.{cam}", f"episode_{i:06d}.mp4"); os.makedirs(os.path.dirname(out), exist_ok=True)
    enc = subprocess.run([ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                          "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-g", "15", "-bf", "0",
                          "-threads", str(threads), "-an", out], input=seg[LEAD:LEAD + n].tobytes(), capture_output=True, **low_priority())
    if enc.returncode:
        return {"episode_index": i, "cam": cam, "error": enc.stderr.decode()[-300:]}
    dec = subprocess.run([ffmpeg, "-v", "error", "-i", out, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True, **low_priority()).stdout
    dec = np.frombuffer(dec, np.uint8).reshape(-1, H, W, 3)
    ref = seg[LEAD:LEAD + n + 1]
    ps = [psnr(dec[k], ref[k]) for k in range(min(len(dec), n))]
    diffs = [float(np.abs(ref[k + 1].astype(np.int16) - ref[k].astype(np.int16)).mean()) for k in range(n - 1)]
    km = int(np.argmax(diffs[1:-1])) + 1
    nb = {"k": km, "same": psnr(dec[km], ref[km]), "prev": psnr(dec[km], ref[km - 1]), "next": psnr(dec[km], ref[km + 1])}
    # timestamps: source frame of row t is s0 + LEAD + t; its episode time must equal the source parquet timestamp of that frame
    ts_ok = src_ts is None or bool(np.allclose(np.asarray(src_ts[LEAD:LEAD + n]), (LEAD + np.arange(n)) / FPS, atol=1e-4))
    ok = len(seg) == n_src and len(dec) == n and abs(vs["from_timestamp"] * FPS - s0) < 1e-3 and min(ps) >= 35 and nb["same"] > max(nb["prev"], nb["next"]) and ts_ok
    return {"episode_index": i, "run": ep["run"], "cam": cam, "ok": bool(ok), "src_frames_decoded": int(len(seg)), "src_frames_expected": n_src,
            "out_frames": int(len(dec)), "rows": n, "timestamps_match": ts_ok, "psnr_min": round(min(ps), 2), "neighbour": nb,
            "first_two_identical": bool(np.array_equal(ref[0], ref[1])), "sha256": sha(out), "bytes": os.path.getsize(out)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--train-meta", required=True); ap.add_argument("--out", required=True); ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--lowdim-only", action="store_true")
    ap.add_argument("--lowdim-src", default=None, help="directory with ep<source index>.parquet extracts instead of the data files")
    a = ap.parse_args(); man = json.load(open(a.manifest)); out = a.out
    os.makedirs(os.path.join(out, "meta"), exist_ok=True); os.makedirs(os.path.join(out, "data", "chunk-000"), exist_ok=True)
    eps, gi, checks, src_hash = [], 0, [], {}
    if not a.lowdim_only:
        for f in sorted({e["data_file"] for e in man["episodes"]} | {e["video_source"][c]["file"] for e in man["episodes"] for c in CAMS}):
            want = man["source_sha256"][f]; got = sha(os.path.join(a.src, f)); src_hash[f] = got == want
            if got != want:
                raise SystemExit(f"source file hash mismatch {f}: {got} != {want}")
    for i, ep in enumerate(man["episodes"]):
        if a.lowdim_src:
            t = pq.read_table(os.path.join(a.lowdim_src, f"ep{ep['source_episode_index']:03d}.parquet")); src_ts = None
        else:
            t = episode_table(a.src, ep); src_ts = t.column("timestamp").to_pylist()
        assert t.num_rows == ep["source_frames"], (t.num_rows, ep["source_frames"])
        n = build_lowdim(t, os.path.join(out, "data", "chunk-000", f"episode_{i:06d}.parquet"), i, gi); gi += n
        eps.append({"episode_index": i, "tasks": [TASK], "length": n})
        if not a.lowdim_only:
            for c in CAMS:
                r = convert(a.ffmpeg, a.src, ep, i, c, out, n, src_ts, a.threads); checks.append(r)
                print(json.dumps({k: r.get(k) for k in ("episode_index", "run", "cam", "ok", "out_frames", "rows", "psnr_min", "error")}), flush=True)
    info = json.load(open(os.path.join(a.train_meta, "info.json")))
    info.update(total_episodes=len(eps), total_frames=gi, total_videos=0 if a.lowdim_only else 3 * len(eps), splits={"test": f"0:{len(eps)}"})
    json.dump(info, open(os.path.join(out, "meta", "info.json"), "w"), indent=1)
    for f in ("modality.json", "tasks.jsonl", "stats.json", "relative_stats.json"):
        shutil.copyfile(os.path.join(a.train_meta, f), os.path.join(out, "meta", f))
    open(os.path.join(out, "meta", "episodes.jsonl"), "w").write("".join(json.dumps(e) + "\n" for e in eps))
    open(os.path.join(out, "meta", "STATS_ARE_FROM_TRAIN.txt"), "w").write("stats.json and relative_stats.json are the training statistics; never refit on held-out data.\n")
    shutil.copyfile(a.manifest, os.path.join(out, "meta", "crossbot_heldout_manifest.json"))
    summ = {"episodes": len(eps), "rows": gi, "videos": len(checks), "videos_ok": sum(bool(c.get("ok")) for c in checks),
            "source_files_verified": len(src_hash), "parquet_sha256": {e["episode_index"]: sha(os.path.join(out, "data", "chunk-000", f"episode_{e['episode_index']:06d}.parquet")) for e in eps}}
    json.dump({"summary": summ, "videos": checks}, open(os.path.join(out, "meta", "crossbot_heldout_checks.json"), "w"), indent=1)
    print("SUMMARY " + json.dumps({k: v for k, v in summ.items() if k != "parquet_sha256"}))


if __name__ == "__main__":
    main()
