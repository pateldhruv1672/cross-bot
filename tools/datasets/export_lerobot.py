#!/usr/bin/env python3
"""Export crossbot-episode/v1 recordings to a local LeRobot v3 dataset (no upload).

  python tools/datasets/export_lerobot.py --variant rgbd --repo-id dhruv1672/crossbot-g1-tray-delivery-rgbd \
      --root /data/lerobot/diag/g1-rgbd --diagnostic EPISODE_DIR [EPISODE_DIR ...]

--diagnostic (default) records gate failures without refusing; --content enforces the dataset-content gate.
Uploading is a separate, approved step; this tool never talks to the Hugging Face Hub.
"""
import argparse, json, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from crossbot.datasets.lerobot_export import export, gate_episode, load_episode   # noqa: E402
from crossbot.hal.episode import validate_episode                                   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", nargs="+")
    ap.add_argument("--variant", choices=["rgb", "rgbd", "rgbd_input"], required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--root", required=True)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--diagnostic", action="store_true", default=True)
    g.add_argument("--content", action="store_true")
    ap.add_argument("--gate-only", action="store_true", help="print gate results and exit")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--zstd-level", type=int, default=9, help="data parquet recompression level, 0 = keep LeRobot snappy")
    a = ap.parse_args()
    if a.gate_only:
        for d in a.episodes:
            print(json.dumps({"episode": Path(d).name, **gate_episode(load_episode(d), validate_episode)}))
        return
    info = export(a.episodes, a.root, a.repo_id, a.variant, diagnostic=not a.content, validate=validate_episode,
                  image_writer_threads=a.threads, max_frames=a.max_frames, repo_dir=REPO, parquet_zstd_level=a.zstd_level or None)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
