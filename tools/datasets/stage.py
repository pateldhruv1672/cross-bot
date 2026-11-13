#!/usr/bin/env python3
"""Laptop-side staging: convert -> pack -> push -> prune, and the Spark receiver (stdlib only for receive-*).

  python tools/datasets/stage.py convert --staging D --shard S --budget-gb 60 EPISODE_DIR...
  python tools/datasets/stage.py pack    --staging D --shard S --variant rgbd [--chunk-mb 64]
  python tools/datasets/stage.py push    --staging D --shard S --variant rgbd --host spark --inbox ~/Dhruv/data/lerobot_inbox
  python tools/datasets/stage.py prune   --staging D --shard S --variant rgbd     # only after a verified receipt
  python tools/datasets/stage.py receive-status|receive-finish --inbox DIR --name NAME  (receiver)
Raw recordings are never deleted: unsafe shard/variant/name values exit 2 with status "refused" before any I/O.
"""
import argparse, json, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("receive-status", "receive-finish"):
        s = sub.add_parser(n); s.add_argument("--inbox", required=True); s.add_argument("--name", required=True)
    mg = sub.add_parser("merge"); mg.add_argument("roots", nargs="+"); mg.add_argument("--out", required=True); mg.add_argument("--repo-id", required=True)
    c = sub.add_parser("convert"); c.add_argument("episodes", nargs="+"); c.add_argument("--staging", required=True); c.add_argument("--shard", required=True)
    c.add_argument("--budget-gb", type=float, default=60); c.add_argument("--variants", default="rgb,rgbd"); c.add_argument("--content", action="store_true")
    for n in ("pack", "push", "prune"):
        s = sub.add_parser(n); s.add_argument("--staging", required=True); s.add_argument("--shard", required=True); s.add_argument("--variant", required=True)
        if n == "pack":
            s.add_argument("--chunk-mb", type=int, default=64)
        if n == "push":
            s.add_argument("--host", default="spark"); s.add_argument("--inbox", default="~/Dhruv/data/lerobot_inbox")
            s.add_argument("--remote-py", default="python3"); s.add_argument("--remote-tool", default="~/Dhruv/wt/dataset-lerobot/tools/datasets/stage.py")
    a = ap.parse_args()
    try:
        run(a)
    except Exception as e:                       # UnsafeStagingPath and any other failure: nonzero exit, never "converted"
        if type(e).__name__ != "UnsafeStagingPath":
            raise
        print(json.dumps({"status": "refused", "cmd": a.cmd, "error": str(e)})); sys.exit(2)


def run(a):
    if a.cmd.startswith("receive"):
        import importlib.util
        spec = importlib.util.spec_from_file_location("staging", REPO / "crossbot" / "datasets" / "staging.py")
        st = importlib.util.module_from_spec(spec); spec.loader.exec_module(st)   # no numpy/lerobot import
        fn = st.receive_status if a.cmd == "receive-status" else st.receive_finish
        print(json.dumps(fn(Path(a.inbox).expanduser(), a.name))); return
    from crossbot.datasets import staging as st
    sd = Path(getattr(a, "staging", "."))
    if a.cmd in ("pack", "push", "prune"):
        st.safe_token(a.shard, "shard"); st.safe_token(a.variant, "variant")
    name = f"{getattr(a, 'shard', '')}-{getattr(a, 'variant', '')}"
    if a.cmd == "merge":
        print(json.dumps(st.merge_shards(a.roots, a.out, a.repo_id), indent=1)); return
    if a.cmd == "convert":
        from crossbot.hal.episode import validate_episode
        r = st.convert_batch(a.episodes, sd, a.shard, tuple(a.variants.split(",")), int(a.budget_gb * (1 << 30)),
                             diagnostic=not a.content, validate=validate_episode, repo_dir=REPO)
    elif a.cmd == "pack":
        r = st.pack_shard(sd / "shards" / a.variant / a.shard, sd / "outbox", name, a.chunk_mb); r.pop("shard_files_sha256", None)
    elif a.cmd == "push":
        r = st.push(sd / "outbox", name, a.host, a.inbox, a.remote_py, a.remote_tool)
    else:
        r = st.prune_staged(sd / "outbox", sd, name, sd / "shards" / a.variant / a.shard)
    print(json.dumps(r, indent=1, default=str))


if __name__ == "__main__":
    main()
