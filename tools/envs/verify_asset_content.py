"""Verify extracted SimReady packages against envs/coffee_lab/assets.content-lock.json (per-file SHA-256).

assets.lock.json records the download ZIP hash, which SimReady Central changes on every download (it re-zips with the
current time); the content lock pins the extracted bytes to a revision-pinned Hugging Face tree instead. Offline, read-only.

    python tools/envs/verify_asset_content.py [--only mug_red,mug_white]      # exit 1 on any mismatch
"""
import argparse, hashlib, json, sys
from pathlib import Path

ENV = Path(__file__).resolve().parents[2] / "envs" / "coffee_lab"


def verify(asset_id: str, spec: dict, root: Path) -> dict:
    d = Path(root) / asset_id
    local = {}
    if d.is_dir():
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.name != ".fetched.json":
                local[p.relative_to(d).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    want = spec["files"]
    bad = sorted(k for k in want if local.get(k) != want[k])
    extra = sorted(set(local) - set(want))
    digest = hashlib.sha256("\n".join(f"{k} {local[k]}" for k in sorted(local)).encode()).hexdigest()
    return {"ok": not bad and not extra and digest == spec["content_manifest_sha256"], "mismatch_or_missing": bad,
            "extra": extra, "content_manifest_sha256": digest}


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=""); ap.add_argument("--root", default=str(ENV / "assets" / "simready"))
    a = ap.parse_args(argv)
    lock = json.loads((ENV / "assets.content-lock.json").read_text())
    ids = [i for i in lock["assets"] if not a.only or i in a.only.split(",")]
    ok = True
    for i in ids:
        r = verify(i, lock["assets"][i], Path(a.root))
        ok &= r["ok"]
        print(("ok   " if r["ok"] else "FAIL ") + i, json.dumps({k: v for k, v in r.items() if k != "ok"}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
