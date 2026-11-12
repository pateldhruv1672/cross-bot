"""Download the coffee-lab SimReady packages (CC-BY-4.0) listed in envs/coffee_lab/layout.yaml.

Each asset's whole SimReady package (USD, textures, LICENSE, metadata) is fetched as a ZIP from NVIDIA SimReady
Central (https://nvidia-simready-central.hf.space /download/asset) and unpacked to
envs/coffee_lab/assets/simready/<asset id>/ (gitignored). envs/coffee_lab/assets.lock.json records the source URL,
the root USD inside the package, the ZIP SHA-256 and whether the package ships a LICENSE file.

    python tools/envs/fetch_assets.py [--only id1,id2] [--workers 4] [--force]
"""
import argparse, hashlib, io, json, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import unquote

import requests
import yaml

ROOT = Path(__file__).resolve().parents[2]
ENV = ROOT / "envs" / "coffee_lab"
API = "https://nvidia-simready-central.hf.space/download/asset"


def fetch(asset_id, spec, force=False, retries=3):
    dest = ENV / "assets" / "simready" / asset_id
    name = unquote(spec["url"].rsplit("/", 1)[1])
    done = dest / ".fetched.json"
    if done.exists() and not force:
        return json.loads(done.read_text(encoding="utf-8"))
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(API, params={"asset_url": spec["url"]}, timeout=600)
            r.raise_for_status()
            if not r.content.startswith(b"PK"):
                raise RuntimeError(f"not a zip ({r.headers.get('content-type')}): {r.content[:200]!r}")
            break
        except Exception as e:   # transient network errors: bounded retry
            last = e
            time.sleep(3 * (attempt + 1))
    else:
        raise RuntimeError(f"{asset_id}: download failed after {retries} attempts: {last}")
    sha = hashlib.sha256(r.content).hexdigest()
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    dest.mkdir(parents=True, exist_ok=True)
    zf.extractall(dest)
    files = [Path(n) for n in zf.namelist()]
    roots = [f for f in files if f.name == name]
    if not roots:
        raise RuntimeError(f"{asset_id}: root USD {name} not in package ({len(files)} files)")
    root = min(roots, key=lambda p: len(p.parts))
    lic = [str(f) for f in files if f.name.upper().startswith("LICENSE")]
    rec = {"id": asset_id, "url": spec["url"], "license": spec.get("license"), "root_usd": root.as_posix(),
           "zip_sha256": sha, "zip_bytes": len(r.content), "files": len(files), "license_files": lic,
           "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    done.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    lay = yaml.safe_load((ENV / "layout.yaml").read_text(encoding="utf-8"))
    want = {k: v for k, v in lay["assets"].items() if v["source"] == "simready"}
    if a.only:
        want = {k: v for k, v in want.items() if k in a.only.split(",")}
    lock_path = ENV / "assets.lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.exists() else {}
    failed = {}
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(fetch, k, v, a.force): k for k, v in want.items()}
        for f in as_completed(futs):
            k = futs[f]
            try:
                rec = f.result()
                lock[k] = {x: rec[x] for x in ("url", "license", "root_usd", "zip_sha256", "zip_bytes", "license_files")}
                print(f"ok   {k:16s} {rec['zip_bytes'] / 1e6:7.1f} MB  {rec['root_usd']}", flush=True)
            except Exception as e:
                failed[k] = str(e)
                print(f"FAIL {k}: {e}", flush=True)
    lock_path.write_text(json.dumps(dict(sorted(lock.items())), indent=1) + "\n", encoding="utf-8")
    if failed:
        sys.exit(f"{len(failed)} asset(s) failed: {sorted(failed)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
