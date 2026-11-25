"""Download a user-selected versioned SimReady Central USD package; no auto-licensing."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="configs/simready_manifest.example.json")
    p.add_argument("--output", default="assets/simready")
    args = p.parse_args()
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise SystemExit("Install with pip install -e '.[assets]'") from exc
    manifest = json.loads(Path(args.manifest).read_text())
    for prop in manifest["props"]:
        for key in ("repo_id", "revision", "path", "license"):
            if not prop.get(key) or prop[key].startswith(("REPLACE_", "VERIFY_")):
                raise SystemExit(f"Cannot fetch {prop.get('name')}: select a real SimReady package and set {key}")
        path = hf_hub_download(repo_id=prop["repo_id"], repo_type="dataset", revision=prop["revision"],
                               filename=prop["path"], local_dir=args.output)
        print(f"{prop['name']}: {path} (license declared: {prop['license']})")


if __name__ == "__main__":
    main()
