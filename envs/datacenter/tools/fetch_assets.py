"""Fetch optional SimReady assets for the datacenter pack (visual only). Not run in CI.

  python envs/datacenter/tools/fetch_assets.py            # -> envs/datacenter/assets/VR3307/...
Uses huggingface_hub; the dataset is public (CC-BY-4.0, see ASSETS.md). HF_TOKEN from the environment if present.
"""
from pathlib import Path

REPO_ID, REV = "Vertiv/simready-assets", "38c9c1a3de37b6b00944fd57384819842b3ff0aa"
DEST = Path(__file__).resolve().parents[1] / "assets"


def main():
    from huggingface_hub import snapshot_download
    p = snapshot_download(REPO_ID, repo_type="dataset", revision=REV, allow_patterns=["VR3307/*"], local_dir=DEST)
    usd = Path(p) / "VR3307" / "simready_usd" / "VR3307_main.usd"
    print(usd, usd.exists())


if __name__ == "__main__":
    main()
