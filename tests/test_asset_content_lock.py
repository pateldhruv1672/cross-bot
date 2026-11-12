"""Content lock for SimReady packages: verifier accepts exact bytes, rejects changed/extra files (no network)."""
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "envs"))
import verify_asset_content as V  # noqa: E402


def test_content_lock_is_revision_pinned():
    lock = json.loads((ROOT / "envs/coffee_lab/assets.content-lock.json").read_text())
    for aid, a in lock["assets"].items():
        assert len(a["revision"]) == 40 and a["files"] and "CC-BY-4.0" in a["license"]
        assert a["hf_match"]["mismatch"] == 0 and a["hf_match"]["missing_local"] == 0 and a["hf_match"]["extra_local"] == 0
        dig = hashlib.sha256("\n".join(f"{k} {a['files'][k]}" for k in sorted(a["files"])).encode()).hexdigest()
        assert dig == a["content_manifest_sha256"]


def test_verifier_exact_changed_and_extra(tmp_path):
    d = tmp_path / "x"; (d / "sub").mkdir(parents=True)
    (d / "sub" / "a.usd").write_bytes(b"hello"); (d / "b.png").write_bytes(b"\x00\x01")
    files = {"sub/a.usd": hashlib.sha256(b"hello").hexdigest(), "b.png": hashlib.sha256(b"\x00\x01").hexdigest()}
    spec = {"files": files, "content_manifest_sha256": hashlib.sha256("\n".join(f"{k} {files[k]}" for k in sorted(files)).encode()).hexdigest()}
    (d / ".fetched.json").write_text("{}")                      # download bookkeeping is ignored
    assert V.verify("x", spec, tmp_path)["ok"]
    (d / "b.png").write_bytes(b"\x00\x02")
    r = V.verify("x", spec, tmp_path); assert not r["ok"] and r["mismatch_or_missing"] == ["b.png"]
    (d / "b.png").write_bytes(b"\x00\x01"); (d / "c.txt").write_text("new")
    r = V.verify("x", spec, tmp_path); assert not r["ok"] and r["extra"] == ["c.txt"]
