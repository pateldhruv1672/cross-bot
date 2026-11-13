"""Windows-native checks for R1-R3 of crossbot.datasets.staging (real Windows path semantics, temp fixtures only).
Skipped elsewhere. Runnable without pytest:  python tests/test_staging_windows.py  (prints JSON, exit 1 on failure)."""
import json, os, shutil, sys, tempfile, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crossbot.datasets import staging as st

try:
    import pytest
    pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows path semantics")
except ImportError:          # stdlib runner below
    pytest = None


def _raises(fn, *a, **k):
    try:
        fn(*a, **k)
    except st.UnsafeStagingPath as e:
        return str(e)
    raise AssertionError(f"{fn.__name__}{a} did not raise UnsafeStagingPath")


def _tmp():
    return Path(tempfile.mkdtemp(prefix="crossbot_staging_win_"))


def _raw_episode(d: Path) -> Path:
    d.mkdir(parents=True); (d / "meta.json").write_text(json.dumps({"episode": d.name}))
    (d / "steps.jsonl").write_text(""); (d / "manifest.json").write_text(json.dumps({"frames": 0, "files": {}}))
    return d


def test_windows_path_semantics_observed():
    """Documents the aliasing the tokens must prevent: '...' and 'a.' collapse on Windows."""
    t = _tmp()
    try:
        b = t / "shards"; (b / "rgb" / "a").mkdir(parents=True)
        assert (b / "rgb" / "...").resolve() == (b / "rgb").resolve()          # reviewer probe
        assert (b / "rgb" / "a.").exists()                                      # trailing dot aliases 'a'
    finally:
        shutil.rmtree(t)


def test_windows_tokens_rejected():
    for bad in ("...", "a.", "abc..", "CON", "con", "Con.tar", "nul.txt", "NUL", "aux.json", "COM1", "com9.x", "LPT1.tar.part00001"):
        _raises(st.safe_token, bad)


def test_windows_convert_dot_shard_keeps_sibling():
    import crossbot.datasets.lerobot_export as LE
    t = _tmp(); orig = LE.export
    LE.export = lambda eps, root, rid, v, **k: (Path(root).mkdir(parents=True, exist_ok=True), {"episodes": [{"frames": 0}]})[1]
    try:
        staging = t / "stage"; other = staging / "shards" / "rgb" / "shard_A"; other.mkdir(parents=True); (other / "x").write_text("1")
        ep = _raw_episode(t / "raw")
        for bad in ("...", "a.", "CON", "nul.txt"):
            _raises(st.convert_batch, [str(ep)], staging, bad, variants=("rgb",))
        assert (other / "x").exists()
        assert st.convert_batch([str(ep)], staging, "shard_B", variants=("rgb",))["status"] == "converted"
        assert (other / "x").exists()
    finally:
        LE.export = orig; shutil.rmtree(t)


def test_windows_exact_depth_without_token_check():
    """Token check bypassed: exact_path itself must refuse Windows aliases ('...', 'a.', case alias)."""
    t = _tmp(); saved = st.safe_token
    try:
        b = t / "shards"; (b / "rgb" / "a").mkdir(parents=True); (b / "RGB2").mkdir()
        st.safe_token = lambda v, kind="name": v
        _raises(st.exact_path, b, "rgb", "...")
        _raises(st.exact_path, b, "rgb", "a.")
        try:
            p = st.exact_path(b, "rgb2")
            assert p.resolve().name == "rgb2", "accepted only if the basename is preserved exactly"
        except st.UnsafeStagingPath:
            pass                                                                   # case alias refused
    finally:
        st.safe_token = saved; shutil.rmtree(t)


def test_windows_junction_shard_and_base_refused():
    import _winapi
    import crossbot.datasets.lerobot_export as LE
    t = _tmp(); orig = LE.export; calls = []
    LE.export = lambda eps, root, rid, v, **k: (calls.append(root), {"episodes": [{"frames": 0}]})[1]
    try:
        victim = t / "victim"; (victim / "rgb" / "S1").mkdir(parents=True); (victim / "rgb" / "S1" / "rec.npz").write_text("raw")
        staging = t / "stage"; (staging / "shards" / "rgb").mkdir(parents=True)
        ep = _raw_episode(t / "raw")
        _winapi.CreateJunction(str(victim / "rgb" / "S1"), str(staging / "shards" / "rgb" / "jshard"))
        _raises(st.convert_batch, [str(ep)], staging, "jshard", variants=("rgb",))
        staging2 = t / "stage2"; staging2.mkdir()
        _winapi.CreateJunction(str(victim), str(staging2 / "shards"))           # reviewer R3 case with a junction
        _raises(st.convert_batch, [str(ep)], staging2, "S1", variants=("rgb",))
        assert (victim / "rgb" / "S1" / "rec.npz").read_text() == "raw" and calls == []
    finally:
        LE.export = orig
        for j in (t / "stage" / "shards" / "rgb" / "jshard", t / "stage2" / "shards"):
            if os.path.lexists(j):
                os.rmdir(j)                                                        # removes the junction only
        shutil.rmtree(t)


def test_windows_hardlink_tar_replaced_not_written_through():
    t = _tmp()
    try:
        victim = t / "victim.bin"; victim.write_bytes(b"irreplaceable")
        shard = t / "stage" / "shards" / "rgb" / "s1"; shard.mkdir(parents=True); (shard / "f.txt").write_text("data")
        outbox = t / "stage" / "outbox"; outbox.mkdir()
        os.link(victim, outbox / "s1-rgb.manifest.json")
        st.pack_shard(shard, outbox, "s1-rgb", chunk_mb=1)
        assert victim.read_bytes() == b"irreplaceable"
    finally:
        shutil.rmtree(t)


def test_windows_symlink_tar_refused_if_creatable():
    t = _tmp()
    try:
        victim = t / "victim.bin"; victim.write_bytes(b"irreplaceable")
        shard = t / "stage" / "shards" / "rgb" / "s1"; shard.mkdir(parents=True); (shard / "f.txt").write_text("data")
        outbox = t / "stage" / "outbox"; outbox.mkdir()
        try:
            os.symlink(victim, outbox / "s1-rgb.tar")
        except OSError:
            return "skipped: symlink creation needs privilege on this host"
        _raises(st.pack_shard, shard, outbox, "s1-rgb", chunk_mb=1)
        assert victim.read_bytes() == b"irreplaceable"
    finally:
        shutil.rmtree(t)


if __name__ == "__main__":
    res = {"platform": sys.platform, "python": sys.version.split()[0]}; fails = 0
    for n, f in sorted(globals().items()):
        if n.startswith("test_") and callable(f):
            try:
                out = f(); res[n] = "PASS" + (f" ({out})" if out else "")
            except Exception:
                fails += 1; res[n] = "FAIL: " + traceback.format_exc()[-800:]
    res["failed"] = fails
    print(json.dumps(res, indent=1)); sys.exit(1 if fails else 0)
