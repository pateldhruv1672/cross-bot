"""R1-R4 hardening of crossbot.datasets.staging (independent delta review of PR #64 @0917830).
R1 Windows aliasing tokens + exact-depth paths, R2 no-follow file creation, R3 symlinked bases/ancestors, R4 remote paths.
Windows-native behaviour is exercised separately by tests/test_staging_windows.py on a Windows host."""
import json, os
from pathlib import Path
import pytest
from crossbot.datasets import staging as st


def _raw_episode(d: Path) -> Path:
    d.mkdir(parents=True); (d / "meta.json").write_text(json.dumps({"episode": d.name}))
    (d / "steps.jsonl").write_text(""); (d / "manifest.json").write_text(json.dumps({"frames": 0, "files": {}}))
    return d


@pytest.fixture
def fake_export(monkeypatch):
    import crossbot.datasets.lerobot_export as LE
    calls = []

    def fx(eps, root, repo_id, v, **kw):
        calls.append(str(root)); Path(root).mkdir(parents=True, exist_ok=True); (Path(root) / "out").write_text("x")
        return {"episodes": [{"frames": 0}]}
    monkeypatch.setattr(LE, "export", fx)
    return calls


# ------------------------------------------------------------------------------------------------- R1
@pytest.mark.parametrize("bad", ["...", "....", "a.", "abc..", "shard.", "CON", "con", "Con.tar", "nul.txt", "NUL", "nul",
                                 "aux.json", "prn", "com1", "COM9.x", "Com0", "lpt0", "LPT1.tar.part00001", "lpt9.manifest.json"])
def test_r1_windows_aliasing_tokens_rejected(bad):
    with pytest.raises(st.UnsafeStagingPath):
        st.safe_token(bad)


@pytest.mark.parametrize("ok", ["a..b", "console", "com10", "lpt10", "nul_ok", "connect", "shard-001", "rgb", "s1-rgb.tar.part00000", "a.b"])
def test_r1_ordinary_tokens_still_accepted(ok):
    assert st.safe_token(ok) == ok


def test_r1_dot_only_shard_cannot_target_variant_dir(tmp_path, fake_export):
    staging = tmp_path / "stage"; other = staging / "shards" / "rgb" / "shard_A"; other.mkdir(parents=True); (other / "x").write_text("1")
    ep = _raw_episode(tmp_path / "raw")
    for bad in ("...", "a.", "CON", "nul.txt"):
        with pytest.raises(st.UnsafeStagingPath):
            st.convert_batch([str(ep)], staging, bad, variants=("rgb",))
        with pytest.raises(st.UnsafeStagingPath):
            st.convert_batch([str(ep)], staging, "ok", variants=(bad,))
    assert (other / "x").exists() and fake_export == []


def test_r1_exact_depth_and_basename(tmp_path, monkeypatch):
    """With token validation and link checks bypassed, a component that resolves elsewhere (here a self-referencing
    directory alias, the Linux analogue of Windows '...'/'a.'/case aliases) is still refused by the exact-depth check."""
    base = tmp_path / "shards"; (base / "rgb" / "shard_A").mkdir(parents=True)
    (base / "rgb" / "alias").symlink_to(base / "rgb", target_is_directory=True)
    monkeypatch.setattr(st, "safe_token", lambda v, kind="name": v)
    monkeypatch.setattr(st, "no_links", lambda p: Path(os.path.abspath(p)))
    with pytest.raises(st.UnsafeStagingPath):
        st.exact_path(base, "rgb", "alias")
    with pytest.raises(st.UnsafeStagingPath):
        st.exact_path(base, "rgb", "..")
    assert st.exact_path(base, "rgb", "shard_A") == base / "rgb" / "shard_A"


def test_r1_prune_requires_exact_layout(tmp_path):
    staging = tmp_path / "stage"; shard = staging / "shards" / "rgb" / "s1"; shard.mkdir(parents=True)
    outbox = staging / "outbox"; outbox.mkdir()
    for sr in (staging / "shards" / "rgb", staging / "shards" / "rgb" / "s1" / "deeper", staging / "shards" / "rgb" / "..." ):
        with pytest.raises(st.UnsafeStagingPath):
            st.prune_staged(outbox, staging, "s1-rgb", sr)
    assert shard.exists()


# ------------------------------------------------------------------------------------------------- shared fixtures
def _pack(tmp, name="s1-rgb"):
    shard = tmp / "stage" / "shards" / "rgb" / "s1"; shard.mkdir(parents=True); (shard / "f.txt").write_text("data")
    outbox = tmp / "stage" / "outbox"
    return shard, outbox, st.pack_shard(shard, outbox, name, chunk_mb=1)


def _deliver(tmp, outbox, man, name="s1-rgb"):
    d = tmp / "inbox" / name; d.mkdir(parents=True)
    for c in man["chunks"]:
        (d / c["file"]).write_bytes((outbox / c["file"]).read_bytes())
    (d / f"{name}.manifest.json").write_text(json.dumps(man))
    return tmp / "inbox", d


# ------------------------------------------------------------------------------------------------- R2
def test_r2_pack_refuses_preplanted_tar_symlink(tmp_path):
    victim = tmp_path / "victim.bin"; victim.write_bytes(b"irreplaceable")
    shard = tmp_path / "stage" / "shards" / "rgb" / "s1"; shard.mkdir(parents=True); (shard / "f.txt").write_text("data")
    outbox = tmp_path / "stage" / "outbox"; outbox.mkdir(parents=True)
    (outbox / "s1-rgb.tar").symlink_to(victim)
    with pytest.raises(st.UnsafeStagingPath):
        st.pack_shard(shard, outbox, "s1-rgb", chunk_mb=1)
    assert victim.read_bytes() == b"irreplaceable"


@pytest.mark.parametrize("planted", ["s1-rgb.tar.part00000", "s1-rgb.manifest.json"])
def test_r2_pack_refuses_preplanted_chunk_or_manifest_symlink(tmp_path, planted):
    victim = tmp_path / "victim.bin"; victim.write_bytes(b"irreplaceable")
    shard = tmp_path / "stage" / "shards" / "rgb" / "s1"; shard.mkdir(parents=True); (shard / "f.txt").write_text("data")
    outbox = tmp_path / "stage" / "outbox"; outbox.mkdir(parents=True)
    (outbox / planted).symlink_to(victim)
    with pytest.raises(st.UnsafeStagingPath):
        st.pack_shard(shard, outbox, "s1-rgb", chunk_mb=1)
    assert victim.read_bytes() == b"irreplaceable"


def test_r2_preplanted_hardlink_is_replaced_not_written_through(tmp_path):
    victim = tmp_path / "victim.bin"; victim.write_bytes(b"irreplaceable")
    shard = tmp_path / "stage" / "shards" / "rgb" / "s1"; shard.mkdir(parents=True); (shard / "f.txt").write_text("data")
    outbox = tmp_path / "stage" / "outbox"; outbox.mkdir(parents=True)
    os.link(victim, outbox / "s1-rgb.manifest.json")
    man = st.pack_shard(shard, outbox, "s1-rgb", chunk_mb=1)
    assert victim.read_bytes() == b"irreplaceable"
    assert json.loads((outbox / "s1-rgb.manifest.json").read_text())["tar_sha256"] == man["tar_sha256"]


def test_r2_receiver_refuses_preplanted_tar_symlink(tmp_path):
    """Reviewer case: inbox/<name>/<name>.tar -> victim was overwritten before the delete refused it."""
    victim = tmp_path / "victim.bin"; victim.write_bytes(b"irreplaceable")
    shard, outbox, man = _pack(tmp_path)
    inbox, d = _deliver(tmp_path, outbox, man)
    (d / "s1-rgb.tar").symlink_to(victim)
    with pytest.raises(st.UnsafeStagingPath):
        st.receive_finish(inbox, "s1-rgb")
    assert victim.read_bytes() == b"irreplaceable"


def test_r2_receiver_refuses_preplanted_receipt_symlink(tmp_path):
    victim = tmp_path / "victim.bin"; victim.write_bytes(b"irreplaceable")
    shard, outbox, man = _pack(tmp_path)
    inbox, d = _deliver(tmp_path, outbox, man)
    (d / "receipt.json").symlink_to(victim)
    with pytest.raises(st.UnsafeStagingPath):
        st.receive_finish(inbox, "s1-rgb")
    assert victim.read_bytes() == b"irreplaceable"


def test_r2_ledger_symlink_refused(tmp_path, fake_export):
    victim = tmp_path / "victim.txt"; victim.write_text("keep")
    staging = tmp_path / "stage"; staging.mkdir(); (staging / "ledger.jsonl").symlink_to(victim)
    ep = _raw_episode(tmp_path / "raw")
    with pytest.raises(st.UnsafeStagingPath):
        st.convert_batch([str(ep)], staging, "s1", variants=("rgb",))
    assert victim.read_text() == "keep"


def test_r2_push_record_symlink_refused(tmp_path, monkeypatch):
    victim = tmp_path / "victim.txt"; victim.write_text("keep")
    shard, outbox, man = _pack(tmp_path)
    (outbox / "s1-rgb.push.json").symlink_to(victim)

    class R:
        def __init__(self, out=""): self.returncode, self.stdout, self.stderr = 0, out, ""

    def fake_run(argv, **kw):
        if argv[0] == "ssh" and "receive-status" in argv[-1]:
            return R(json.dumps({"have": {}, "receipt": None}))
        if argv[0] == "ssh" and "sha256sum" in argv[-1]:
            return R(man["chunks"][0]["sha256"])
        if argv[0] == "ssh" and "receive-finish" in argv[-1]:
            return R(json.dumps({"ok": True, "tar_sha256": man["tar_sha256"]}))
        return R()
    monkeypatch.setattr(st.subprocess, "run", fake_run)
    with pytest.raises(st.UnsafeStagingPath):
        st.push(outbox, "s1-rgb", "spark", "~/in", "python3", "~/t/stage.py")
    assert victim.read_text() == "keep"


# ------------------------------------------------------------------------------------------------- R3
def test_r3_symlinked_shards_base_refused(tmp_path, fake_export):
    """Reviewer case: staging/shards -> raw tree; victim/rgb/S1 was deleted."""
    raw = tmp_path / "victim"; (raw / "rgb" / "S1").mkdir(parents=True); (raw / "rgb" / "S1" / "rec.npz").write_text("raw")
    staging = tmp_path / "stage"; staging.mkdir(); (staging / "shards").symlink_to(raw, target_is_directory=True)
    ep = _raw_episode(tmp_path / "e")
    with pytest.raises(st.UnsafeStagingPath):
        st.convert_batch([str(ep)], staging, "S1", variants=("rgb",))
    assert (raw / "rgb" / "S1" / "rec.npz").read_text() == "raw" and fake_export == []


@pytest.mark.parametrize("where", ["staging", "ancestor", "variant"])
def test_r3_symlinked_staging_ancestor_or_variant_refused(tmp_path, fake_export, where):
    real = tmp_path / "real"; (real / "stage" / "shards" / "rgb" / "S1").mkdir(parents=True)
    (real / "stage" / "shards" / "rgb" / "S1" / "keep").write_text("k")
    ep = _raw_episode(tmp_path / "e")
    if where == "staging":
        (tmp_path / "lnk").symlink_to(real / "stage", target_is_directory=True); staging = tmp_path / "lnk"; variant = "rgb"
    elif where == "ancestor":
        (tmp_path / "lnk").symlink_to(real, target_is_directory=True); staging = tmp_path / "lnk" / "stage"; variant = "rgb"
    else:
        (real / "stage" / "shards" / "v2").symlink_to(real / "stage" / "shards" / "rgb", target_is_directory=True)
        staging = real / "stage"; variant = "v2"
    with pytest.raises(st.UnsafeStagingPath):
        st.convert_batch([str(ep)], staging, "S1", variants=(variant,))
    assert (real / "stage" / "shards" / "rgb" / "S1" / "keep").exists() and fake_export == []


def test_r3_symlinked_inbox_and_outbox_refused(tmp_path):
    shard, outbox, man = _pack(tmp_path)
    inbox, d = _deliver(tmp_path, outbox, man)
    (tmp_path / "inbox_link").symlink_to(inbox, target_is_directory=True)
    with pytest.raises(st.UnsafeStagingPath):
        st.receive_finish(tmp_path / "inbox_link", "s1-rgb")
    with pytest.raises(st.UnsafeStagingPath):
        st.receive_status(tmp_path / "inbox_link", "s1-rgb")
    (tmp_path / "out_link").symlink_to(outbox, target_is_directory=True)
    with pytest.raises(st.UnsafeStagingPath):
        st.pack_shard(shard, tmp_path / "out_link", "s2-rgb", chunk_mb=1)
    (outbox / "s1-rgb.push.json").write_text(json.dumps({"receipt": {"ok": True, "tar_sha256": man["tar_sha256"]}}))
    with pytest.raises(st.UnsafeStagingPath):
        st.prune_staged(tmp_path / "out_link", tmp_path / "stage", "s1-rgb", shard)
    assert shard.exists() and (outbox / man["chunks"][0]["file"]).exists()


# ------------------------------------------------------------------------------------------------- R4
@pytest.mark.parametrize("bad", ["-rf", "-c", "--inbox", "~root/in", "~root", "~user/x", "a/~/b", "~/x~y", "~~/x", "/tmp/~a"])
def test_r4_remote_path_rejections(bad):
    with pytest.raises(st.UnsafeStagingPath):
        st.remote_path_arg(bad)


def test_r4_remote_path_accepted_forms():
    assert st.remote_path_arg("~") == '"$HOME"'
    assert st.remote_path_arg("~/Dhruv/data/in") == '"$HOME"/Dhruv/data/in'
    assert st.remote_path_arg("/data/in-box") == "/data/in-box"
    assert st.remote_path_arg("python3") == "python3"


@pytest.mark.parametrize("kw", [{"inbox": "-rf"}, {"inbox": "~root/in"}, {"remote_tool": "-c"}, {"remote_py": "~user/py"}, {"inbox": "~/a~b"}])
def test_r4_push_rejects_before_any_subprocess(tmp_path, monkeypatch, kw):
    shard, outbox, man = _pack(tmp_path)
    monkeypatch.setattr(st.subprocess, "run", lambda *a, **k: pytest.fail("no subprocess may run"))
    args = {"inbox": "~/in", "remote_py": "python3", "remote_tool": "~/t/stage.py"}; args.update(kw)
    with pytest.raises(st.UnsafeStagingPath):
        st.push(outbox, "s1-rgb", "spark", args["inbox"], args["remote_py"], args["remote_tool"])


# ------------------------------------------------------------------------------------------------- good path preserved
def test_full_round_trip_still_works(tmp_path, monkeypatch, fake_export):
    ep = _raw_episode(tmp_path / "raw")
    staging = tmp_path / "stage"
    assert st.convert_batch([str(ep)], staging, "s1", variants=("rgb",))["status"] == "converted"
    assert st.convert_batch([str(ep)], staging, "s1", variants=("rgb",))["status"] == "converted"     # replaces own shard
    shard = staging / "shards" / "rgb" / "s1"; outbox = staging / "outbox"
    man = st.pack_shard(shard, outbox, "s1-rgb", chunk_mb=1)
    man2 = st.pack_shard(shard, outbox, "s1-rgb", chunk_mb=1)                                     # re-pack overwrites own files
    assert man2["tar_sha256"] == man["tar_sha256"]
    inbox, d = _deliver(tmp_path, outbox, man)
    rec = st.receive_finish(inbox, "s1-rgb"); assert rec["ok"]
    assert st.receive_status(inbox, "s1-rgb")["receipt"]["ok"]
    (outbox / "s1-rgb.push.json").write_text(json.dumps({"receipt": rec}))
    r = st.prune_staged(outbox, staging, "s1-rgb", shard)
    assert r["pruned"] and not shard.exists() and (ep / "meta.json").exists()
    assert [json.loads(l)["event"] for l in (staging / "ledger.jsonl").read_text().splitlines()].count("converted") == 2
