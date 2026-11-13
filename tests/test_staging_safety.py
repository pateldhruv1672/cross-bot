"""B1 regression tests (independent review of PR #64 @06492d2): staging paths must never escape their bases.
Reproduces the reviewer's traversal cases, symlink escapes, hostile receiver manifests and remote-shell quoting."""
import json, os, shlex, subprocess, sys, tarfile
from pathlib import Path
import pytest
from crossbot.datasets import staging as st

REPO = Path(__file__).resolve().parents[1]


def _raw_episode(d: Path) -> Path:
    """Minimal raw episode that passes verify_raw_episode (empty manifest file list)."""
    d.mkdir(parents=True); (d / "meta.json").write_text(json.dumps({"episode": d.name}))
    (d / "steps.jsonl").write_text(""); (d / "manifest.json").write_text(json.dumps({"frames": 0, "files": {}}))
    return d


@pytest.fixture
def area(tmp_path, monkeypatch):
    victim = tmp_path / "victim_raw_recordings"; victim.mkdir(); (victim / "episode_meta.json").write_text("irreplaceable")
    staging = tmp_path / "stage_area"; (staging / "shards" / "rgb").mkdir(parents=True)
    other = staging / "shards" / "rgb" / "shard_A"; other.mkdir(); (other / "x").write_text("1")
    ep = _raw_episode(tmp_path / "e_raw")
    calls = []
    import crossbot.datasets.lerobot_export as LE

    def fake_export(eps, root, repo_id, v, **kw):
        calls.append(str(root)); Path(root).mkdir(parents=True, exist_ok=True); return {"episodes": [{"frames": 0}]}
    monkeypatch.setattr(LE, "export", fake_export)
    return {"tmp": tmp_path, "victim": victim, "staging": staging, "other": other, "ep": ep, "calls": calls}


def _intact(a):
    assert (a["victim"] / "episode_meta.json").read_text() == "irreplaceable"
    assert (a["other"] / "x").exists()


def test_reviewer_sibling_traversal_refused(area):
    evil = os.path.relpath(area["victim"], area["staging"] / "shards" / "rgb")      # ../../../victim_raw_recordings
    with pytest.raises(st.UnsafeStagingPath):
        st.convert_batch([str(area["ep"])], area["staging"], evil, variants=("rgb",))
    _intact(area); assert area["calls"] == []


def test_reviewer_dotdot_refused(area):
    with pytest.raises(st.UnsafeStagingPath):
        st.convert_batch([str(area["ep"])], area["staging"], "..", variants=("rgb",))
    _intact(area); assert area["calls"] == []


@pytest.mark.parametrize("bad", ["", ".", "..", "-rf", "a/b", "a\\b", "x y", "$(touch p)", ";rm", "/abs", "../x", "a\nb", "é", "x" * 129])
def test_unsafe_tokens_rejected(area, bad):
    with pytest.raises(st.UnsafeStagingPath):
        st.convert_batch([str(area["ep"])], area["staging"], bad, variants=("rgb",))
    with pytest.raises(st.UnsafeStagingPath):
        st.convert_batch([str(area["ep"])], area["staging"], "ok", variants=(bad,))
    _intact(area); assert area["calls"] == []


def test_valid_convert_still_works_and_replaces_own_partial(area):
    r = st.convert_batch([str(area["ep"])], area["staging"], "shard_B", variants=("rgb",))
    assert r["status"] == "converted"
    (area["staging"] / "shards" / "rgb" / "shard_B" / "partial").write_text("p")
    r = st.convert_batch([str(area["ep"])], area["staging"], "shard_B", variants=("rgb",))
    assert r["status"] == "converted" and not (area["staging"] / "shards" / "rgb" / "shard_B" / "partial").exists()
    _intact(area)


def test_symlink_shard_escape_refused(area):
    link = area["staging"] / "shards" / "rgb" / "linkshard"; link.symlink_to(area["victim"], target_is_directory=True)
    with pytest.raises(st.UnsafeStagingPath):
        st.convert_batch([str(area["ep"])], area["staging"], "linkshard", variants=("rgb",))
    _intact(area)


def test_symlinked_variant_dir_escape_refused(area):
    (area["staging"] / "shards" / "evil").symlink_to(area["tmp"], target_is_directory=True)     # shards/evil -> parent of victim
    with pytest.raises(st.UnsafeStagingPath):
        st.convert_batch([str(area["ep"])], area["staging"], "victim_raw_recordings", variants=("evil",))
    _intact(area)


def test_raw_episode_inside_shard_refused(area):
    inside = _raw_episode(area["staging"] / "shards" / "rgb" / "shard_C" / "ep")
    with pytest.raises(st.UnsafeStagingPath):
        st.convert_batch([str(inside)], area["staging"], "shard_C", variants=("rgb",))
    assert (inside / "meta.json").exists()


def test_contained_helper():
    base = Path("/tmp/b")
    with pytest.raises(st.UnsafeStagingPath):
        st.contained(base, base)
    with pytest.raises(st.UnsafeStagingPath):
        st.contained(base / ".." / "c", base)
    assert st.contained(base / "x" / "y", base) == (base / "x" / "y").resolve()


def _pack(tmp, name="s1-rgb"):
    shard = tmp / "stage" / "shards" / "rgb" / "s1"; shard.mkdir(parents=True); (shard / "f.txt").write_text("data")
    outbox = tmp / "stage" / "outbox"; man = st.pack_shard(shard, outbox, name, chunk_mb=1)
    return shard, outbox, man


def test_prune_refuses_escape_and_symlink(tmp_path):
    victim = tmp_path / "victim"; victim.mkdir(); (victim / "raw").write_text("keep")
    shard, outbox, man = _pack(tmp_path)
    (outbox / "s1-rgb.push.json").write_text(json.dumps({"receipt": {"ok": True, "tar_sha256": man["tar_sha256"]}}))
    staging = tmp_path / "stage"
    with pytest.raises(st.UnsafeStagingPath):
        st.prune_staged(outbox, staging, "s1-rgb", victim)
    link = staging / "shards" / "rgb" / "lnk"; link.symlink_to(victim, target_is_directory=True)
    with pytest.raises(st.UnsafeStagingPath):
        st.prune_staged(outbox, staging, "s1-rgb", link)
    with pytest.raises(st.UnsafeStagingPath):
        st.prune_staged(outbox, staging, "..", shard)
    assert (victim / "raw").read_text() == "keep" and shard.exists()
    r = st.prune_staged(outbox, staging, "s1-rgb", shard)                      # the legitimate path still works
    assert r["pruned"] and not shard.exists() and (victim / "raw").exists()


def test_prune_refuses_hostile_local_manifest_chunk(tmp_path):
    victim = tmp_path / "victim.txt"; victim.write_text("keep")
    shard, outbox, man = _pack(tmp_path)
    man["chunks"][0]["file"] = "../../victim.txt"
    (outbox / "s1-rgb.manifest.json").write_text(json.dumps(man))
    (outbox / "s1-rgb.push.json").write_text(json.dumps({"receipt": {"ok": True, "tar_sha256": man["tar_sha256"]}}))
    with pytest.raises(st.UnsafeStagingPath):
        st.prune_staged(outbox, tmp_path / "stage", "s1-rgb", shard)
    assert victim.read_text() == "keep"


def _deliver(tmp, outbox, man, name="s1-rgb"):
    d = tmp / "inbox" / name; d.mkdir(parents=True)
    for c in man["chunks"]:
        (d / c["file"]).write_bytes((outbox / c["file"]).read_bytes())
    (d / f"{name}.manifest.json").write_text(json.dumps(man))
    return tmp / "inbox", d


def test_receiver_roundtrip_and_name_refusal(tmp_path):
    shard, outbox, man = _pack(tmp_path)
    inbox, d = _deliver(tmp_path, outbox, man)
    for bad in ("..", ".", "../inbox", "a/b", "-x"):
        with pytest.raises(st.UnsafeStagingPath):
            st.receive_finish(inbox, bad)
        with pytest.raises(st.UnsafeStagingPath):
            st.receive_status(inbox, bad)
    r = st.receive_finish(inbox, "s1-rgb")
    assert r["ok"] and (d / "extracted" / "s1-rgb" / "f.txt").read_text() == "data"


def test_receiver_hostile_manifest_chunk_refused(tmp_path):
    victim = tmp_path / "victim.txt"; victim.write_text("keep")
    shard, outbox, man = _pack(tmp_path)
    inbox, d = _deliver(tmp_path, outbox, man)
    man2 = dict(man); man2["chunks"] = [dict(man["chunks"][0], file="../../victim.txt")]
    (d / "s1-rgb.manifest.json").write_text(json.dumps(man2))
    with pytest.raises(st.UnsafeStagingPath):
        st.receive_finish(inbox, "s1-rgb")
    assert victim.read_text() == "keep"


def test_receiver_extracted_symlink_refused(tmp_path):
    victim = tmp_path / "victim"; victim.mkdir(); (victim / "raw").write_text("keep")
    shard, outbox, man = _pack(tmp_path)
    inbox, d = _deliver(tmp_path, outbox, man)
    (d / "extracted").symlink_to(victim, target_is_directory=True)
    with pytest.raises(st.UnsafeStagingPath):
        st.receive_finish(inbox, "s1-rgb")
    assert (victim / "raw").read_text() == "keep"


def test_push_quotes_remote_arguments(tmp_path, monkeypatch):
    shard, outbox, man = _pack(tmp_path)
    seen = []

    class R:
        def __init__(self, out=""): self.returncode, self.stdout, self.stderr = 0, out, ""

    def fake_run(argv, **kw):
        seen.append(argv)
        if argv[0] == "ssh" and "receive-status" in argv[-1]:
            return R(json.dumps({"have": {}, "receipt": None}))
        if argv[0] == "ssh" and "sha256sum" in argv[-1]:
            return R(man["chunks"][0]["sha256"])
        if argv[0] == "ssh" and "receive-finish" in argv[-1]:
            return R(json.dumps({"ok": True, "tar_sha256": man["tar_sha256"]}))
        return R()
    monkeypatch.setattr(st.subprocess, "run", fake_run)
    tool = "~/Dhruv/wt/dataset-lerobot/tools/datasets/stage.py"
    out = st.push(outbox, "s1-rgb", "spark", "~/Dhruv/data/lerobot_inbox", "python3", tool)
    assert out["status"] == "received"
    ssh = [a for a in seen if a[0] == "ssh"]
    assert all(a[:4] == ["ssh", "-o", "BatchMode=yes", "--"] and a[4] == "spark" for a in ssh)
    first = ssh[0][-1]
    assert '"$HOME"/Dhruv/data/lerobot_inbox/s1-rgb' in first
    toks = shlex.split(first.replace('"$HOME"', "HOME"))
    assert toks[:4] == ["mkdir", "-p", "--", "HOME/Dhruv/data/lerobot_inbox/s1-rgb"] and toks[4] == "&&"
    assert toks[-4:] == ["--inbox", "HOME/Dhruv/data/lerobot_inbox", "--name", "s1-rgb"]
    for cmd in (a[-1] for a in ssh):
        for tok in shlex.split(cmd.replace('"$HOME"', "HOME"), posix=True):
            assert "$(" not in tok and "`" not in tok


@pytest.mark.parametrize("kw", [{"name": "../x"}, {"name": "a;rm -rf ~"}, {"host": "-oProxyCommand=touch /tmp/p"},
                                {"host": "spark;id"}, {"inbox": "~/a b"}, {"inbox": "~/x;rm -rf ~"}, {"inbox": "~/../etc"},
                                {"remote_tool": "stage.py;id"}, {"remote_py": "$(id)"}])
def test_push_rejects_unsafe_arguments(tmp_path, monkeypatch, kw):
    shard, outbox, man = _pack(tmp_path)
    monkeypatch.setattr(st.subprocess, "run", lambda *a, **k: pytest.fail("no subprocess may run"))
    args = {"name": "s1-rgb", "host": "spark", "inbox": "~/Dhruv/data/lerobot_inbox", "remote_py": "python3", "remote_tool": "~/t/stage.py"}
    args.update(kw)
    with pytest.raises((st.UnsafeStagingPath, FileNotFoundError)):
        st.push(outbox, args["name"], args["host"], args["inbox"], args["remote_py"], args["remote_tool"])


def test_cli_traversal_exits_nonzero_without_converted(tmp_path):
    victim = tmp_path / "victim_raw_recordings"; victim.mkdir(); (victim / "episode_meta.json").write_text("irreplaceable")
    staging = tmp_path / "stage_area"; (staging / "shards" / "rgb").mkdir(parents=True)
    ep = _raw_episode(tmp_path / "e_raw")
    for shard in ("../../../victim_raw_recordings", ".."):
        p = subprocess.run([sys.executable, str(REPO / "tools" / "datasets" / "stage.py"), "convert", "--staging", str(staging),
                            "--shard", shard, "--variants", "rgb", str(ep)], capture_output=True, text=True, timeout=120, cwd=str(REPO))
        assert p.returncode == 2, p.stderr[-800:]
        assert "converted" not in p.stdout and json.loads(p.stdout)["status"] == "refused"
    assert (victim / "episode_meta.json").read_text() == "irreplaceable"
    for cmd in ("pack", "prune"):
        p = subprocess.run([sys.executable, str(REPO / "tools" / "datasets" / "stage.py"), cmd, "--staging", str(staging),
                            "--shard", "..", "--variant", "rgb"], capture_output=True, text=True, timeout=120, cwd=str(REPO))
        assert p.returncode == 2 and json.loads(p.stdout)["status"] == "refused"
    p = subprocess.run([sys.executable, str(REPO / "tools" / "datasets" / "stage.py"), "receive-finish", "--inbox", str(tmp_path),
                        "--name", ".."], capture_output=True, text=True, timeout=120, cwd=str(REPO))
    assert p.returncode == 2 and json.loads(p.stdout)["status"] == "refused"
