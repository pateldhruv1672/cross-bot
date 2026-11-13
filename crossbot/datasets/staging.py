"""Bounded-staging conversion and resumable, checksummed chunk transfer for LeRobot shards.

Flow (laptop, where the raw recordings are made):
  convert : raw crossbot-episode/v1 episodes (hash-verified against their manifests) -> LeRobot shard per batch,
            refusing to start a batch that would push the staging directory over its byte budget
  pack    : shard -> tar split into fixed-size chunks + JSON manifest (per-chunk and whole-tar SHA-256, source hashes)
  push    : upload only chunks the receiver does not already hold with the right hash (resumable), then ask the
            receiver to reassemble, verify the whole-tar hash and extract; a receipt is written on both sides
  prune   : delete a STAGED shard/chunks only after a verified receipt. Raw recordings are never deleted by this tool:
            every name is a validated token (R1), every staged path is exactly <base>/<token>... with no symlink/junction in
            its chain (R1, R3), files are created without following links (R2), and every delete is resolve-and-contain
            checked (UnsafeStagingPath).
Receiver side (Spark): `receive-status` / `receive-finish` use only the standard library.
"""
from __future__ import annotations
import hashlib, json, os, re, shlex, shutil, subprocess, tarfile, time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

CHUNK_MB_DEFAULT = 64
LEDGER = "ledger.jsonl"

# ------------------------------------------------------------------------------------------- path safety (B1 + R1-R4)
# Every name that becomes a path component (shard, variant, transfer name, chunk file) must be a plain token that means
# the same thing on Linux and Windows (R1). Every staged path must be EXACTLY <base>/<token>[/<token>] after resolution,
# with its basename preserved (R1), and neither the base, its ancestors nor the path may be a symlink/junction before
# anything is deleted, replaced or written (R3). Files are created with O_CREAT|O_EXCL (+ O_NOFOLLOW where the OS has it)
# after removing a regular file, so a pre-planted symlink is refused instead of followed (R2). Remote paths may not start
# with '-' and only '~' or '~/...' are accepted as home forms (R4). Raw recordings are therefore never touched.
_TOKEN = re.compile(r"[A-Za-z0-9._-]{1,128}")
_REMOTE_PATH = re.compile(r"[A-Za-z0-9._/~+-]{1,512}")
_HOST = re.compile(r"[A-Za-z0-9._@-]{1,253}")
# Win32 reserved device names; Windows maps them (case-insensitively, with any extension, e.g. "nul.txt", "Com1.tar")
# to devices in every directory. COM0/LPT0 and the superscript digits are reserved on current Windows too (the latter
# cannot pass _TOKEN anyway).
WINDOWS_RESERVED = frozenset({"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", "CLOCK$"}
                             | {f"COM{i}" for i in range(10)} | {f"LPT{i}" for i in range(10)})
_REPARSE_POINT = 0x400   # stat.FILE_ATTRIBUTE_REPARSE_POINT (symlinks and junctions on Windows)


class UnsafeStagingPath(ValueError):
    """A shard/variant/name/path that could address anything outside, or anything other than, its staging/inbox slot."""


def safe_token(value, kind: str = "name") -> str:
    """[A-Za-z0-9._-]{1,128}; never empty, '.', '..' or any all-dot name; no leading '-' (option injection); no trailing
    '.' (Windows strips it, so 'a.' would alias 'a' and '...' the parent); no Windows device name with any extension or
    case ('CON', 'nul.txt', 'Com1.tar')."""
    v = value if isinstance(value, str) else ""
    why = None
    if not _TOKEN.fullmatch(v):
        why = "allowed [A-Za-z0-9._-]{1,128}"
    elif v.startswith("-"):
        why = "leading '-'"
    elif set(v) == {"."}:
        why = "dot-only name"
    elif v.endswith((".", " ")):
        why = "trailing '.' or space (Windows strips it and aliases another name)"
    elif v.split(".", 1)[0].rstrip(" ").upper() in WINDOWS_RESERVED:
        why = "Windows reserved device name"
    if why:
        raise UnsafeStagingPath(f"unsafe {kind} {value!r}: {why}")
    return v


def is_link(p) -> bool:
    """Symlink, or on Windows any reparse point (symlink or junction). Missing paths are not links."""
    try:
        st = os.lstat(p)
    except (FileNotFoundError, NotADirectoryError):
        return False
    import stat as _stat
    return _stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & _REPARSE_POINT)


def no_links(path) -> Path:
    """R3: refuse if `path` or any of its existing ancestors (absolute, not resolved) is a symlink or junction."""
    p = Path(os.path.abspath(path))
    for q in [p, *p.parents]:
        if is_link(q):
            raise UnsafeStagingPath(f"{q} is a symlink/junction (in the chain of {p}); use a real directory")
    return p


def contained(path, base) -> Path:
    """Resolve `path` (following symlinks) and require it to be strictly inside resolved `base`; returns the resolved
    path. Call immediately before rmtree/unlink/replace so a symlink planted earlier cannot redirect the operation."""
    b = Path(base).resolve(); p = Path(path).resolve()
    if p == b or not p.is_relative_to(b):
        raise UnsafeStagingPath(f"{path} resolves to {p}, outside {b}")
    return p


def exact_path(base, *tokens, kinds=None) -> Path:
    """<base>/<t1>/.../<tn> with every token validated, no link anywhere in the chain, and the resolved path exactly
    resolved(base)/t1/.../tn: same depth and the same basenames (R1: catches '...', trailing dots, case aliases)."""
    b = no_links(base); p = b
    for i, t in enumerate(tokens):
        safe_token(t, (kinds or [])[i] if kinds and i < len(kinds) else "name")
        p = p / t
    no_links(p)
    rb, rp = b.resolve(), p.resolve()
    want = rb.joinpath(*tokens)
    if rp != want or rp.name != tokens[-1] or len(rp.parts) != len(rb.parts) + len(tokens):
        raise UnsafeStagingPath(f"{p} resolves to {rp}, not exactly {want}")
    return p


def _rmtree_contained(path, base):
    p = Path(path)
    no_links(base); no_links(p)                      # R3 + no deletion through a symlinked/junctioned target
    contained(p, base); shutil.rmtree(p)


def _unlink_contained(path, base):
    p = Path(path)
    no_links(base); no_links(p)
    contained(p, base); p.unlink()


_CREATE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)


def safe_create(path, base):
    """R2: binary file object for a NEW file at `path` inside `base`. A pre-existing regular file is removed first; a
    pre-existing symlink/junction (or one planted between removal and creation) is refused, never followed."""
    p = Path(path)
    no_links(base); no_links(p.parent)
    if os.path.lexists(p):
        if is_link(p):
            raise UnsafeStagingPath(f"refusing to write through pre-planted symlink {p}")
        contained(p, base); p.unlink()
    contained(p, base)
    try:
        fd = os.open(p, _CREATE_FLAGS, 0o644)
    except FileExistsError as e:                      # something re-appeared at p (e.g. a planted symlink): refuse
        raise UnsafeStagingPath(f"{p} re-appeared before creation: {e}") from e
    return os.fdopen(fd, "wb")


def safe_append_text(path, base, text: str):
    """R2 for the ledger: append without following a symlink (O_NOFOLLOW on POSIX; lstat check on Windows)."""
    p = Path(path)
    no_links(base); no_links(p.parent)
    if is_link(p):
        raise UnsafeStagingPath(f"refusing to append through symlink {p}")
    contained(p, base)
    fd = os.open(p, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0), 0o644)
    with os.fdopen(fd, "ab") as f:
        f.write(text.encode())


def _chunk_name(name: str, file: str) -> str:
    if not re.fullmatch(re.escape(name) + r"\.tar\.part\d{5}", file or ""):
        raise UnsafeStagingPath(f"unexpected chunk file name {file!r} for {name!r}")
    return file


def remote_path_arg(p: str) -> str:
    """Shell-quoted remote path. R4: no leading '-', no '..', and the only home forms are '~' and '~/...' (scp expands
    '~user' but the quoted ssh form would not, so it is refused for both). A leading ~ becomes "$HOME"."""
    if not _REMOTE_PATH.fullmatch(p or "") or ".." in Path(p).parts or p.startswith("-"):
        raise UnsafeStagingPath(f"unsafe remote path {p!r}")
    if "~" in p and not (p == "~" or (p.startswith("~/") and "~" not in p[2:])):
        raise UnsafeStagingPath(f"unsupported home form in remote path {p!r}: only '~' or '~/...'")
    if p == "~":
        return '"$HOME"'
    if p.startswith("~/"):
        return '"$HOME"/' + shlex.quote(p[2:])
    return shlex.quote(p)


def sha256_file(p, bufsize=1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(bufsize), b""):
            h.update(blk)
    return h.hexdigest()


def dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file()) if Path(p).exists() else 0


def verify_raw_episode(ep_dir) -> Dict:
    """Every file of a raw episode against manifest.json (size + SHA-256). Read-only."""
    d = Path(ep_dir); man = json.loads((d / "manifest.json").read_text())
    bad, missing = [], []
    for rel, info in man["files"].items():
        p = d / rel
        if not p.exists():
            missing.append(rel); continue
        if p.stat().st_size != info["bytes"] or sha256_file(p) != info["sha256"]:
            bad.append(rel)
    return {"episode": d.name, "ok": not bad and not missing, "files": len(man["files"]), "bad": bad, "missing": missing,
            "raw_bytes": man.get("total_bytes"), "manifest_sha256": sha256_file(d / "manifest.json")}


def _ledger(staging: Path) -> List[Dict]:
    p = staging / LEDGER
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def _append(staging: Path, rec: Dict):
    no_links(staging); staging.mkdir(parents=True, exist_ok=True)
    safe_append_text(staging / LEDGER, staging, json.dumps({**rec, "t": time.time()}) + "\n")


def convert_batch(episodes: List[str], staging, shard_id: str, variants=("rgb", "rgbd"), budget_bytes: int = 50 << 30,
                  est_bytes_per_raw_byte: float = 0.6, diagnostic: bool = True, repo_ids: Optional[Dict[str, str]] = None,
                  validate=None, repo_dir=None) -> Dict:
    """Convert one batch into one shard per variant. Refuses (status 'staging_full') if the staging dir plus the
    estimated output would exceed budget_bytes; the estimate defaults to 0.6 x raw bytes for rgb+rgbd (measured xArm:
    RGB-D 0.52 + RGB 0.01 of raw)."""
    from .lerobot_export import export
    staging = Path(staging)
    safe_token(shard_id, "shard"); [safe_token(v, "variant") for v in variants]
    shards_base = staging / "shards"
    # exact <staging>/shards/<variant>/<shard>, no link in the chain (R1, R3), checked before any work
    roots = {v: exact_path(staging, "shards", v, shard_id, kinds=["dir", "variant", "shard"]) for v in variants}
    for v, root in roots.items():
        contained(root, shards_base)                       # before any work: refuse traversal and symlink escapes
        for e in episodes:                                  # a raw episode can never sit inside a shard that may be replaced
            if Path(e).resolve().is_relative_to(root.resolve()):
                raise UnsafeStagingPath(f"raw episode {e} lies inside staging shard {root}")
    used = dir_bytes(staging)
    vers = [verify_raw_episode(e) for e in episodes]
    raw = sum(v["raw_bytes"] or 0 for v in vers)
    est = int(raw * est_bytes_per_raw_byte)
    if used + est > budget_bytes:
        return {"status": "staging_full", "shard": shard_id, "staging_bytes": used, "estimate_bytes": est, "budget_bytes": budget_bytes}
    if not all(v["ok"] for v in vers):
        _append(staging, {"event": "raw_verify_failed", "shard": shard_id, "details": [v for v in vers if not v["ok"]]})
        return {"status": "raw_verify_failed", "shard": shard_id, "details": [v for v in vers if not v["ok"]]}
    out = {"status": "converted", "shard": shard_id, "raw_bytes": raw, "variants": {}, "raw_verify": vers}
    for v in variants:
        root = exact_path(staging, "shards", v, shard_id, kinds=["dir", "variant", "shard"])   # re-checked right before use
        if os.path.lexists(root):
            _rmtree_contained(root, shards_base)   # only our own partial staging output, re-checked right before deletion
        t0 = time.time()
        info = export(episodes, root, (repo_ids or {}).get(v, f"local/{v}"), v, diagnostic=diagnostic, validate=validate, repo_dir=repo_dir)
        out["variants"][v] = {"root": str(root), "bytes": dir_bytes(root), "seconds": round(time.time() - t0, 2),
                              "frames": sum(e["frames"] for e in info["episodes"])}
    out["staging_bytes_after"] = dir_bytes(staging)
    _append(staging, {"event": "converted", **{k: out[k] for k in ("shard", "raw_bytes", "variants", "staging_bytes_after")},
                      "episodes": [{"episode": x["episode"], "manifest_sha256": x["manifest_sha256"]} for x in vers]})
    return out


def pack_shard(shard_root, outbox, name: str, chunk_mb: int = CHUNK_MB_DEFAULT) -> Dict:
    """Tar (no extra compression: AV1 video and zstd parquet are already compressed) and split into chunks."""
    safe_token(name, "name")
    shard_root, outbox = Path(shard_root), Path(outbox)
    no_links(outbox); outbox.mkdir(parents=True, exist_ok=True)
    tar_path = exact_path(outbox, f"{name}.tar")
    with safe_create(tar_path, outbox) as fo, tarfile.open(fileobj=fo, mode="w") as tf:   # R2: never through a planted link
        tf.add(shard_root, arcname=name)
    tar_sha = sha256_file(tar_path); size = tar_path.stat().st_size
    chunks, csize = [], chunk_mb << 20
    with open(tar_path, "rb") as f:
        i = 0
        while True:
            buf = f.read(csize)
            if not buf:
                break
            cp = exact_path(outbox, f"{name}.tar.part{i:05d}")
            with safe_create(cp, outbox) as fo:
                fo.write(buf)
            chunks.append({"file": cp.name, "bytes": len(buf), "sha256": hashlib.sha256(buf).hexdigest()})
            i += 1
    _unlink_contained(tar_path, outbox)
    man = {"name": name, "tar_bytes": size, "tar_sha256": tar_sha, "chunk_mb": chunk_mb, "chunks": chunks,
           "shard_files_sha256": {str(p.relative_to(shard_root)).replace("\\", "/"): sha256_file(p) for p in sorted(shard_root.rglob("*")) if p.is_file()}}
    with safe_create(exact_path(outbox, f"{name}.manifest.json"), outbox) as fo:
        fo.write(json.dumps(man, indent=1).encode())
    return man


# ------------------------------------------------------------------------------------------- receiver (stdlib only)
def receive_status(inbox, name) -> Dict:
    d = exact_path(inbox, name); contained(d, inbox)
    have = {}
    if d.exists():
        for p in d.glob(f"{name}.tar.part*"):
            if not p.name.endswith(".partial"):
                have[p.name] = sha256_file(p)
    return {"name": name, "have": have, "receipt": json.loads((d / "receipt.json").read_text()) if (d / "receipt.json").exists() else None}


def receive_finish(inbox, name) -> Dict:
    d = exact_path(inbox, name); contained(d, inbox)
    man = json.loads((d / f"{name}.manifest.json").read_text())
    res = {"name": name, "ok": False, "chunks": len(man["chunks"])}
    for c in man["chunks"]:                                  # manifest comes from the sender: validate before any I/O
        _chunk_name(name, c.get("file"))
    for c in man["chunks"]:
        p = d / c["file"]
        if not p.exists() or sha256_file(p) != c["sha256"]:
            res["error"] = f"chunk {c['file']} missing or bad"; return res
    tar_path = exact_path(d, f"{name}.tar")
    with safe_create(tar_path, d) as out:                    # R2: a planted inbox/<name>/<name>.tar link is refused
        for c in man["chunks"]:
            with open(d / c["file"], "rb") as f:
                shutil.copyfileobj(f, out)
    if sha256_file(tar_path) != man["tar_sha256"]:
        _unlink_contained(tar_path, d); res["error"] = "tar sha256 mismatch"; return res
    dest = exact_path(d, "extracted")
    if os.path.lexists(dest):
        _rmtree_contained(dest, d)
    dest.mkdir()
    with tarfile.open(tar_path) as tf:
        tf.extractall(dest, filter="data") if hasattr(tarfile, "data_filter") else tf.extractall(dest)
    root = dest / name
    def _ok(rel, h):
        try:
            q = contained(root / rel, root)
        except UnsafeStagingPath:
            return False
        return q.exists() and sha256_file(q) == h
    bad = [rel for rel, h in man["shard_files_sha256"].items() if not _ok(rel, h)]
    if bad:
        res["error"] = f"{len(bad)} extracted files mismatch"; return res
    _unlink_contained(tar_path, d)
    for c in man["chunks"]:
        _unlink_contained(d / c["file"], d)   # receiver-side transport copies only; the extracted shard is kept
    res.update(ok=True, root=str(root), files=len(man["shard_files_sha256"]), tar_sha256=man["tar_sha256"], at=time.time())
    with safe_create(exact_path(d, "receipt.json"), d) as fo:
        fo.write(json.dumps(res, indent=1).encode())
    return res


# ------------------------------------------------------------------------------------------- sender transport (ssh/scp)
def _ssh(host, cmd, timeout=600):
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "--", host, cmd], capture_output=True, text=True, timeout=timeout)


def _safe_host(host: str) -> str:
    if not _HOST.fullmatch(host or "") or host.startswith("-"):
        raise UnsafeStagingPath(f"unsafe ssh host {host!r}")
    return host


def push(outbox, name, host: str, inbox: str, remote_py: str, remote_tool: str, retries: int = 3) -> Dict:
    """Resumable push of one packed shard. Chunks already present with the right hash are skipped; each chunk is
    written as .partial then renamed, so an interrupted copy is never mistaken for a complete one."""
    safe_token(name, "name"); _safe_host(host)
    outbox = Path(outbox); man = json.loads((outbox / f"{name}.manifest.json").read_text())
    for c in man["chunks"]:
        _chunk_name(name, c.get("file"))
    q_inbox = remote_path_arg(inbox); q_rd = remote_path_arg(f"{inbox.rstrip('/')}/{name}")
    q_py, q_tool, q_name = remote_path_arg(remote_py), remote_path_arg(remote_tool), shlex.quote(name)
    rd = f"{inbox.rstrip('/')}/{name}"                       # scp target: validated characters only (no shell metacharacters)
    r = _ssh(host, f"mkdir -p -- {q_rd} && {q_py} {q_tool} receive-status --inbox {q_inbox} --name {q_name}")
    st = json.loads(r.stdout) if r.returncode == 0 and r.stdout.strip() else {"have": {}, "receipt": None}
    if st.get("receipt") and st["receipt"].get("ok") and st["receipt"].get("tar_sha256") == man["tar_sha256"]:
        return {"name": name, "status": "already_received", "receipt": st["receipt"], "sent_bytes": 0, "seconds": 0}
    t0 = time.time(); sent = skipped = 0
    for c in man["chunks"]:
        if st["have"].get(c["file"]) == c["sha256"]:
            skipped += 1; continue
        for attempt in range(retries):
            p = subprocess.run(["scp", "-q", "-o", "BatchMode=yes", str(outbox / c["file"]), f"{host}:{rd}/{c['file']}.partial"],
                               capture_output=True, text=True, timeout=3600)
            if p.returncode == 0:
                qf = shlex.quote(c["file"])
                v = _ssh(host, f"cd -- {q_rd} && sha256sum -- {qf}.partial | cut -d' ' -f1")
                if v.stdout.strip() == c["sha256"]:
                    _ssh(host, f"cd -- {q_rd} && mv -- {qf}.partial {qf}"); sent += c["bytes"]; break
        else:
            return {"name": name, "status": "chunk_failed", "chunk": c["file"], "sent_bytes": sent, "seconds": round(time.time() - t0, 1)}
    p = subprocess.run(["scp", "-q", "-o", "BatchMode=yes", str(outbox / f"{name}.manifest.json"), f"{host}:{rd}/"], capture_output=True, text=True, timeout=600)
    fin = _ssh(host, f"{q_py} {q_tool} receive-finish --inbox {q_inbox} --name {q_name}", timeout=3600)
    secs = time.time() - t0
    rec = json.loads(fin.stdout) if fin.stdout.strip() else {"ok": False, "error": fin.stderr[-500:]}
    out = {"name": name, "status": "received" if rec.get("ok") else "finish_failed", "receipt": rec, "sent_bytes": sent,
           "skipped_chunks": skipped, "seconds": round(secs, 1), "MBps": round(sent / 1e6 / max(secs, 1e-3), 2)}
    with safe_create(exact_path(outbox, f"{name}.push.json"), outbox) as fo:
        fo.write(json.dumps(out, indent=1).encode())
    return out


def prune_staged(outbox, staging, name, shard_root) -> Dict:
    """Delete staged chunks and the staged shard ONLY when a verified receipt for this exact tar hash exists locally."""
    safe_token(name, "name")
    outbox = Path(outbox); pj = outbox / f"{name}.push.json"
    shards_base = Path(staging) / "shards"
    sr = Path(shard_root)                                   # must be exactly <staging>/shards/<variant>/<shard> (R1, R3)
    shard_root = exact_path(staging, "shards", sr.parent.name, sr.name, kinds=["dir", "variant", "shard"])
    if Path(os.path.abspath(sr)) != Path(os.path.abspath(shard_root)):
        raise UnsafeStagingPath(f"{sr} is not {shard_root}")
    no_links(outbox)
    contained(shard_root, shards_base)                      # refuse before reading anything
    if not pj.exists():
        return {"pruned": False, "reason": "no push record"}
    rec = json.loads(pj.read_text()); man = json.loads((outbox / f"{name}.manifest.json").read_text())
    if not (rec.get("receipt", {}).get("ok") and rec["receipt"].get("tar_sha256") == man["tar_sha256"]):
        return {"pruned": False, "reason": "no verified receipt"}
    freed = 0
    for c in man["chunks"]:
        p = outbox / _chunk_name(name, c.get("file"))
        if p.exists():
            freed += p.stat().st_size; _unlink_contained(p, outbox)
    shard_root = exact_path(staging, "shards", sr.parent.name, sr.name, kinds=["dir", "variant", "shard"])   # re-check
    if os.path.lexists(shard_root):
        freed += dir_bytes(shard_root); _rmtree_contained(shard_root, shards_base)
    _append(Path(staging), {"event": "pruned_staging", "shard": name, "freed_bytes": freed, "tar_sha256": man["tar_sha256"]})
    return {"pruned": True, "freed_bytes": freed}



def merge_shards(roots: List, out_root, repo_id: str) -> Dict:
    """Aggregate verified shards with LeRobot's aggregate_datasets and merge the crossbot sidecars (episode indices
    re-based in shard order; camera conventions must be identical across shards)."""
    from lerobot.datasets.aggregate import aggregate_datasets
    roots = [Path(r) for r in roots]; out_root = Path(out_root)
    cams = [json.loads((r / "meta" / "crossbot_cameras.json").read_text()) for r in roots]
    if any(c != cams[0] for c in cams[1:]):
        raise ValueError("camera conventions differ between shards")
    aggregate_datasets([f"local/shard{i}" for i in range(len(roots))], repo_id, roots=roots, aggr_root=out_root)
    from .lerobot_export import recompress_data_files
    recomp = recompress_data_files(out_root)          # aggregate_datasets rewrites data parquet with snappy
    rows, off, exports = [], 0, []
    for r in roots:
        prov = [json.loads(l) for l in (r / "meta" / "crossbot_episodes.jsonl").read_text().splitlines() if l.strip()]
        for p in prov:
            rows.append({**p, "episode_index": p["episode_index"] + off, "shard_root": str(r), "shard_episode_index": p["episode_index"]})
        off += len(prov)
        exports.append(json.loads((r / "meta" / "crossbot_export.json").read_text()))
    m = out_root / "meta"
    (m / "crossbot_cameras.json").write_text(json.dumps(cams[0], indent=1))
    with open(m / "crossbot_episodes.jsonl", "w") as f:
        for p in rows:
            f.write(json.dumps(p) + "\n")
    (m / "crossbot_export.json").write_text(json.dumps({"merged_from": [str(r) for r in roots], "shard_exports": exports,
                                                       "variant": exports[0]["variant"], "repo_id": repo_id, "episodes": off}, indent=1))
    return {"root": str(out_root), "episodes": off, "bytes": dir_bytes(out_root), "parquet_recompress": recomp}
