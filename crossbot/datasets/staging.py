"""Bounded-staging conversion and resumable, checksummed chunk transfer for LeRobot shards.

Flow (laptop, where the raw recordings are made):
  convert : raw crossbot-episode/v1 episodes (hash-verified against their manifests) -> LeRobot shard per batch,
            refusing to start a batch that would push the staging directory over its byte budget
  pack    : shard -> tar split into fixed-size chunks + JSON manifest (per-chunk and whole-tar SHA-256, source hashes)
  push    : upload only chunks the receiver does not already hold with the right hash (resumable), then ask the
            receiver to reassemble, verify the whole-tar hash and extract; a receipt is written on both sides
  prune   : delete a STAGED shard/chunks only after a verified receipt. Raw recordings are never deleted by this tool:
            every name is a validated token and every delete/replace is resolve-and-contain checked (UnsafeStagingPath).
Receiver side (Spark): `receive-status` / `receive-finish` use only the standard library.
"""
from __future__ import annotations
import hashlib, json, os, re, shlex, shutil, subprocess, tarfile, time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

CHUNK_MB_DEFAULT = 64
LEDGER = "ledger.jsonl"

# ------------------------------------------------------------------------------------------- path safety (B1)
# Every name that becomes a path component (shard, variant, transfer name, chunk file) must be a plain token, and every
# path is resolved (symlinks followed) and checked to lie strictly inside its staging/inbox base immediately before it
# is deleted, replaced or moved. Raw recordings outside those bases can therefore never be touched by this tool.
_TOKEN = re.compile(r"[A-Za-z0-9._-]{1,128}")
_REMOTE_PATH = re.compile(r"[A-Za-z0-9._/~+-]{1,512}")
_HOST = re.compile(r"[A-Za-z0-9._@-]{1,253}")


class UnsafeStagingPath(ValueError):
    """A shard/variant/name/path that could address anything outside the staging or inbox base."""


def safe_token(value, kind: str = "name") -> str:
    """[A-Za-z0-9._-]+ only; never '', '.', '..' or a leading '-' (option injection)."""
    v = value if isinstance(value, str) else ""
    if not _TOKEN.fullmatch(v) or v in (".", "..") or v.startswith("-"):
        raise UnsafeStagingPath(f"unsafe {kind} {value!r}: allowed [A-Za-z0-9._-]+, not '.', '..', empty or leading '-'")
    return v


def contained(path, base) -> Path:
    """Resolve `path` (following symlinks) and require it to be strictly inside resolved `base`; returns the resolved
    path. Call immediately before rmtree/unlink/replace so a symlink planted earlier cannot redirect the operation."""
    b = Path(base).resolve(); p = Path(path).resolve()
    if p == b or not p.is_relative_to(b):
        raise UnsafeStagingPath(f"{path} resolves to {p}, outside {b}")
    return p


def _rmtree_contained(path, base):
    p = Path(path)
    if p.is_symlink():
        raise UnsafeStagingPath(f"refusing to delete through symlink {p}")
    contained(p, base); shutil.rmtree(p)


def _unlink_contained(path, base):
    p = Path(path)
    if p.is_symlink():
        raise UnsafeStagingPath(f"refusing to delete through symlink {p}")
    contained(p, base); p.unlink()


def _chunk_name(name: str, file: str) -> str:
    if not re.fullmatch(re.escape(name) + r"\.tar\.part\d{5}", file or ""):
        raise UnsafeStagingPath(f"unexpected chunk file name {file!r} for {name!r}")
    return file


def remote_path_arg(p: str) -> str:
    """Shell-quoted remote path; a leading ~ is expanded remotely via "$HOME" (quoting ~ would disable expansion)."""
    if not _REMOTE_PATH.fullmatch(p or "") or ".." in Path(p).parts:
        raise UnsafeStagingPath(f"unsafe remote path {p!r}")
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
    staging.mkdir(parents=True, exist_ok=True)
    with open(staging / LEDGER, "a") as f:
        f.write(json.dumps({**rec, "t": time.time()}) + "\n")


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
    roots = {v: shards_base / v / shard_id for v in variants}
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
        root = roots[v]
        if root.exists() or root.is_symlink():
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
    shard_root, outbox = Path(shard_root), Path(outbox); outbox.mkdir(parents=True, exist_ok=True)
    tar_path = outbox / f"{name}.tar"
    with tarfile.open(tar_path, "w") as tf:
        tf.add(shard_root, arcname=name)
    tar_sha = sha256_file(tar_path); size = tar_path.stat().st_size
    chunks, csize = [], chunk_mb << 20
    with open(tar_path, "rb") as f:
        i = 0
        while True:
            buf = f.read(csize)
            if not buf:
                break
            cp = outbox / f"{name}.tar.part{i:05d}"
            cp.write_bytes(buf)
            chunks.append({"file": cp.name, "bytes": len(buf), "sha256": hashlib.sha256(buf).hexdigest()})
            i += 1
    _unlink_contained(tar_path, outbox)
    man = {"name": name, "tar_bytes": size, "tar_sha256": tar_sha, "chunk_mb": chunk_mb, "chunks": chunks,
           "shard_files_sha256": {str(p.relative_to(shard_root)).replace("\\", "/"): sha256_file(p) for p in sorted(shard_root.rglob("*")) if p.is_file()}}
    (outbox / f"{name}.manifest.json").write_text(json.dumps(man, indent=1))
    return man


# ------------------------------------------------------------------------------------------- receiver (stdlib only)
def receive_status(inbox, name) -> Dict:
    safe_token(name, "name"); d = Path(inbox) / name; contained(d, inbox)
    have = {}
    if d.exists():
        for p in d.glob(f"{name}.tar.part*"):
            if not p.name.endswith(".partial"):
                have[p.name] = sha256_file(p)
    return {"name": name, "have": have, "receipt": json.loads((d / "receipt.json").read_text()) if (d / "receipt.json").exists() else None}


def receive_finish(inbox, name) -> Dict:
    safe_token(name, "name"); d = Path(inbox) / name; contained(d, inbox)
    man = json.loads((d / f"{name}.manifest.json").read_text())
    res = {"name": name, "ok": False, "chunks": len(man["chunks"])}
    for c in man["chunks"]:                                  # manifest comes from the sender: validate before any I/O
        _chunk_name(name, c.get("file"))
    for c in man["chunks"]:
        p = d / c["file"]
        if not p.exists() or sha256_file(p) != c["sha256"]:
            res["error"] = f"chunk {c['file']} missing or bad"; return res
    tar_path = d / f"{name}.tar"
    with open(tar_path, "wb") as out:
        for c in man["chunks"]:
            with open(d / c["file"], "rb") as f:
                shutil.copyfileobj(f, out)
    if sha256_file(tar_path) != man["tar_sha256"]:
        _unlink_contained(tar_path, d); res["error"] = "tar sha256 mismatch"; return res
    dest = d / "extracted"
    if dest.exists() or dest.is_symlink():
        _rmtree_contained(dest, d)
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
    (d / "receipt.json").write_text(json.dumps(res, indent=1))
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
    (outbox / f"{name}.push.json").write_text(json.dumps(out, indent=1))
    return out


def prune_staged(outbox, staging, name, shard_root) -> Dict:
    """Delete staged chunks and the staged shard ONLY when a verified receipt for this exact tar hash exists locally."""
    safe_token(name, "name")
    outbox = Path(outbox); pj = outbox / f"{name}.push.json"
    shards_base = Path(staging) / "shards"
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
    if Path(shard_root).exists() or Path(shard_root).is_symlink():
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
