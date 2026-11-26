"""Assemble the pinned cafe-trial worktree from a run spec (no merge, no branch): a detached worktree at core_commit plus each
overlay path checked out from its pinned commit, then every overlay verified byte-identical to its commit. Writes
<dest>/.overlay.json (core, overlays, verified). Refuses an existing destination and overlapping overlay paths.

    python tools/e2e/cafe_assemble.py --repo <git repo> --spec <run_spec.json> --dest <new dir>
"""
from __future__ import annotations
import argparse, json, subprocess, sys, time
from pathlib import Path


def git(repo, *a):
    r = subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"git {' '.join(a)} failed: {r.stderr.strip()[-600:]}")
    return r.stdout.strip()


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); ap.add_argument("--spec", required=True); ap.add_argument("--dest", required=True)
    a = ap.parse_args(argv)
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8-sig"))
    dest = Path(a.dest)
    if dest.exists():
        raise SystemExit(f"{dest} exists; use a fresh directory")
    core, ovs = spec["core_commit"], spec.get("overlays") or []
    paths = [o["path"].rstrip("/") for o in ovs]
    clash = [(p, q) for i, p in enumerate(paths) for q in paths[i + 1:] if p == q or p.startswith(q + "/") or q.startswith(p + "/")]
    if clash:
        raise SystemExit(f"overlapping overlay paths: {clash}")
    for c in [core] + [o["commit"] for o in ovs]:
        git(a.repo, "cat-file", "-e", c + "^{commit}")
    git(a.repo, "worktree", "add", "--detach", str(dest), core)
    rec = []
    for o in ovs:
        git(dest, "checkout", o["commit"], "--", o["path"])
        # every file of the overlay commit present and byte-identical (modified / deleted / type-changed = not identical);
        # files the core has under the same path but the overlay commit lacks stay and are listed
        same = subprocess.run(["git", "-C", str(dest), "diff", "--quiet", "--diff-filter=MDT", o["commit"], "--", o["path"]]).returncode == 0
        extra = [x for x in git(dest, "diff", "--name-only", "--diff-filter=A", o["commit"], "--", o["path"]).splitlines() if x]
        rec.append({**o, "verified_identical": same, "core_files_kept": extra})
    out = {"core": git(dest, "rev-parse", "HEAD"), "overlays": rec, "trial_profile": spec.get("trial_profile"),
           "assembledAt": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "verified": all(r["verified_identical"] for r in rec) and git(dest, "rev-parse", "HEAD") == core}
    (dest / ".overlay.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0 if out["verified"] else 3


if __name__ == "__main__":
    sys.exit(main())
