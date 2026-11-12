"""Mutation check for crossbot/datagen/spawn_height.py: each mutant re-creates a known spawn-height mistake (origin or
scale ignored, visual meshes as colliders, transforms/offsets dropped, AABB or fixed lift instead of colliders, ...);
tests/test_spawn_height.py must fail on every one. Runs in a throwaway detached worktree; the source tree is untouched.

    python tools/datagen/mutants_spawn_height.py --out docs/assets/cup_spawn_height/mutants_v1.json
"""
import argparse, json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
F = "crossbot/datagen/spawn_height.py"
MUTANTS = {
    "M01_frame_base_z_ignored": ("    base_z = origin_z + frame_base_z\n", "    base_z = origin_z\n"),
    "M02_extra_scale_ignored": ("(R @ (float(scale) * s.points).T).T", "(R @ s.points.T).T"),
    "M03_visual_meshes_as_colliders": ("        if not p.HasAPI(UsdPhysics.CollisionAPI):\n            continue", "        if not p.HasAPI(UsdPhysics.CollisionAPI) and not p.IsA(UsdGeom.Mesh):\n            continue"),
    "M04_support_top_at_centre_only": ("            t = column_top(sh.points, C, xy)", "            t = hull_top_at(sh.points, xy)"),
    "M05_no_clearance": ("    origin_z = req_origin + clearance\n", "    origin_z = req_origin\n"),
    "M06_fixed_plus_5mm": ("    origin_z = req_origin + clearance\n", "    origin_z = nominal_origin + 0.005\n"),
    "M07_global_aabb_top": ("    req_origin = max(supports.values())\n", "    req_origin = max(float(s.points[:, 2].max()) for s in scene_shapes) - obj_min_z\n"),
    "M08_object_yaw_ignored": ("    R = quat_wxyz_matrix(quat_wxyz) if quat_wxyz is not None else yaw_matrix(yaw_deg)", "    R = np.eye(3)"),
    "M09_world_transform_ignored": ("        W = np.hstack([P, np.ones((len(P), 1))]) @ M", "        W = np.hstack([P, np.ones((len(P), 1))])"),
    "M10_flatness_unchecked": ("    if spread > flat_tol:", "    if False:"),
    "M11_final_overlap_unchecked": ("            if overlaps(sh.points, C + o):\n                hits.append(sh.name); break", "            if False:\n                hits.append(sh.name); break"),
    "M12_table_offset_not_removed": ("            W = W - np.asarray(translate, float).reshape(1, 3)", "            W = W"),
    "M13_support_rest_offset_ignored": ("    pair_rest = max(obj_rest + rest(by[n].rest_offset) for n in active)", "    pair_rest = obj_rest"),
    "M14_hook_moves_xy": ('        tgt["pos"] = [float(tgt["pos"][0]), float(tgt["pos"][1]), float(rec["spawn_base_z"])]', '        tgt["pos"] = [float(tgt["pos"][0]) + 0.001, float(tgt["pos"][1]), float(rec["spawn_base_z"])]'),
    "M15_disabled_colliders_included": ('        if en and en.IsValid() and en.Get() is False:\n            continue', '        if False:\n            continue'),
    "M16_overhang_allowed": ('    if unsupported and not allow_overhang:', '    if False:'),
    "M17_inclined_never_rejected": ('        if inclined_policy != "highest_point":', '        if False:'),
    "M18_non_support_lifted_onto": ("    supports = {n: t for n, t in req.items() if t <= gate}", "    supports = dict(req)"),
}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    tmp = Path(tempfile.mkdtemp(prefix="shmut_")); wt = tmp / "wt"
    subprocess.run(["git", "-C", str(ROOT), "worktree", "add", "-q", "--detach", str(wt), head], check=True)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "AMENT_PREFIX_PATH", "CROSSBOT_NEO4J_TEST_ENV")}
    res = {}
    try:
        orig = (wt / F).read_text()
        base = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_spawn_height.py"], cwd=wt, env=env, capture_output=True, text=True)
        res["_baseline"] = {"rc": base.returncode, "tail": base.stdout.strip().splitlines()[-1:]}
        for name, (old, new) in MUTANTS.items():
            if orig.count(old) != 1:
                res[name] = {"error": f"anchor found {orig.count(old)}x"}; continue
            (wt / F).write_text(orig.replace(old, new))
            t0 = time.time()
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_spawn_height.py"], cwd=wt, env=env, capture_output=True, text=True)
            failed = [l.split(" ")[1] for l in r.stdout.splitlines() if l.startswith("FAILED ")]
            res[name] = {"killed": r.returncode != 0, "rc": r.returncode, "first_failure": failed[:1], "s": round(time.time() - t0, 1)}
            print(name, res[name], flush=True)
        (wt / F).write_text(orig)
    finally:
        subprocess.run(["git", "-C", str(ROOT), "worktree", "remove", "--force", str(wt)]); shutil.rmtree(tmp, ignore_errors=True)
    killed = sum(1 for k, v in res.items() if not k.startswith("_") and v.get("killed"))
    out = {"tool": "tools/datagen/mutants_spawn_height.py", "repo_head": head, "target": F, "tests": "tests/test_spawn_height.py",
           "note": "real-asset tests skip in the detached worktree (gitignored D00154 asset); kills here come from synthetic/pxr/call-path tests",
           "killed": killed, "total": len(MUTANTS), "results": res}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(out, indent=1))
    print("killed", killed, "/", len(MUTANTS))


if __name__ == "__main__":
    main()
