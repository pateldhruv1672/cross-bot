#!/usr/bin/env python3
"""Loader QA for an exported dataset with the INSTALLED LeRobot LeRobotDataset.

Checks: metadata (codebase v3.0, fps, features), every frame loads, dtypes/shapes, timestamps == frame_index/fps,
RGB video decodes (PSNR against the source PNG-equivalent arrays), raw/aligned depth round-trips EXACTLY (uint16 mm),
camera geometry and state/action match the source steps, and the crossbot sidecars are complete. Prints JSON.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from crossbot.datasets.lerobot_export import load_episode, profile_for, T_color, K3   # noqa: E402
from crossbot.datasets import policy_inputs as PI                                     # noqa: E402


def dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def _locate(p, roots):
    """Source episode for a provenance row: its recorded source_dir, else a copy under --source-root whose manifest.json
    has the recorded SHA-256 (identity by hash, not by name)."""
    from crossbot.datasets.lerobot_export import sha256_file
    if Path(p["source_dir"]).exists():
        return p["source_dir"]
    for r in roots or []:
        for m in Path(r).glob("**/manifest.json"):
            if len(m.relative_to(r).parts) <= 4 and sha256_file(m) == p.get("manifest_sha256"):
                return str(m.parent)
    raise FileNotFoundError(f"source of {p.get('episode')} not found (manifest {p.get('manifest_sha256', '')[:12]})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--repo-id", required=True)
    ap.add_argument("--rgb-stride", type=int, default=10, help="compare decoded RGB every N frames")
    ap.add_argument("--video-backend", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--source-root", nargs="*", default=[], help="where copies of the raw episodes live (matched by manifest SHA-256)")
    a = ap.parse_args()
    import lerobot, torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, CODEBASE_VERSION
    root = Path(a.root); out = {"root": str(root), "lerobot": getattr(lerobot, "__version__", None), "errors": [], "warnings": []}
    E = out["errors"]
    t0 = time.time()
    kw = {"video_backend": a.video_backend} if a.video_backend else {}
    ds = LeRobotDataset(a.repo_id, root=root, **kw)
    out["load_s"] = round(time.time() - t0, 3)
    # 1) Training-style pass first: a fresh dataset in shuffled DataLoader workers (decoders are created inside the
    #    workers, as in lerobot-train). Iterating in the parent first and then forking workers shares cached video
    #    decoders across processes and corrupts AV1 reads (observed with torchcodec 0.17); hence spawn + order.
    t2 = time.time(); nb = 0
    dl = torch.utils.data.DataLoader(LeRobotDataset(a.repo_id, root=root, **kw), batch_size=8, shuffle=True,
                                     num_workers=a.workers, multiprocessing_context="spawn" if a.workers else None)
    for b in dl:
        if nb == 0:
            out["dataloader_batch_shapes"] = {k: list(v.shape) for k, v in b.items() if hasattr(v, "shape")}
        nb += 1
    out["dataloader_full_pass"] = {"batches": nb, "seconds": round(time.time() - t2, 2), "workers": a.workers,
                                   "frames_per_s": round(len(ds) / max(time.time() - t2, 1e-6), 1)}
    info = json.loads((root / "meta" / "info.json").read_text())
    out.update(codebase_version=info.get("codebase_version"), fps=ds.fps, num_episodes=ds.num_episodes, num_frames=len(ds),
               video_keys=ds.meta.video_keys, depth_keys=list(ds.meta.depth_keys), camera_keys=ds.meta.camera_keys,
               video_codec={k: (info["features"][k].get("info") or {}).get("video.codec") for k in ds.meta.video_keys})
    if info.get("codebase_version") != CODEBASE_VERSION:
        E.append(f"codebase {info.get('codebase_version')} != installed {CODEBASE_VERSION}")
    prov = [json.loads(l) for l in (root / "meta" / "crossbot_episodes.jsonl").read_text().splitlines() if l.strip()]
    if len(prov) != ds.num_episodes:
        E.append(f"{len(prov)} provenance rows for {ds.num_episodes} episodes")
    sources = {p["episode_index"]: load_episode(_locate(p, a.source_root)) for p in prov}
    # Optional S3/S4/S5 policy-input condition recorded by the exporter: expected values are recomputed from source.
    pin_d = (json.loads((root / "meta" / "crossbot_export.json").read_text()).get("policy_inputs") or None)
    pin = None
    if pin_d:
        pin = PI.PolicyInputs(state_action=pin_d["state_action"], pointmap=pin_d["pointmap"],
                              pointmap_cams=tuple(pin_d["pointmap_cams"]) if pin_d.get("pointmap_cams") else None,
                              mask=pin_d["mask"], mask_root=pin_d.get("mask_root"), mask_cams=tuple(pin_d.get("mask_cams") or ()))
        out["policy_inputs"] = pin_d
    pm_checked = pm_exact = 0; side_cache = {}; max_joint_aux = 0.0; mask_fr = []
    depth_checked = depth_exact = rgb_checked = 0; psnrs = []; max_geo = 0.0; max_state = 0.0
    dtypes = {}
    t1 = time.time()
    for idx in range(len(ds)):
        it = ds[idx]
        ep_i = int(it["episode_index"]); fi = int(it["frame_index"])
        if abs(float(it["timestamp"]) - fi / ds.fps) > 1e-4:
            E.append(f"idx {idx}: timestamp {float(it['timestamp'])} != {fi}/{ds.fps}"); break
        if idx == 0:
            dtypes = {k: [str(v.dtype), list(v.shape)] if hasattr(v, "dtype") else type(v).__name__ for k, v in it.items()}
        src = sources[ep_i]
        sfi = int(it["source.frame_index"]) if "source.frame_index" in it else fi     # segments keep source row ids
        row = src["rows"][sfi]
        z = np.load(src["frames"][sfi])
        prof = profile_for(src["meta"]); vals = prof.values(row)
        if pin is not None and pin.state_action == "gripper_frame":
            for k_aux, k_src in (("aux.joint_state", "observation.state"), ("aux.joint_action", "action")):
                if np.isfinite(vals[k_src]).any():
                    max_joint_aux = max(max_joint_aux, float(np.nanmax(np.abs(it[k_aux].numpy() - vals[k_src]))))
            vals = {**vals, **PI.gripper_frame_values(row)}
        if pin is not None and pin.pointmap:
            src_ep = {**src, "skill": (prov[ep_i].get("skill") or None)}
            arm = PI.acting_arm(src_ep, row); Te = PI.tcp_pose(row["arms"][arm])
            for cam, cm in src["meta"]["cameras"].items():
                k = f"observation.images.{cam}_pointmap"
                if k in it and fi % a.rgb_stride == 0:
                    with np.load(src["frames"][sfi]) as zz:
                        ref = PI.encode_pointmap(*PI.eef_pointmap(zz[f"{cam}_aligned_mm"], K3(cm["K_color"]), T_color(row["T_world_cam"][cam]), Te))
                    got = (it[k].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
                    pm_checked += 1; pm_exact += int(np.array_equal(got, ref))
                    if not np.array_equal(got, ref) and pm_checked - pm_exact <= 3:
                        E.append(f"{k} idx {idx}: pointmap not exact ({int((got != ref).any(-1).sum())} px differ)")
        if pin is not None and pin.mask != "off" and "aux.mask_fraction" in it:
            mask_fr.append(it["aux.mask_fraction"].numpy().tolist())
        for k in ("observation.state", "action"):
            d = np.nanmax(np.abs(it[k].numpy() - vals[k])) if np.isfinite(vals[k]).any() else 0.0
            max_state = max(max_state, float(d))
        for cam, cm in src["meta"]["cameras"].items():
            g = np.abs(it[f"camera.{cam}.T_world_color"].numpy().reshape(4, 4) - T_color(row["T_world_cam"][cam])).max()
            g2 = np.abs(it[f"camera.{cam}.K_color"].numpy().reshape(3, 3) - K3(cm["K_color"])).max()
            max_geo = max(max_geo, float(g), float(g2) / max(1.0, float(K3(cm["K_color"])[0, 0])))
            vk = f"observation.images.{cam}"
            img = it[vk]
            if img.shape[0] != 3:
                E.append(f"{vk}: shape {tuple(img.shape)}"); break
            if fi % a.rgb_stride == 0:
                dec = (img.permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                ref_rgb = z[f"{cam}_rgb"]
                if pin is not None and pin.mask != "off" and cam in pin.mask_cams:
                    if ep_i not in side_cache:
                        side_cache = {ep_i: PI.load_mask_sidecar(pin.mask_root, src)}
                    ref_rgb, _ = PI.apply_mask(ref_rgb, side_cache[ep_i]["masks"][cam][sfi])
                psnrs.append(psnr(dec, ref_rgb)); rgb_checked += 1
            for key, srck in (("depth_raw", "depth_mm"), ("depth_aligned", "aligned_mm")):
                dk = f"observation.images.{cam}_{key}"
                if dk not in it:
                    continue
                d = it[dk].numpy()
                dd = d.reshape(d.shape[-2], d.shape[-1]) if d.ndim == 3 else d
                ref = z[f"{cam}_{srck}"]
                depth_checked += 1
                if dd.shape == ref.shape and np.array_equal(dd.astype(np.float64), ref.astype(np.float64)):
                    depth_exact += 1
                elif depth_checked - depth_exact <= 3:
                    E.append(f"{dk} idx {idx}: not exact (dtype {d.dtype}, shape {d.shape}, max |diff| "
                             f"{np.abs(dd.astype(np.float64) - ref).max() if dd.shape == ref.shape else 'shape'})")
        z.close()
    out["iterate_s"] = round(time.time() - t1, 2); out["frames_per_s"] = round(len(ds) / max(out["iterate_s"], 1e-6), 1)
    out["item_dtypes_frame0"] = dtypes
    out["depth"] = {"checked": depth_checked, "exact": depth_exact}
    out["rgb"] = {"checked": rgb_checked, "psnr_db_min": round(min(psnrs), 2) if psnrs else None,
                  "psnr_db_median": round(float(np.median(psnrs)), 2) if psnrs else None}
    out["max_abs_err"] = {"state_action": max_state, "camera_geometry": max_geo}
    if pin is not None:
        out["policy_input_checks"] = {"joint_aux_max_abs_err": max_joint_aux, "pointmap": {"checked": pm_checked, "exact": pm_exact},
                                      "mask_fraction_mean": (np.asarray(mask_fr).mean(0).round(5).tolist() if mask_fr else None)}
        if max_joint_aux > 1e-5:
            E.append(f"aux joint state/action error {max_joint_aux}")
        if pm_checked and pm_exact != pm_checked:
            E.append(f"pointmap exact {pm_exact}/{pm_checked}")
    if depth_checked and depth_exact != depth_checked:
        E.append(f"depth exact {depth_exact}/{depth_checked}")
    if max_geo > 1e-5:
        E.append(f"camera geometry error {max_geo}")
    if max_state > 1e-5:
        E.append(f"state/action error {max_state}")
    if psnrs and min(psnrs) < 30:
        out["warnings"].append(f"min RGB PSNR {min(psnrs):.1f} dB")
    sizes = {s: dir_bytes(root / s) for s in ("data", "videos", "meta", "images")}
    sizes["total"] = dir_bytes(root)
    out["bytes"] = sizes; out["bytes_per_episode"] = round(sizes["total"] / max(1, ds.num_episodes))
    out["raw_bytes"] = sum(p.get("raw_total_bytes") or 0 for p in prov)
    out["ok"] = not E
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
