#!/usr/bin/env python3
"""S5: render Cloak gripper masks for recorded xArm wrist frames into per-episode sidecars.

Runs in the Cloak (openpi) environment, which has MuJoCo and the patched xArm-7 embodiment (integrations/cloak 0003):
  MUJOCO_GL=egl ~/Dhruv/cloak/.venv/bin/python tools/strategies/render_gripper_masks.py QA.jsonl OUT_DIR [--split train] [--limit N]

Same code path as Cloak inference (InjectGripperMask): XArm7MaskRenderer.forward_qpos(q, gripper) -> attachment-site
pose -> compose_cam_to_base(XARM7_CAM_TO_GRIPPER_LEFT/RIGHT) -> segmentation render at the recorded colour resolution
with fy from K_color (principal point must be the image centre: MuJoCo cameras have no cx/cy). Raw (undilated) masks
are stored bit-packed; dilation is applied by the consumer (policy_inputs.apply_mask, k=16 like Cloak inference).
Only accept_candidate rows of the press QA list are rendered (same selection as tools/datasets/export_press_qa.py).
"""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from crossbot.datasets.lerobot_export import load_episode, K3, camera_size   # noqa: E402 (numpy only)
from crossbot.datasets.policy_inputs import mask_sidecar_path, MASK            # noqa: E402

CLOAK = Path(os.environ.get("CLOAK_DIR", Path.home() / "Dhruv" / "cloak"))
sys.path.insert(0, str(CLOAK / "src"))
from openpi.policies.gripper_mask_renderer import XArm7MaskRenderer           # noqa: E402
from openpi.constants import XARM7_CAM_TO_GRIPPER_LEFT, XARM7_CAM_TO_GRIPPER_RIGHT  # noqa: E402

C2G = {"left": XARM7_CAM_TO_GRIPPER_LEFT, "right": XARM7_CAM_TO_GRIPPER_RIGHT}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("qa"); ap.add_argument("out"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cams", nargs="*", default=["left_wrist", "right_wrist"])
    ap.add_argument("--split", default="train", choices=["train", "heldout", "all"], help="pre-registration: stage 0 uses train only")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sel = [q for q in (json.loads(l) for l in open(a.qa)) if q.get("decision") == "accept_candidate" and (a.split == "all" or q["split"] == a.split)]
    if a.limit:
        sel = sel[: a.limit]
    cloak_commit = subprocess.run(["git", "-C", str(CLOAK), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    renderers = {}; summary = []
    t0 = time.time()
    for q in sel:
        ep = load_episode(q["dir"]); meta = ep["meta"]; n = len(ep["rows"])
        dst = mask_sidecar_path(out, ep)
        if dst.exists():
            summary.append({"episode": meta["episode"], "skipped": "exists"}); continue
        packed, frac = {}, {}
        for cam in a.cams:
            arm = cam.split("_")[0]; cm = meta["cameras"][cam]; w, h = camera_size(cm); K = K3(cm["K_color"])
            if abs(K[0, 2] - w / 2) > 0.5 or abs(K[1, 2] - h / 2) > 0.5 or abs(K[0, 0] - K[1, 1]) > 1e-6:
                raise ValueError(f"{cam}: MuJoCo camera needs a centred principal point and square pixels, K={K.tolist()}")
            key = (h, w, round(K[1, 1], 6))
            if key not in renderers:
                r = XArm7MaskRenderer(render_h=h, render_w=w); r.set_intrinsics(float(K[1, 1])); renderers[key] = r
            r = renderers[key]; ms = np.zeros((n, h, w), bool)
            for i, row in enumerate(ep["rows"]):
                s = row["arms"][arm]
                qp = r.forward_qpos(np.asarray(s["q"], float), float(s["gripper"]))
                ms[i], _ = r.render_mask_at(qp, r.compose_cam_to_base(np.asarray(C2G[arm])))
            packed[cam] = np.packbits(ms, axis=-1); frac[cam] = float(ms.mean())
        info = {"spec": MASK, "cameras": a.cams, "steps": n, "width": w, "height": h, "cloak_commit": cloak_commit,
                "cam_to_gripper": {k: np.asarray(v).tolist() for k, v in C2G.items()}, "episode": meta["episode"],
                "source_dir": str(ep["dir"]), "raw_fraction": frac, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        tmp = dst.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, info=np.asarray(json.dumps(info)), **packed); tmp.replace(dst)
        summary.append({"episode": meta["episode"], "steps": n, "raw_fraction": frac})
    (out / "render_summary.json").write_text(json.dumps({"n": len(summary), "seconds": round(time.time() - t0, 1), "cloak_commit": cloak_commit,
                                                         "episodes": summary}, indent=1))
    print(json.dumps({"rendered": sum("skipped" not in s for s in summary), "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
