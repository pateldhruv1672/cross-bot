#!/usr/bin/env python3
"""Export verified skill clips from an inventory (tools/datasets/inventory_episodes.py) to a local LeRobot dataset.
Only class usable_for_training with a passing offline verifier is taken; any listed blocker keeps the export
DIAGNOSTIC (label.episode[4] = 1). Leading stale renders are cut as a segment boundary (source rows and simulator
timestamps preserved). No upload.

  python tools/datasets/export_skills.py --inventory inv.jsonl --skill press_button --path-contains press_v1 \
      --variant rgb --root OUT --repo-id local/xarm-skills-press
"""
import argparse, json, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from crossbot.datasets import skills as SK                                     # noqa: E402
from crossbot.datasets.lerobot_export import export, load_episode, first_frame_discontinuity   # noqa: E402
from crossbot.hal.episode import validate_episode                             # noqa: E402


def stale_trim(ep) -> int:
    """First frame after any stale-render jump among frames 0-2 (0 when clean)."""
    if not first_frame_discontinuity(ep):
        return 0
    import numpy as np
    zs = [np.load(ep["frames"][i]) for i in range(4)]; cut = 0
    for cam in ep["meta"]["cameras"]:
        a = [z[f"{cam}_rgb"].astype(np.int16) for z in zs]
        d = [float(np.abs(a[i + 1] - a[i]).mean()) for i in range(3)]
        for i in (0, 1):
            if d[i] > max(5 * d[2], 5.0):
                cut = max(cut, i + 1)
    return cut


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", required=True); ap.add_argument("--skill", default="press_button"); ap.add_argument("--path-contains", default="")
    ap.add_argument("--variant", default="rgb"); ap.add_argument("--root", required=True); ap.add_argument("--repo-id", required=True)
    ap.add_argument("--heldout-fraction", type=float, default=0.2)
    a = ap.parse_args()
    inv = [json.loads(l) for l in open(a.inventory)]
    sel = [r for r in inv if r.get("class") == "usable_for_training" and (r.get("verifier") or {}).get("ok")
           and (r.get("verifier") or {}).get("skill") == a.skill and a.path_contains in r["path"]]
    skill = SK.SKILLS[a.skill]; items, plan = [], []
    for r in sel:
        ep = load_episode(r["path"]); goal = (ep["meta"].get("scene") or {}).get("goal") or {}
        arg = SK.BUTTONS.index(goal["button"]) if a.skill == "press_button" else -1
        start = stale_trim(ep)
        ver = SK.VERIFIERS[a.skill](ep, start, None)
        if SK.layout_of(ep["meta"]):            # multitable: the single layout-grouped policy (configs/datasets/splits_v1.json)
            pol = SK.canonical_split(ep["meta"]); grp, split = pol["group"], pol["split"]
        else:
            grp = SK.split_group(ep["meta"]); split = SK.assign_split(grp, a.heldout_fraction)
        items.append({"dir": r["path"], "start": start, "end": None, "verifier": ver, "split_group": grp, "segment_kind": "trim",
                      "split": split,
                      "skill": {"name": skill.name, "id": skill.id, "arg": arg, "arms": [goal.get("arm")],
                                "instruction": SK.arm_instruction(skill.instruction.format(button=goal["button"].replace("_", " ")), goal.get("arm")),
                                "params": {"button": goal["button"]}}})
        plan.append({k: items[-1][k] for k in ("dir", "start", "split_group", "split")} | {"verifier_ok": ver["ok"], "blockers": r.get("blockers")})
    diagnostic = any(r.get("blockers") for r in sel) or not sel
    info = export(items, a.root, a.repo_id, a.variant, diagnostic=diagnostic, validate=validate_episode, repo_dir=REPO)
    print(json.dumps({"selected": len(sel), "diagnostic": diagnostic, "plan": plan, "export_seconds": info["seconds"]}, indent=1, default=str))


if __name__ == "__main__":
    main()
