#!/usr/bin/env python3
"""Export one S3/S4/S5 policy-input condition of the press QA accept candidates (diagnostic; NOT a training release).

  python tools/strategies/export_policy_condition.py QA.jsonl OUT_ROOT REPO_ID CONDITION [--split train|all] [--limit N]
         [--mask-root DIR]

Conditions (docs/strategies/policy_PREREG.md): rgb_joint (A0 baseline), rgb_depth3 (B1), rgb_pointmap (B2),
rgb_gripperframe (S4-G), rgb_mask (S5-M, needs --mask-root from render_gripper_masks.py). Same episode selection,
trimming, verifier and labels as tools/datasets/export_press_qa.py; --split train keeps held-out clips out of smoke runs.
"""
import argparse, json, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from crossbot.datasets import skills as SK                         # noqa: E402
from crossbot.datasets.lerobot_export import export, load_episode   # noqa: E402
from crossbot.datasets.policy_inputs import PolicyInputs            # noqa: E402
from crossbot.hal.episode import validate_episode                   # noqa: E402

CONDITIONS = {
    "rgb_joint": ("rgb", dict()),
    "rgb_depth3": ("rgbd_input", dict()),
    "rgb_pointmap": ("rgb", dict(pointmap=True)),
    "rgb_gripperframe": ("rgb", dict(state_action="gripper_frame")),
    "rgb_mask": ("rgb", dict(mask="cloak")),
}


def items_from_qa(qa_path, split="train", limit=0):
    sel = [q for q in (json.loads(l) for l in open(qa_path)) if q.get("decision") == "accept_candidate"]
    if split != "all":
        sel = [q for q in sel if q["split"] == split]
    sel.sort(key=lambda q: (q["split"], q["layout"], q["button"], q["dir"]))
    if limit:
        sel = sel[:limit]
    sk = SK.SKILLS["press_button"]; items = []
    for q in sel:
        ep = load_episode(q["dir"]); goal = ep["meta"]["scene"]["goal"]
        ver = SK.verify_press(ep, q.get("trim_start", 0))
        assert ver["ok"], q["dir"]
        items.append({"dir": q["dir"], "start": q.get("trim_start", 0), "end": None, "verifier": ver,
                      "split_group": q["split_group"], "split": q["split"],
                      "skill": {"name": sk.name, "id": sk.id, "arg": SK.BUTTONS.index(goal["button"]), "arms": [goal["arm"]],
                                "instruction": sk.instruction.format(button=goal["button"].replace("_", " ")),
                                "params": {"button": goal["button"], "layout": q["layout"], "side": q.get("side") or q["layout"][0]}}})
    return items


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("qa"); ap.add_argument("root"); ap.add_argument("repo_id"); ap.add_argument("condition", choices=CONDITIONS)
    ap.add_argument("--split", default="train", choices=["train", "heldout", "all"]); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mask-root", default=None)
    a = ap.parse_args()
    variant, kw = CONDITIONS[a.condition]
    if kw.get("mask"):
        kw["mask_root"] = a.mask_root
    pin = PolicyInputs(**kw)
    items = items_from_qa(a.qa, a.split, a.limit)
    info = export(items, a.root, a.repo_id, variant, diagnostic=True, validate=validate_episode, repo_dir=REPO, policy_inputs=pin)
    plan = {"condition": a.condition, "variant": variant, "policy_inputs": pin.describe(), "selected": len(items), "split": a.split,
            "splits": {s: sum(i["split"] == s for i in items) for s in ("train", "heldout")},
            "items": [{k: i[k] for k in ("dir", "start", "split_group", "split")} for i in items], "export_seconds": info.get("seconds")}
    (Path(a.root) / "meta" / "policy_condition_plan.json").write_text(json.dumps(plan, indent=1, default=str))
    print(json.dumps({"condition": a.condition, "selected": len(items), "seconds": info.get("seconds")}))


if __name__ == "__main__":
    main()
