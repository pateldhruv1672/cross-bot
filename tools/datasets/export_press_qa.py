#!/usr/bin/env python3
"""Local diagnostic LeRobot export of press episodes that passed tools/datasets/qa_press_multitable.py.
Only decision == accept_candidate; leading stale renders trimmed as a segment boundary; layout-grouped split from QA;
label.episode keeps diagnostic=1 and excluded=1 (recorder flag) - this is NOT a training release.

  python tools/datasets/export_press_qa.py QA.jsonl OUT_ROOT REPO_ID [--variant rgb] [--limit N]
"""
import argparse, json, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from crossbot.datasets import skills as SK                       # noqa
from crossbot.datasets.lerobot_export import export, load_episode  # noqa
from crossbot.hal.episode import validate_episode               # noqa


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("qa"); ap.add_argument("root"); ap.add_argument("repo_id")
    ap.add_argument("--variant", default="rgb"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    qa = [json.loads(l) for l in open(a.qa)]
    sel = [q for q in qa if q.get("decision") == "accept_candidate"]
    sel.sort(key=lambda q: (q["split"], q["layout"], q["button"], q["dir"]))
    if a.limit:
        sel = sel[:a.limit]
    sk = SK.SKILLS["press_button"]; items = []
    for q in sel:
        ep = load_episode(q["dir"]); goal = ep["meta"]["scene"]["goal"]
        ver = SK.verify_press(ep, q.get("trim_start", 0))
        assert ver["ok"], q["dir"]
        pol = SK.canonical_split(ep["meta"])      # one policy (configs/datasets/splits_v1.json); QA split must agree
        items.append({"dir": q["dir"], "start": q.get("trim_start", 0), "end": None, "verifier": ver, "segment_kind": "trim",
                      "split_group": pol["group"] or q["split_group"], "split": q["split"],
                      "skill": {"name": sk.name, "id": sk.id, "arg": SK.BUTTONS.index(goal["button"]), "arms": [goal["arm"]],
                                "instruction": SK.arm_instruction(sk.instruction.format(button=goal["button"].replace("_", " ")), goal["arm"]),
                                "params": {"button": goal["button"], "layout": q["layout"], "side": q.get("side") or q["layout"][0]}}})
    info = export(items, a.root, a.repo_id, a.variant, diagnostic=True, validate=validate_episode, repo_dir=REPO)
    json.dump({"selected": len(items), "variant": a.variant, "splits": {s: sum(i["split"] == s for i in items) for s in ("train", "heldout")},
               "items": [{k: i[k] for k in ("dir", "start", "split_group", "split")} for i in items], "export_seconds": info.get("seconds")},
              open(Path(a.root) / "meta" / "press_qa_export_plan.json", "w"), indent=1)
    print(json.dumps({"selected": len(items), "seconds": info.get("seconds")}))


if __name__ == "__main__":
    main()
