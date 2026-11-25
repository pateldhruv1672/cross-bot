
import json, sys, collections
sys.path.insert(0, ".")
from crossbot.datasets import lerobot_export as lx, skills as SK
qa = [json.loads(l) for l in open(sys.argv[1])]
sel = [q for q in qa if q.get("decision") == "accept_candidate"]
import os
for q in sel:
    q["dir"] = q.get("dir") or os.path.expanduser("~/Dhruv/data/" + q["episode_dir"])
out = []; err_kinds = collections.Counter(); splits = collections.Counter()
for q in sel:
    ep0 = lx.load_episode(q["dir"]); goal = ep0["meta"]["scene"]["goal"]
    ver = SK.verify_press(ep0, q.get("trim_start", 0))
    sk = SK.SKILLS["press_button"]
    item = {"dir": q["dir"], "start": q.get("trim_start", 0), "end": None, "verifier": ver, "segment_kind": "trim",
            "skill": {"name": "press_button", "id": 0, "arg": SK.BUTTONS.index(goal["button"]), "arms": [goal["arm"]],
                      "instruction": SK.arm_instruction(sk.instruction.format(button=goal["button"].replace("_", " ")), goal["arm"])}}
    ep = lx.load_item(item); g = lx.gate_episode(ep); lab = lx.episode_labels(ep, diagnostic=False); li = lx.effective_lighting(ep["meta"])
    kinds = sorted({e.split(":")[0].split(" (")[0][:40] for e in g["errors"]})
    for k in kinds: err_kinds[k] += 1
    sp = lab["split_policy"]; splits[(sp["split"], bool(sp["conflict"]))] += 1
    out.append({"dir": q["dir"], "ok": g["ok"], "errors": g["errors"], "split": sp["split"], "split_conflict": sp["conflict"], "recorded_split": sp["recorded"],
                "qa_split": q["split"], "success": lab["success"], "segment_kind": lab["segment_kind"], "task": lx.task_text(ep),
                "lighting_source": li["source"], "lighting_scene_field_stale": li["scene_field_stale"], "actions_ok": not lx.action_problems(ep), "numbering_ok": not lx.numbering_problems(ep)})
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps({"n": len(out), "gate_ok": sum(o["ok"] for o in out), "error_kinds": err_kinds, "splits": {f"{a}|conflict={b}": n for (a, b), n in splits.items()},
  "qa_split_agrees": sum(o["split"] == o["qa_split"] for o in out), "success_true": sum(o["success"] is True for o in out),
  "lighting_stale_corrected": sum(bool(o["lighting_scene_field_stale"]) for o in out), "actions_ok": sum(o["actions_ok"] for o in out),
  "numbering_ok": sum(o["numbering_ok"] for o in out), "armed_task_example": out[0]["task"]}, default=str))
