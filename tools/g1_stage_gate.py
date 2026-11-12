"""dev32 Stage A gate (pre-registered): G1 0 scene_invalid, G2 grasp check passes on every seed, G3 placement x median
within +-7 mm over placed seeds. Input: evaluator v3 JSON. Usage: python tools/g1_stage_gate.py eval.json out.json"""
import json
import statistics
import sys

E = json.load(open(sys.argv[1]))
R = E["robots"]
n = len(R)
inv = [o["seed"] for o in R if "scene_invalid" in o["guard_stops"]]
gc_fail = [o["seed"] for o in R if not (o.get("grasp_check") or {}).get("ok")]
xs = [o["R5"]["dx_mm"] for o in R if o["R5"].get("dx_mm") is not None]
med = statistics.median(xs) if xs else None
out = {"n": n, "G1_scene_invalid": inv, "G1": len(inv) == 0, "G2_grasp_fail": gc_fail, "G2": len(gc_fail) == 0,
       "G3_x_median_mm": med, "G3_n_placed": len(xs), "G3": med is not None and abs(med) <= 7.0,
       "release_info": E["release_pass"], "full_info": E["full_pass"]}
out["gate_pass"] = out["G1"] and out["G2"] and out["G3"]
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps(out))
