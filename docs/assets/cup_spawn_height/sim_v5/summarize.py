
import json, statistics as stt, sys
def S(v):
    v=[x for x in v if x is not None]; return {"min":round(min(v),3),"median":round(stt.median(v),3),"max":round(max(v),3),"n":len(v)} if v else None
out={}
for tag,f in (("cpu","/home/digital-twin-admin/Dhruv/data/cup_spawn_height/sim_cpu_v5/sim_check.json"),("gpu","/home/digital-twin-admin/Dhruv/data/cup_spawn_height/sim_gpu_v5_laptop.json")):
    d=json.load(open(f)); cells=d["cells"]
    o={"backend":d["physics_backend"],"repo_head":d["repo_head"][:7],"eff":d.get("physics_scene_effective_attrs"),"scenes":d["physics_scenes"]["active_scenes"],
       "stray_deactivated":d["physics_scenes"]["deactivated_count"],"cells":len(cells),"released":sum(c["released"] for c in cells),
       "rejected":[(c["layout"],c["scale"],c["fill"],c["spawn_height"]["reason"]) for c in cells if not c["released"]],
       "max_world_spawn_err_mm":max(c.get("world_spawn_err_mm",0) for c in cells if c["released"]),
       "all_over_own_support":all(c["over_own_support"]["ok"] for c in cells if c["released"])}
    for mode in ("legacy","fixed"):
        rs=[c for c in cells if c["released"] and c["mode"]==mode]
        o[mode]={"n":len(rs),"initial_penetration_detected":sum(c["initial_penetration_detected"] for c in rs),
                 **{k:S([c[k] for c in rs]) for k in ("rise_first_0p1s_mm","dz_spawn_to_settled_mm","settled_tilt_deg","xy_drift_mm","outlet_axis_offset_mm","settle_speed_mps","settle_ang_speed_dps")},
                 "spawn_height_above_support_mm":S([c["over_own_support"]["height_above_support_m"]*1000 for c in rs]),
                 "predicted_legacy_gap_mm":S([c["spawn_height"]["legacy_signed_gap_m"]*1000 for c in rs])}
    key=lambda c:(c["layout"],c["scale"],c["fill"])
    L={key(c):c for c in cells if c["mode"]=="legacy" and c["released"]}; F={key(c):c for c in cells if c["mode"]=="fixed" and c["released"]}
    ks=sorted(set(L)&set(F))
    o["paired"]={"n":len(ks),"settled_z_fixed_minus_legacy_mm":S([(F[k]["settled_xyz"][2]-L[k]["settled_xyz"][2])*1000 for k in ks]),
                 "settled_xy_fixed_minus_legacy_mm":S([((F[k]["settled_xyz"][0]-L[k]["settled_xyz"][0])**2+(F[k]["settled_xyz"][1]-L[k]["settled_xyz"][1])**2)**.5*1000 for k in ks]),
                 "tilt_fixed_minus_legacy_deg":S([F[k]["settled_tilt_deg"]-L[k]["settled_tilt_deg"] for k in ks])}
    o["per_cell"]=[{"layout":c["layout"],"scale":c["scale"],"fill":c["fill"],"mode":c["mode"],"released":c["released"],
        **({k:c[k] for k in ("rise_first_0p1s_mm","dz_spawn_to_settled_mm","settled_tilt_deg","xy_drift_mm","outlet_axis_offset_mm","settle_speed_mps","initial_penetration_detected")} if c["released"] else {"reason":c["spawn_height"]["reason"]}),
        "start_above_support_mm": round(c["over_own_support"]["height_above_support_m"]*1000,3) if c.get("over_own_support") else None} for c in cells]
    out[tag]=o
json.dump(out,open("/home/digital-twin-admin/Dhruv/data/cup_spawn_height/summary_v5.json","w"),indent=1)
for tag,o in out.items():
    print(tag, {k:o[k] for k in ("backend","repo_head","eff","scenes","stray_deactivated","cells","released","max_world_spawn_err_mm","all_over_own_support")})
    print(" rejected", sorted(set(o["rejected"])))
    for m in ("legacy","fixed"): print(" ",m, json.dumps(o[m]))
    print("  paired", json.dumps(o["paired"]))
