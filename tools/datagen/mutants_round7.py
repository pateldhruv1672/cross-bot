import subprocess, shutil, sys, pathlib
SRC = pathlib.Path("crossbot/datagen/curobo_service.py"); orig = SRC.read_text()
M = {
 "M4_fingers_off_with_attach": ("        if attach:\n            disable_contact = False\n", ""),
 "M5_support_empties_world": ('world = [trimmed_support(o, SUPPORT_TRIM_M[spec["kind"]]) if o.get("name") in support else o for o in obstacles]', 'world = [o for o in obstacles if o.get("name") not in support]'),
 "M6_no_gripper_support_gate": ('boxes_sup = [b for b in boxes_all if b.get("name") in ctx["support"]]', 'boxes_sup = []'),
 "M8_coarse_densify": ("GATE_STEP_M = 0.001", "GATE_STEP_M = 0.05"),
 "M9_other_held_ignored": ('list(other_spheres or []) + list(other_held or [])))', 'list(other_spheres or [])))'),
 "M9b_other_held_not_in_gate": ('+ [list(map(float, s)) for s in (other_held or [])]}', '}'),
 "M15_held_vs_other_arm_dropped": ('res["held"] = (path_clearance(H, boxes_held, ctx["other"]), path_clearance(H, boxes_held, ctx["other"], pad=0.0))', 'res["held"] = (path_clearance(H, boxes_held, ()), path_clearance(H, boxes_held, (), pad=0.0))'),
 "M16_coarse_tilt": ("for i in range(len(q))]", "for i in range(0, len(q), 5)]"),
}
res = {}
for name, (a, b) in M.items():
    if orig.count(a) != 1:
        res[name] = f"PATTERN x{orig.count(a)}"; continue
    SRC.write_text(orig.replace(a, b))
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_planner_gate_stubs.py", "tests/test_held_segments.py"], capture_output=True, text=True)
    res[name] = "KILLED" if r.returncode != 0 else "SURVIVED"
SRC.write_text(orig)
for k, v in res.items(): print("MUT", k, v)
