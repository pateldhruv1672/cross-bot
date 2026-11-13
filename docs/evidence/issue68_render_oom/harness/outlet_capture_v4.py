"""Perception outlet v4 capture wrapper (pre-registered). Runs the UNMODIFIED datagen-pipeline collect.py (shared laptop
worktree, read-only) with an in-memory patch: the --perception-validation expert -> run_outlet_capture (outlet_patch_v3.py),
driven by capture_protocol.py (copied from crossbot/perception at the recorded commit). Provenance next to the capture."""
import hashlib, json, os, subprocess, sys
SRC = r"C:/Users/Dhruv/robotics/wt/datagen-pipeline/tools/datagen/collect.py"
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
PATCH = open(os.path.join(HERE, "outlet_patch_v3.py"), encoding="utf-8").read()
PRE = json.load(open(os.environ["CROSSBOT_PV_PLAN"]))
code = open(SRC, encoding="utf-8").read()
assert code.count("        return run_perception_validation(ep)") == 1 and code.count("\ndef run_expert(ep):") == 1
code = code.replace("        return run_perception_validation(ep)", "        return run_outlet_capture(ep)")
code = code.replace("\ndef run_expert(ep):", PATCH + "\ndef run_expert(ep):")
APP_LINE = 'app = SimulationApp({"headless": a.headless, "width": 1280, "height": 720})'
assert code.count(APP_LINE) == 1
RS = PRE["render_settings"]["simulation_app"]                     # pre-registered render settings (VRAM bound)
code = code.replace(APP_LINE, "app = SimulationApp(" + repr(dict(RS)) + ")")
anchor = '"ground_truth_access":"evaluation labels only; never input to perception"})'
assert code.count(anchor) == 1
code = code.replace(anchor, '"ground_truth_access":"evaluation labels only; never input to perception", "capture_plan": ' + json.dumps(PRE["capture_plan_id"]) + '})')
out = sys.argv[sys.argv.index("--out") + 1]; os.makedirs(out, exist_ok=True)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
wt = os.path.dirname(os.path.dirname(os.path.dirname(SRC)))
prov = {"collect_py_sha256": sha(SRC), "wrapper_sha256": sha(__file__), "patch_sha256": sha(os.path.join(HERE, "outlet_patch_v3.py")),
        "capture_protocol_sha256": sha(os.path.join(HERE, "capture_protocol.py")), "prereg_sha256": sha(os.environ["CROSSBOT_PV_PLAN"]),
        "perception_commit": os.environ.get("CROSSBOT_PERCEPTION_COMMIT"), "render_settings": PRE["render_settings"], "datagen_worktree": wt,
        "worktree_head": subprocess.run(["git", "-C", wt, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "worktree_porcelain": subprocess.run(["git", "-C", wt, "status", "--porcelain"], capture_output=True, text=True).stdout, "argv": sys.argv}
open(os.path.join(out, "capture_provenance.json"), "w").write(json.dumps(prov, indent=1))
exec(compile(code, SRC, "exec"), {"__name__": "__main__", "__file__": SRC})
