"""Perception Phase A outlet capture wrapper (perception workstream, 2026-11-12). Runs the UNMODIFIED datagen-pipeline
collect.py (shared laptop worktree, read-only) with one in-memory patch: the --perception-validation expert is
replaced by run_outlet_capture (planned viewpoints from the capture plan). No file of the shared worktree is changed.
Provenance (sha256 of collect.py, perception_survey.py, this wrapper, the plan; worktree HEAD + porcelain) is written
next to the capture."""
import hashlib, json, os, subprocess, sys
SRC = r"C:/Users/Dhruv/robotics/wt/datagen-pipeline/tools/datagen/collect.py"
HERE = os.path.dirname(os.path.abspath(__file__))
PATCH = open(os.path.join(HERE, "outlet_patch.py"), encoding="utf-8").read()
code = open(SRC, encoding="utf-8").read()
assert code.count("        return run_perception_validation(ep)") == 1 and code.count("\ndef run_expert(ep):") == 1
code = code.replace("        return run_perception_validation(ep)", "        return run_outlet_capture(ep)")
code = code.replace("\ndef run_expert(ep):", PATCH + "\ndef run_expert(ep):")
code = code.replace('"ground_truth_access":"evaluation labels only; never input to perception"})',
                    '"ground_truth_access":"evaluation labels only; never input to perception", "capture_plan": "perception supplemental_capture_plan.json A_outlet (outlet_capture.py wrapper)"})')
out = sys.argv[sys.argv.index("--out") + 1]
os.makedirs(out, exist_ok=True)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
wt = os.path.dirname(os.path.dirname(os.path.dirname(SRC)))
prov = {"collect_py_sha256": sha(SRC), "perception_survey_sha256": sha(os.path.join(wt, "crossbot/datagen/perception_survey.py")),
        "wrapper_sha256": sha(__file__), "patch_sha256": sha(os.path.join(HERE, "outlet_patch.py")), "plan_sha256": sha(os.environ["CROSSBOT_PV_PLAN"]),
        "datagen_worktree": wt, "worktree_head": subprocess.run(["git", "-C", wt, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "worktree_porcelain": subprocess.run(["git", "-C", wt, "status", "--porcelain"], capture_output=True, text=True).stdout,
        "argv": sys.argv}
open(os.path.join(out, "capture_provenance.json"), "w").write(json.dumps(prov, indent=1))
g = {"__name__": "__main__", "__file__": SRC}
exec(compile(code, SRC, "exec"), g)
