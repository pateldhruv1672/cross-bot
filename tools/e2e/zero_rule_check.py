"""Zero-rule gate for cafe team/full runs (run_cafe.ps1 step 1b). Dhruv 2026-11-27 20:15: the active system must use model-based
outcome prediction and no rule fallbacks. The gate refuses a launch unless the commit can prove, by its own report, that team mode has:
  pack_emits (F1) off, pack_duties (F2) off, layout-elimination identity (F6) off, the model predictor selected (rules only behind
  --predictor rules-baseline), plus anything else the report lists.

Contract (implemented by the team runtime, core chat): crossbot.agents.team.core.zero_rule.report(predictor: str) -> dict
  {"ok": bool, "items": [{"id": "F1", "name": "pack_emits", "active": bool, "detail": str}, ...]}
"active": True means the rule/fallback path is enabled for this run. The gate also checks launch.py accepts --predictor.
--allow-rules writes the same report but exits 0 (a labelled diagnostic run, never thesis evidence)."""
import argparse, importlib, json, sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run-spec", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--allow-rules", action="store_true")
    a = ap.parse_args()
    spec = json.loads(Path(a.run_spec).read_text(encoding="utf-8-sig"))
    predictor = spec.get("predictor", "model")
    repo = Path(__file__).resolve().parents[2]
    items, ok = [], True
    has_flag = '"--predictor"' in (repo / "crossbot" / "agents" / "team" / "core" / "launch.py").read_text(encoding="utf-8")
    items.append({"id": "launch_predictor_flag", "active": not has_flag, "detail": "launch.py accepts --predictor" if has_flag else "launch.py has no --predictor"})
    ok &= has_flag
    if predictor != "model":
        items.append({"id": "predictor", "active": True, "detail": "run asks for %r (rules baseline, RQ2 comparison only)" % predictor}); ok = False
    try:
        zr = importlib.import_module("crossbot.agents.team.core.zero_rule")
        try:
            rep = zr.report(predictor, run_dir=str(Path(a.run_spec).resolve().parent))   # reads the run's g1/go2/xarm kwargs
        except TypeError:
            rep = zr.report(predictor)
        for it in rep.get("items", []):
            items.append(it); ok &= not it.get("active")
        ok &= bool(rep.get("ok"))
    except ModuleNotFoundError:
        items.append({"id": "zero_rule_report", "active": True, "detail": "crossbot.agents.team.core.zero_rule not on this commit (team runtime has not shipped the report)"}); ok = False
    except Exception as ex:
        items.append({"id": "zero_rule_report", "active": True, "detail": "report failed: %s" % str(ex)[:200]}); ok = False
    res = {"ok": ok, "allow_rules": a.allow_rules, "predictor": predictor, "items": items,
           "label": "zero-rule" if ok else ("labelled diagnostic (rules/fallbacks active)" if a.allow_rules else "refused")}
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    for it in items:
        print(("FAIL " if it.get("active") else "PASS ") + "zero_rule %s: %s" % (it.get("id"), it.get("detail", "")))
    print("ZERO_RULE " + res["label"])
    sys.exit(0 if ok or a.allow_rules else 6)


if __name__ == "__main__":
    main()
