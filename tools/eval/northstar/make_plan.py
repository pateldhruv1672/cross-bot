"""Build a multitable plan + harness config for one manifest scene.
python tools/eval/northstar/make_plan.py --scene 60001 --mode C5 --imagination 3 --run-dir <dir>
Rows: table 0 = the real (evaluated) episode; tables 1..K = imagination tables of the SAME scene (lookahead, C5 only).
Fix knobs = the serve100 collection knobs (expert_smoke_i1_spark_v3/plan_i1.json)."""
import argparse, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
FIX = {"grip_until_settled": True, "grip_hold_margin": 0.1, "approach_plans": 5, "approach_ok_sum_deg": 450, "retreat_retry": True, "clear_arm_a": True,
       "plan_retry": 3, "lift_slowdown": 3.0, "descend_fallback": True, "place_extra_dz": 0.004, "place_yaw_retry": True}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scene", type=int, required=True); ap.add_argument("--mode", default="C4", choices=["C1", "C4", "C5", "C6"])
    ap.add_argument("--imagination", type=int, default=3); ap.add_argument("--run-dir", required=True); ap.add_argument("--no-critic", action="store_true")
    a = ap.parse_args(); man = json.loads((ROOT / "docs/eval/northstar/heldout_manifest.json").read_text())
    grp = next(g for g, rows in man["groups"].items() if any(r["index"] == a.scene for r in rows))
    row = {"layout": "L0", "task": "cup_place", "variant": "make_coffee", "index": a.scene, "fill": None, "scale": 1.0, "fix": FIX}
    tables = [dict(row, label=f"{a.mode} {grp} {a.scene} real", role="real")]
    if a.mode == "C5":
        tables += [dict(row, label=f"{a.mode} {grp} {a.scene} imagination {k}", role="imagination") for k in range(1, a.imagination + 1)]
    rd = Path(a.run_dir); rd.mkdir(parents=True, exist_ok=True)
    (rd / "plan.json").write_text(json.dumps({"batch": 0, "note": f"North Star {a.mode}, manifest scene {a.scene} ({grp})", "tables": tables}, indent=1))
    offs = [[0.0, 0.0], [0.015, 0.0], [-0.015, 0.0], [0.0, 0.015], [0.0, -0.015]][: max(1, a.imagination)]
    cfg = {"mode": a.mode, "out_dir": str(rd.resolve()), "scene": a.scene, "scene_group": grp, "cards": "tools/eval/northstar/cards.json",
           "recovery": a.mode != "C1", "lookahead": {"handover_offsets_m": offs, "critic": not a.no_critic, "max_wait_sim_s": 300}}
    (rd / "harness.json").write_text(json.dumps(cfg, indent=1)); print(rd / "plan.json", grp, len(tables))


if __name__ == "__main__":
    main()
