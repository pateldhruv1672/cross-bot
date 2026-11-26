"""Build a multitable plan + harness config for manifest scenes.
  C5 (lookahead):  --scenes 60001 --mode C5 --imagination 3      table 0 real, tables 1..K imagination copies of the SAME scene
  C1/C4/C6:        --scenes 60001,60004,... --mode C4            one real table per scene (no imagination), run concurrently
  learned stages:  --enable act.s1 --force S1=act.s1 --policy-port 18792   (stage-isolated: expert prefix, learned stage)
C1 runs the scripted expert directly (launch.sh omits --harness-config). Fix knobs = the serve100 collection knobs."""
import argparse, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
FIX = {"grip_until_settled": True, "grip_hold_margin": 0.1, "approach_plans": 5, "approach_ok_sum_deg": 450, "retreat_retry": True, "clear_arm_a": True,
       "plan_retry": 3, "lift_slowdown": 3.0, "descend_fallback": True, "place_extra_dz": 0.004, "place_yaw_retry": True}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scenes", required=True); ap.add_argument("--mode", default="C4", choices=["C1", "C2", "C3", "C4", "C5", "C6"])
    ap.add_argument("--imagination", type=int, default=3); ap.add_argument("--run-dir", required=True); ap.add_argument("--no-critic", action="store_true")
    ap.add_argument("--enable", default="", help="extra components to enable, comma list (e.g. act.s1)")
    ap.add_argument("--force", default="", help="stage=component, comma list (e.g. S1=act.s1)")
    ap.add_argument("--stop-after", default="", help="stage-isolated: end the episode after this stage (e.g. S1)")
    ap.add_argument("--policy-ports-per-table", action="store_true", help="real table n uses policy server port policy_port + n")
    ap.add_argument("--group", default="", help="label for scenes outside the held-out manifest (e.g. train_scene_check: indices of TRAINING collection runs, never a result)")
    ap.add_argument("--policy-port", type=int, default=0); ap.add_argument("--authkey-file", default="~/Dhruv/sim-eval/policy_server.key")
    a = ap.parse_args(); man = json.loads((ROOT / "docs/eval/northstar/heldout_manifest.json").read_text())
    scenes = [int(s) for s in a.scenes.split(",")]
    if a.mode == "C5" and len(scenes) != 1:
        raise SystemExit("C5 runs one scene per launch (imagination tables copy it)")
    grp = {s: next((g for g, rows in man["groups"].items() if any(r["index"] == s for r in rows)), a.group or None) for s in scenes}
    if None in grp.values():
        raise SystemExit(f"scene not in the manifest and no --group given: {grp}")
    if a.group and any(g != a.group for g in grp.values()):
        raise SystemExit(f"--group given but some scenes are manifest scenes: {grp}")
    tables = []
    for s in scenes:
        row = {"layout": "L0", "task": "cup_place", "variant": "make_coffee", "index": s, "fill": None, "scale": 1.0, "fix": FIX}
        tables.append(dict(row, label=f"{a.mode} {grp[s]} {s} real", role="real"))
        if a.mode == "C5":
            tables += [dict(row, label=f"{a.mode} {grp[s]} {s} imagination {k}", role="imagination") for k in range(1, a.imagination + 1)]
    rd = Path(a.run_dir); rd.mkdir(parents=True, exist_ok=True)
    (rd / "plan.json").write_text(json.dumps({"batch": 0, "note": f"North Star {a.mode}, manifest scenes {scenes}", "tables": tables}, indent=1))
    offs = [[0.0, 0.0], [0.015, 0.0], [-0.015, 0.0], [0.0, 0.015], [0.0, -0.015]][: max(1, a.imagination)]
    real_idx = [i for i, t in enumerate(tables) if t["role"] == "real"]
    enabled = ["expert.to_spout", "expert.press", "expert.from_spout", "expert.to_tray"] + [c for c in a.enable.split(",") if c]
    force = dict(kv.split("=") for kv in a.force.split(",") if kv)
    servers = {c: {"port": a.policy_port, "authkey_file": a.authkey_file} for c in enabled if not c.startswith("expert.")}
    ppt = {}
    if a.policy_ports_per_table:
        for n_, i in enumerate(real_idx):
            ppt[str(i)] = a.policy_port + n_
    cfg = {"mode": a.mode, "policy_port_by_table": ppt, "out_dir": str(rd.resolve()), "scenes": scenes, "scene_group": grp[scenes[0]],
           "scene_groups": {str(i): grp[tables[i]["index"]] for i in real_idx}, "cards": "tools/eval/northstar/cards.json",
           "enabled_components": enabled, "force": force, "policy_servers": servers, "recovery": a.mode not in ("C1", "C2", "C3"), "stop_after": a.stop_after or None,
           "lookahead": {"handover_offsets_m": offs, "critic": not a.no_critic, "max_wait_sim_s": 300}}
    (rd / "harness.json").write_text(json.dumps(cfg, indent=1)); print(rd / "plan.json", grp, len(tables))


if __name__ == "__main__":
    main()
