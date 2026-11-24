"""Evaluation entrypoint (one YAML experiment config).

  # CPU replay smoke (no simulator): routes one recorded serving run through the full harness
  python -m crossbot.roboharness.run_eval --config configs/roboharness/smoke_replay.yaml
  # BEHAVIOR six tasks (inside the `behavior` conda env, RLC policy server running)
  python -m crossbot.roboharness.run_eval --config configs/roboharness/behavior_six.yaml
  # Isaac coffee_lab: writes the policy-config JSON and the multitable command (--launch runs it)
  python -m crossbot.roboharness.run_eval --config configs/roboharness/coffee_isaac.yaml [--launch]

Metrics: SR = binary task success, PS = progress score (coffee: verified skills / 4; BEHAVIOR: benchmark q-score),
per task, mean over tasks (paper Table 5 style). Every result row records agent kind, encoder kind and config hash.
"""
from __future__ import annotations
import argparse, hashlib, json, os, shlex, subprocess, time
from pathlib import Path
from typing import Any, Dict, List

from .config import ROOT, load_config, resolve


def _hash(cfg):
    return hashlib.sha256(json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}, sort_keys=True, default=str).encode()).hexdigest()[:12]


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by = {}
    for r in rows:
        by.setdefault(r["task"], []).append(r)
    per = {t: {"n": len(v), "SR": sum(x["success"] for x in v) / len(v), "PS": sum(x["progress_score"] for x in v) / len(v)} for t, v in by.items()}
    return {"per_task": per, "SR_mean": sum(p["SR"] for p in per.values()) / max(len(per), 1),
            "PS_mean": sum(p["PS"] for p in per.values()) / max(len(per), 1), "episodes": len(rows)}


def evaluate(cfg: Dict[str, Any], split: str = "test", save_state: bool = False) -> Dict[str, Any]:
    from .orchestrator import RoboHarness
    run_dir = resolve(cfg.get("run_dir", "runs/roboharness")) / f"{cfg.get('name', 'exp')}_{split}_{time.strftime('%Y%m%d_%H%M%S')}"
    kind = cfg["env"]["kind"]; rows = []
    label = cfg.get("label", "smoke" if kind == "coffee_replay" else "eval")
    if kind == "coffee_replay":
        from .envs.replay import ReplayCoffeeEnv
        from .envs.lerobot_data import runs_of
        env = ReplayCoffeeEnv(cfg["env"]["dataset_root"])
        h = RoboHarness.from_config(cfg, env, run_dir, ROOT)
        runs = runs_of(env.data.split, cfg["env"].get("split", "val_all"))[: int(cfg["env"].get("n_runs", 1))]
        for i, run in enumerate(runs):
            rows.append(h.run_episode({"id": f"replay{i:03d}", "task": "serve_coffee_open_cup", "episodes": run}))
    elif kind == "behavior":
        from .envs.behavior import BehaviorEnv, SIX_TASKS
        for tid in cfg["env"]["task_ids"]:
            ecfg = dict(cfg["env"], task_name=SIX_TASKS[int(tid)])
            env = BehaviorEnv(ecfg)
            h = RoboHarness.from_config(cfg, env, run_dir / f"task{int(tid):02d}", ROOT)    # retention only within a task
            for inst in cfg["env"]["instances"][split]:
                rows.append(h.run_episode({"id": f"t{tid}_i{inst}", "task": SIX_TASKS[int(tid)], "instance_id": int(inst)}))
            if save_state:
                h.save_state()
            env.close()
        save_state = False
    else:
        raise ValueError(f"evaluate() handles coffee_replay and behavior; use --launch for {kind}")
    if save_state:
        h.save_state()
    res = {"label": label, "split": split, "config_hash": _hash(cfg), "config": cfg.get("_config_path"), "run_dir": str(run_dir),
           "summary": summarize(rows), "rows": rows}
    (run_dir / "results.json").write_text(json.dumps(res, indent=1, default=str))
    return res


def coffee_command(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Policy-config JSON + multitable command for the Isaac coffee_lab evaluation (same launch line as the ACT eval)."""
    run_dir = resolve(cfg.get("run_dir", "~/Dhruv/sim-eval/roboharness")) / f"{cfg.get('name', 'coffee')}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    pc = {"runner": "roboharness", "config": cfg["_config_path"], "run_dir": str(run_dir)}
    (run_dir / "policy_config.json").write_text(json.dumps(pc, indent=1))
    e = cfg["env"]; envs = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in (e.get("env_vars") or {}).items())
    cmd = (f"cd {ROOT} && {envs} ./isaac.sh tools/datagen/multitable.py --stage batch --table-plan {e['table_plan']} "
           f"--layouts {e['layouts']} --port {e.get('planner_port', 18735)} --planner-host {e.get('planner_host', '100.104.2.79')} "
           f"--physics cpu --hold-s 2 --then-tray --open-cup --policy-config {run_dir / 'policy_config.json'} --out {run_dir / 'isaac'}")
    return {"run_dir": str(run_dir), "policy_config": pc, "command": cmd}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True); ap.add_argument("--split", default="test")
    ap.add_argument("--launch", action="store_true", help="coffee_isaac: run the multitable command (long simulation)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if cfg["env"]["kind"] == "coffee_isaac":
        out = coffee_command(cfg); print(json.dumps(out, indent=1))
        if a.launch:
            log = Path(out["run_dir"]) / "isaac.log"
            subprocess.Popen(f"setsid nohup bash -c {shlex.quote(out['command'])} < /dev/null > {log} 2>&1 &", shell=True)
            print(json.dumps({"launched": True, "log": str(log)}))
        return
    res = evaluate(cfg, a.split)
    print(json.dumps({"summary": res["summary"], "run_dir": res["run_dir"], "label": res["label"]}, indent=1))


if __name__ == "__main__":
    main()
