"""Build jobs.json for trainq2.py from experiments.json (the single training config). Run after editing the config:
    python3 make_jobs.py            (writes jobs.json atomically; jobs already in status.json keep their state)"""
import json, os
H = os.path.dirname(os.path.abspath(__file__)); X = json.load(open(f"{H}/experiments.json"))
D = X["dataset"]; O = X["out_root"]; E = os.path.expanduser("~/Dhruv/envs/lerobot/bin/lerobot-train")
S = json.load(open(os.path.join(D["root"], "split.json")))
eps = lambda l: "[" + ",".join(str(x) for x in sorted(l)) + "]"
base = ["--policy.push_to_hub=false", "--policy.device=cuda", f"--dataset.root={D['root']}", f"--dataset.repo_id={D['repo_id']}",
        "--trackio.enable=false", f"--seed={X['seed']}", "--log_freq=50"]
J = {}
A = X["act"]
for k, t in enumerate(S["tasks"], 1):
    J[f"act_s{k}"] = {"est_gib": 12, "task": t, "cmd": [E, "--policy.type=act", f"--dataset.episodes={eps(S['per_task'][t]['train'])}", f"--output_dir={O}/act_s{k}",
        f"--steps={A['steps']}", f"--batch_size={A['batch_size']}", f"--save_freq={A['save_freq']}", f"--num_workers={A['num_workers']}"] + base}
L = X["lora_common"]
for m in ("smolvla_lora", "pi05_lora"):
    c = X[m]; steps = L["samples"] // c["batch_size"]
    def cmd(name, n, save):
        return [E, f"--policy.path={c['path']}", f"--peft.r={L['r']}", f"--peft.lora_alpha={L['lora_alpha']}",
                f"--policy.scheduler_decay_steps={n}", f"--rename_map={json.dumps(c['rename_map'])}", f"--dataset.episodes={eps(S['train_all'])}",
                f"--output_dir={O}/{name}", f"--steps={n}", f"--batch_size={c['batch_size']}", f"--save_freq={save}", f"--num_workers={L['num_workers']}"] + c["extra"] + base
    J[m + "_smoke"] = {"est_gib": 30, "cmd": cmd(m + "_smoke", L["smoke_steps"], L["smoke_steps"]), "purpose": "LoRA config + save/reload check before the full run"}
    J[m] = {"est_gib": 30, "after": m + "_smoke", "cmd": cmd(m, steps, L["save_freq"]), "budget": {"steps": steps, "batch_size": c["batch_size"], "samples": steps * c["batch_size"]}}
jobs = [dict(name=n, **J[n]) for n in X["order"]]
tmp = f"{H}/jobs.json.tmp"; json.dump(jobs, open(tmp, "w"), indent=1); os.replace(tmp, f"{H}/jobs.json")
print(json.dumps([(j["name"], j.get("after"), j.get("budget")) for j in jobs]))
