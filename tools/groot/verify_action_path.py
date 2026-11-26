"""Model-free check of the GR00T rollout adapter's action path on held-out episodes.

For every held-out row t (with a full 16-step future), the ground-truth targets are encoded exactly as in training
(StateActionProcessor.apply_action: relative left arm a[t+k]-q[t], absolute gripper, train statistics, percentile/min-max
normalisation, clipping) to stand in for a perfect model output. That array goes through the UNMODIFIED
Gr00tN1d7Processor.decode_action source (extracted from the installed Isaac-GR00T file, no torch needed) and then through
tools/groot/adapter_core.ChunkQueue, exactly as tools/eval/groot_server.py does. The commands the adapter would send at each
tick are compared with the recorded commanded targets. Rows whose chunk element lies outside the training
min/max (relative arm) or q01/q99 (gripper) are reported separately: there the normalised model output is clipped by design. Also checks key names, shapes and action representations against
the training config, and a negative control that adds the state a second time.

  PYTHONPATH=<Isaac-GR00T 708617f> python tools/groot/verify_action_path.py --data <held-out dataset> [--execution-horizon 8]
"""
import argparse, ast, importlib.util, json, sys
from pathlib import Path
import numpy as np, pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "groot"))
import adapter_core as AC


def extract_decode_action(groot_root):
    f = Path(groot_root) / "gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py"
    tree = ast.parse(f.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "decode_action":
            node.returns = None
            for arg in node.args.args + node.args.kwonlyargs:
                arg.annotation = None
            mod = ast.Module(body=[node], type_ignores=[]); ns = {"np": np}
            exec(compile(mod, str(f), "exec"), ns)
            return ns["decode_action"], ast.get_source_segment(f.read_text(), node)
    raise SystemExit("decode_action not found")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--execution-horizon", type=int, default=8)
    ap.add_argument("--groot-root", default=None); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import gr00t
    groot_root = Path(a.groot_root or Path(gr00t.__file__).resolve().parents[1])
    spec = importlib.util.spec_from_file_location("crossbot_xarm_c2s_config", ROOT / "tools/groot/crossbot_xarm_c2s_config.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.data.types import ActionRepresentation, ActionType
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.state_action.state_action_processor import StateActionProcessor
    tag = EmbodimentTag.NEW_EMBODIMENT; mc = MODALITY_CONFIGS[tag.value]
    modj = json.loads((Path(a.data) / "meta/modality.json").read_text())
    contract = {
        "video_keys": list(mc["video"].modality_keys) == list(AC.CAMS) and all(modj["video"][c]["original_key"] == AC.DATASET_IMAGE_KEY[c] for c in AC.CAMS),
        "state_keys": list(mc["state"].modality_keys) == list(AC.STATE_GROUPS) and all([modj["state"][g]["start"], modj["state"][g]["end"]] == list(v) for g, v in AC.STATE_GROUPS.items()),
        "action_keys": list(mc["action"].modality_keys) == list(AC.ACTION_GROUPS) and all([modj["action"][g]["start"], modj["action"][g]["end"]] == list(v) for g, v in AC.ACTION_GROUPS.items()),
        "action_reps": [(c.rep, c.type) for c in mc["action"].action_configs] == [(ActionRepresentation.RELATIVE, ActionType.NON_EEF), (ActionRepresentation.ABSOLUTE, ActionType.NON_EEF)],
        "horizon_16": list(mc["action"].delta_indices) == list(range(16)) and list(mc["state"].delta_indices) == [0] and list(mc["video"].delta_indices) == [0],
        "language_key": list(mc["language"].modality_keys) == [AC.LANG_KEY],
        "task_string": json.loads((Path(a.data) / "meta/tasks.jsonl").read_text().splitlines()[0])["task"] == AC.TASK,
    }
    obs = AC.to_groot_obs({c: np.zeros(AC.IMG_SHAPE, np.uint8) for c in AC.CAMS}, np.arange(16, dtype=np.float32), AC.TASK)
    contract["obs_shapes"] = all(obs["video"][c].shape == (1, 1) + AC.IMG_SHAPE and obs["video"][c].dtype == np.uint8 for c in AC.CAMS) and \
        all(obs["state"][g].shape == (1, 1, b - s) and obs["state"][g].dtype == np.float32 for g, (s, b) in AC.STATE_GROUPS.items()) and \
        obs["state"]["right_arm"][0, 0, 0] == 8.0 and obs["language"][AC.LANG_KEY] == [[AC.TASK]]
    stats = LeRobotEpisodeLoader(a.data, {k: mc[k] for k in ("state", "action")}).get_dataset_statistics()
    sap = StateActionProcessor({tag.value: mc}, {tag.value: stats}, use_percentiles=True, clip_outliers=True, apply_sincos_state_encoding=False, use_relative_action=True)
    decode_action, dsrc = extract_decode_action(groot_root)
    class Stand:   # attributes decode_action reads on the real processor
        modality_configs = {tag.value: mc}; state_action_processor = sap
    stand = Stand()
    errs = {"left_arm": [], "left_gripper": [], "right_held": []}; errs_all = []; nclip_rows = 0; neg = []; clipped = 0; total = 0; chunks = 0; rows = 0
    per_ep = []
    for f in sorted((Path(a.data) / "data/chunk-000").glob("episode_*.parquet")):
        t = pq.read_table(f); S = np.array(t.column("observation.state").to_pylist(), np.float32); A = np.array(t.column("action").to_pylist(), np.float32)
        n = len(S); Q = AC.ChunkQueue(a.execution_horizon); last = n - AC.HORIZON; CLIP = {}
        def infer(s, tt):
            nonlocal clipped, total
            st = {g: S[tt:tt + 1, lo:hi] for g, (lo, hi) in AC.STATE_GROUPS.items()}
            act = {"left_arm": A[tt:tt + 16, 0:7].copy(), "left_gripper": A[tt:tt + 16, 7:8].copy()}
            nrm = sap.apply_action(act, tag.value, state=st)
            p = sap.norm_params[tag.value]["action"]["left_arm"]
            raw = (act["left_arm"] - S[tt, 0:7] - p["min"]) / np.maximum(p["max"] - p["min"], 1e-8) * 2 - 1
            pg = sap.norm_params[tag.value]["action"]["left_gripper"]
            rawg = (act["left_gripper"] - pg["min"]) / np.maximum(pg["max"] - pg["min"], 1e-8) * 2 - 1
            CLIP[tt] = (np.abs(raw) > 1 + 1e-6).any(axis=1) | (np.abs(rawg) > 1 + 1e-6).any(axis=1)
            clipped += int((np.abs(raw) > 1 + 1e-6).sum()); total += raw.size
            pred = np.concatenate([nrm["left_arm"], nrm["left_gripper"]], axis=-1)[None]          # (1, 16, 8) model-output layout
            bstate = {g: v[None] for g, v in st.items()}                                          # (B, T, D) as Gr00tPolicy passes
            return decode_action(stand, pred, tag, bstate)
        e_ep = []
        for tt in range(0, last + 1):
            cmd = Q.next(S[tt], lambda s, tt=tt: infer(s, tt))
            if Q.q.__len__() == a.execution_horizon - 1:
                chunks += 1
            tc = tt - (tt % a.execution_horizon); flag = bool(CLIP[tc][tt - tc]); nclip_rows += flag
            if not flag:
                errs["left_arm"].append(np.abs(cmd[0:7] - A[tt, 0:7]).max()); errs["left_gripper"].append(abs(cmd[7] - A[tt, 7]))
            errs_all.append(np.abs(cmd[0:8] - A[tt, 0:8]).max())
            errs["right_held"].append(np.abs(cmd[8:16] - A[tt, 8:16]).max()); e_ep.append(np.abs(cmd[0:8] - A[tt, 0:8]).max())
            neg.append(np.abs((cmd[0:7] + S[tt - (tt % a.execution_horizon), 0:7]) - A[tt, 0:7]).max()); rows += 1
        per_ep.append({"file": f.name, "rows_checked": len(e_ep), "max_abs_err": float(np.max(e_ep)), "p99_abs_err": float(np.quantile(e_ep, 0.99))})
    q = lambda v, p: float(np.quantile(np.asarray(v), p))
    res = {"contract": contract, "contract_ok": all(contract.values()), "execution_horizon": a.execution_horizon, "rows_checked": rows,
           "unclipped_rows": len(errs["left_arm"]), "left_arm_abs_err_rad": {"median": q(errs["left_arm"], .5), "p99": q(errs["left_arm"], .99), "max": float(np.max(errs["left_arm"]))},
           "left_gripper_abs_err": {"median": q(errs["left_gripper"], .5), "p99": q(errs["left_gripper"], .99), "max": float(np.max(errs["left_gripper"]))},
           "right_held_vs_recorded_abs": {"median": q(errs["right_held"], .5), "max": float(np.max(errs["right_held"]))},
           "left_arm_values_outside_train_minmax": round(clipped / max(total, 1), 6),
           "rows_with_a_clipped_value": nclip_rows,
           "all_rows_abs_err_incl_clipping": {"median": q(errs_all, .5), "p99": q(errs_all, .99), "max": float(np.max(errs_all))},
           "negative_control_double_state_add_median_rad": q(neg, .5),
           "decode_action_source_sha256": __import__("hashlib").sha256(dsrc.encode()).hexdigest(), "episodes": per_ep}
    tol = 1e-4
    res["pass_unclipped_tol_1e-4"] = bool(res["contract_ok"] and float(np.max(errs["left_arm"])) < tol and float(np.max(errs["left_gripper"])) < tol)
    print(json.dumps({k: v for k, v in res.items() if k != "episodes"}, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
