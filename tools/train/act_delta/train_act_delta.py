"""Train LeRobot ACT with the delta-state action target (tools/eval/act_delta.py). Identical to `lerobot-train`
(same CLI arguments, same LeRobot 0.7.0 training loop) except:
  1. the training dataset returns action chunks as action[t+k] - state[t] on the arm joints (grippers absolute),
     transformed at load time (the dataset on disk is unchanged);
  2. the action normalization statistics are replaced by delta statistics from --crossbot.delta_stats (computed on the
     training episodes only by make_delta_stats.py); state statistics unchanged;
  3. every saved checkpoint gets crossbot_action_space.json in its pretrained_model directory, which inference uses to
     add the chunk-start state back.
Optional data fix (2026-11-25, act_delta.py): --crossbot.fix_stats=<make_fix_stats.py json> canonicalises the arm-joint
state (and replaces state statistics); --crossbot.state_noise=<rad> perturbs the training state; --crossbot.tail_frames=T
--crossbot.tail_repeat=R oversample the end of every training episode; idle-arm state masking is on unless --crossbot.idle_mask=0. Held-out validation uses canonical state, no noise.
Usage: python train_act_delta.py --crossbot.delta_stats=<json> <usual lerobot-train arguments>"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "eval")))      # repo layout: tools/eval/act_delta.py


def main():
    if os.environ.get("CROSSBOT_MP_SPAWN") == "1":       # Linux smoke test of the Windows (spawn) DataLoader path
        import torch.multiprocessing as mp
        mp.set_start_method("spawn", force=True)
    import act_delta as AD
    args = [a for a in sys.argv[1:] if not a.startswith("--crossbot.")]
    opt = dict(a[len("--crossbot."):].split("=", 1) for a in sys.argv[1:] if a.startswith("--crossbot."))
    stats_js = json.load(open(opt["delta_stats"], encoding="utf-8"))
    assert stats_js["delta_state_index"] == AD.DELTA_STATE_INDEX, "stats computed for another delta_state_index"
    delta_stats = AD.stats_from_json(stats_js["action_delta_state"])
    info = {"target": "delta_state", "delta_state_index": AD.DELTA_STATE_INDEX, "chunk": stats_js["chunk"],
            "stats_file": os.path.basename(opt["delta_stats"]), "stats_episodes": stats_js["episodes"],
            "stats_sha256": stats_js.get("sha256_of_inputs"), "convention": "tools/wam/action_space.py delta_state (crossbot/wam)",
            "decode": "absolute = unnormalized prediction + state at the chunk start on delta dims"}
    fix = json.load(open(opt["fix_stats"], encoding="utf-8")) if opt.get("fix_stats") else None
    noise = float(opt.get("state_noise", 0)); tail_t, tail_r = int(opt.get("tail_frames", 0)), int(opt.get("tail_repeat", 0))
    if fix:
        idle = fix.get("idle_mask") if opt.get("idle_mask", "1") == "1" else None
        info["state_canon"] = {"centers": fix["centers"], "idle_mask": idle, "stats_file": os.path.basename(opt["fix_stats"]), "split_sha256": fix.get("split_sha256"),
                               "rule": "model state = c + wrap(q - c) on arm joints; decode anchor = raw state"}
        info["train_fix"] = {"state_noise_rad": noise, "tail_frames": tail_t, "tail_repeat": tail_r}
    import lerobot.scripts.lerobot_train as LT
    from lerobot.utils.constants import PRETRAINED_MODEL_DIR
    orig_make, orig_save = LT.make_train_eval_datasets, LT.save_checkpoint

    def make(cfg):
        val = opt.get("val_episodes")
        if val:          # explicit held-out episodes for eval loss (LeRobot's eval_split would take them out of training)
            cfg.dataset.eval_split = 0.0
        ds, ev = orig_make(cfg)
        if val:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
            from lerobot.datasets.factory import resolve_delta_timestamps
            ve = json.load(open(val, encoding="utf-8"))["val_episodes"]
            ev = LeRobotDataset(cfg.dataset.repo_id, root=cfg.dataset.root, episodes=ve,
                                delta_timestamps=resolve_delta_timestamps(cfg.trainable_config, ds.meta, cfg.rename_map),
                                revision=cfg.dataset.revision, video_backend=cfg.dataset.video_backend, return_uint8=True,
                                tolerance_s=cfg.tolerance_s)
            print(json.dumps({"crossbot_val": "held-out eval dataset", "episodes": len(ve), "frames": len(ev)}), flush=True)
        AD.make_delta(ds, delta_stats)
        if ev is not None:
            AD.make_delta(ev, delta_stats)
        if fix:
            AD.make_fix(ds, fix["centers"], fix["state_stats"], noise, idle)
            if ev is not None:
                AD.make_fix(ev, fix["centers"], fix["state_stats"], 0.0, idle)
            print(json.dumps({"crossbot_fix": "state canonicalised", "state_noise": noise, "tail": [tail_t, tail_r]}), flush=True)
        print(json.dumps({"crossbot_delta": "dataset wrapped", "class": type(ds).__name__,
                          "action_mean": [round(float(v), 4) for v in ds.meta.stats["action"]["mean"]]}), flush=True)
        return ds, ev

    def save(**kw):
        out = orig_save(**kw)
        AD.write_sidecar(os.path.join(str(kw["checkpoint_dir"]), PRETRAINED_MODEL_DIR), info)
        return out

    LT.make_train_eval_datasets, LT.save_checkpoint = make, save
    if tail_t > 0 and tail_r > 0:
        LT.EpisodeAwareSampler = AD.tail_sampler_class(LT.EpisodeAwareSampler, tail_t, tail_r)
    sys.argv = [sys.argv[0]] + args
    LT.main()


if __name__ == "__main__":          # spawn workers re-import this file as __mp_main__; they must not start training
    main()
