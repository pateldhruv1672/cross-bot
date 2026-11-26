"""Config-driven LiLa-WAM training for Cross-Bot (xArm-7 coffee skills, G1 tray delivery).

Uses the upstream model, loss and data pipeline (github.com/teee000/LiLa-WAM) and adds what our runs need:
  * the authors' two-stage learning-rate recipe in one process: stage 1 (2e-4 -> cosine) then stage 2 with a fresh
    optimizer at 4e-5 (their README: restart the optimizer/scheduler, load only weights), both cosine-decayed,
    linear warm-up at the start of stage 1
  * fp32 master weights with bf16 autocast (upstream casts the trainable action model itself to bf16)
  * EMA of the trainable weights (inference checkpoints use the EMA)
  * per-epoch validation on the held-out split: flow-matching loss (fixed noise) and sampled-chunk error in
    joint units (10-step ODE, the same sampler as inference)
  * resumable checkpoints, metrics.jsonl / status.json (steps/s, peak memory, ETA), smoke mode
Run:  python tools/wam/train_lila.py --config tools/wam/configs/xarm_serve100.yaml [--smoke] [--resume <run>/last.pt]
"""
import argparse, copy, json, math, os, sys, time
import numpy as np, torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lila_data import make_dataset, make_cached_dataset, collate_fn, LILA_ROOT  # noqa: E402
from models.model_runner import ModelFactory, VLAWrapper  # noqa: E402  (upstream, path set by lila_data)
from models.vla_model_fm import calc_flow_matching_loss  # noqa: E402
from action_space import ActionSpace  # noqa: E402
from train import build_train_config_from_yaml  # noqa: E402


class CachedVLAWrapper(VLAWrapper):
    """Upstream VLAWrapper whose frozen-DINOv3 outputs may come precomputed in the batch (dino_cached /
    future_cached, raw bf16 bits), and whose action target / normalization may follow tools/wam/action_space.py
    (`space`; None = upstream absolute actions with min-max, computed exactly as upstream). Same loss call as upstream."""
    space = None

    def vision_from_batch(self, batch):
        if "dino_cached" in batch:
            f = batch["dino_cached"].to(self.device, non_blocking=True).view(torch.bfloat16)
            return [f[:, i] for i in range(f.shape[1])]
        return self.get_vision_features(batch["pixel_values"])

    def norm_state_(self, q):
        return self.normalize_state(q) if self.space is None else self.space.norm_state(q.float()).to(q.dtype)

    def encode_(self, a, q):
        return self.normalize_action(a) if self.space is None else self.space.encode(a.float(), q.float()).to(a.dtype)

    def decode_(self, x, q):
        return self.denormalize_action(x) if self.space is None else self.space.decode(x.float(), q.float())

    def forward(self, batch):
        if "dino_cached" not in batch and self.space is None:
            return super().forward(batch)
        feats = self.vision_from_batch(batch)
        q = batch["state"].to(self.device, self.dtype)
        q = q.unsqueeze(1) if q.dim() == 2 else q
        x1 = self.encode_(batch["action_sequence"].to(self.device, self.dtype), q)
        qn = self.norm_state_(q)
        tc = batch.get("task_cond"); tc = tc.to(self.device, self.dtype) if tc is not None else None
        fut = None
        if self.use_future_feat:
            if "future_cached" in batch:
                fut = batch["future_cached"].to(self.device, non_blocking=True).view(torch.bfloat16)
            elif batch.get("future_pixel_values") is not None:
                fut = self.get_future_target_features(batch["future_pixel_values"])
        return calc_flow_matching_loss(self.action_model, x1=x1, dino_features_list=feats, qpos_history=qn, task_cond=tc,
                                       time_sampler=self.time_sampler, time_mu=self.time_mu, time_sigma=self.time_sigma,
                                       use_velocity_weighting=self.use_vel_weight, alpha=self.vel_weight_alpha, sigma=self.vel_weight_sigma,
                                       future_feat_target=fut, use_future_feat=self.use_future_feat, lambda_future_feat=self.lambda_future_feat)


def mem_snapshot():
    """Host memory of this training process tree (main + loader workers) from /proc, in GB, and MemAvailable."""
    me = os.getpid(); kids = {me}
    try:
        for p in os.listdir("/proc"):
            if p.isdigit():
                try:
                    with open(f"/proc/{p}/stat") as f:
                        ppid = int(f.read().rsplit(")", 1)[1].split()[1])
                    if ppid == me:
                        kids.add(int(p))
                except Exception:
                    pass
    except Exception:
        pass
    anon = shm = 0
    for p in kids:
        try:
            for line in open(f"/proc/{p}/status"):
                if line.startswith("RssAnon:"):
                    anon += int(line.split()[1])
                elif line.startswith("RssShmem:"):
                    shm += int(line.split()[1])
        except Exception:
            pass
    avail = 0
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            avail = int(line.split()[1])
    g = 2 ** 20
    return {"rss_anon_gb": round(anon / g, 2), "rss_shmem_gb": round(shm / g, 2), "procs": len(kids), "mem_available_gb": round(avail / g, 1)}


def lr_lambda_factory(total, warmup, lr, lr_min):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        p = min(1.0, (step - warmup) / max(1, total - warmup))
        return (lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * p))) / lr
    return f


class EMA:
    def __init__(self, model, decay):
        self.decay = decay; self.n = 0
        self.shadow = {k: v.detach().float().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        self.n += 1; d = min(self.decay, (1 + self.n) / (10 + self.n))
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1 - d)
            else:
                self.shadow[k].copy_(v)


@torch.no_grad()
def sample_chunk(wrapper, action_model, batch, steps, gen):
    """Same Euler flow-matching sampler as upstream robotwin_infer.RobotWinInference._predict_chunk (batched)."""
    dev, dt_ = wrapper.device, wrapper.dtype
    q = batch["state"].to(dev, dt_)
    q = q.unsqueeze(1) if q.dim() == 2 else q
    feats = wrapper.vision_from_batch(batch)
    tc = batch.get("task_cond"); tc = tc.to(dev, dt_) if tc is not None else None
    B, L, D = batch["action_sequence"].shape
    x = torch.randn((B, L, D), device=dev, generator=gen).to(dt_)
    ts = torch.linspace(0, 1, steps + 1, device=dev)
    with torch.autocast("cuda", dtype=dt_):
        for i in range(steps):
            v = action_model(t=ts[i].expand(B), noisy_actions=x, qpos_history=wrapper.norm_state_(q), dino_features_list=feats, task_cond=tc)["final_pred"]
            x = x + v.to(dt_) * (ts[i + 1] - ts[i])
    return wrapper.decode_(x.float(), q)


def evaluate(wrapper, action_model, loader, n_batches, n_sample_batches, steps, exec_h, groups):
    action_model.eval()
    cpu_state = torch.get_rng_state(); cuda_state = torch.cuda.get_rng_state()
    torch.manual_seed(1234); gen = torch.Generator(device="cuda").manual_seed(1234)
    fl, ff, errs, hold = [], [], [], []
    for bi, batch in enumerate(loader):
        if bi >= max(n_batches, n_sample_batches):
            break
        if batch is None:
            continue
        if bi < n_batches:
            with torch.no_grad(), torch.autocast("cuda", dtype=wrapper.dtype):
                loss, info = wrapper(batch)
            fl.append(info["loss_mse"]); ff.append(info.get("loss_future_feat", 0.0))
        if bi < n_sample_batches:
            pred = sample_chunk(wrapper, action_model, batch, steps, gen)[:, :exec_h]
            gt = batch["action_sequence"][:, :exec_h].to(pred.device).float()
            m = batch["action_mask"][:, :exec_h].to(pred.device).float().unsqueeze(-1)
            errs.append(((pred - gt).abs() * m).sum((0, 1)).cpu().numpy() / max(1.0, float(m.sum())))
            s0 = batch["state"].to(pred.device).float().reshape(gt.shape[0], 1, -1)
            if s0.shape[-1] == gt.shape[-1]:   # hold-position baseline (action = current state), xArm
                hb = s0.expand_as(gt)
            else:
                # state and action differ (G1): joints with a state counterpart (action_space.delta_state_index) hold
                # the measured position s[t]; command dims without one (hand commands, base velocity) repeat the
                # current command a[t]. That part is optimistic: it knows a[t], so its k=0 error is zero.
                hb = gt[:, :1].expand_as(gt).clone()
                didx = hold_index(wrapper, gt.shape[-1])
                if didx is not None:
                    jm = didx >= 0
                    hb[..., jm] = s0[..., didx[jm]].expand(-1, gt.shape[1], -1)
            hold.append(((hb - gt).abs() * m).sum((0, 1)).cpu().numpy() / max(1.0, float(m.sum())))
    torch.set_rng_state(cpu_state); torch.cuda.set_rng_state(cuda_state)
    action_model.train()
    e = np.mean(errs, 0) if errs else None
    out = {"val_flow_mse": float(np.mean(fl)) if fl else None, "val_future_feat": float(np.mean(ff)) if ff else None}
    if e is not None:
        out["val_l1_exec_per_dim"] = [round(float(x), 5) for x in e]
        out["val_l1_exec_mean"] = float(e.mean())
        for g, idx in groups.items():
            out[f"val_l1_exec_{g}"] = float(e[idx].mean())
    if hold:
        h = np.mean(hold, 0)
        out["val_l1_exec_hold_baseline_mean"] = float(h.mean())
        out["val_l1_exec_hold_per_dim"] = [round(float(x), 5) for x in h]
        for g, idx in groups.items():
            out[f"val_l1_exec_hold_{g}"] = float(h[idx].mean())
    return out


def hold_index(wrapper, action_dim):
    """Per action dim, the state dim holding its measured position (or -1), from action_space.delta_state_index."""
    sp_ = getattr(wrapper, "space", None)
    if sp_ is not None and len(sp_.didx) == action_dim:
        return sp_.didx.to(wrapper.device)
    return getattr(wrapper, "hold_didx", None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--resume", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny run: few episodes/steps, save+reload+inference check")
    ap.add_argument("--run-dir", default=None)
    a = ap.parse_args()
    cfg = OmegaConf.load(a.config)
    R = cfg.run; T = cfg.training; E = cfg.eval
    smoke = a.smoke
    run_dir = a.run_dir or os.path.join(os.path.expanduser(R.out_root), R.name + ("_smoke" if smoke else ""))
    if a.resume:
        run_dir = os.path.dirname(os.path.abspath(a.resume))
    os.makedirs(run_dir, exist_ok=True)
    OmegaConf.save(cfg, os.path.join(run_dir, "config.yaml"))
    torch.manual_seed(int(R.seed)); np.random.seed(int(R.seed))
    dev = torch.device("cuda"); dtype = torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

    max_eps = int(cfg.smoke.max_episodes) if smoke else 0
    froot = cfg.dataset.get("feature_root", None)
    if froot:   # precomputed frozen-DINOv3 features (tools/wam/precompute_dino_features.py)
        train_ds = make_cached_dataset(cfg, cfg.dataset.dataset_dir, os.path.join(froot, "train"), val=False, max_episodes=max_eps)
        val_ds = make_cached_dataset(cfg, cfg.dataset.val_dir, os.path.join(froot, "val"), val=True, max_episodes=max_eps)
    else:
        train_ds = make_dataset(cfg, os.path.expanduser(cfg.dataset.dataset_dir), val=False, max_episodes=max_eps)
        val_ds = make_dataset(cfg, os.path.expanduser(cfg.dataset.val_dir), val=True, max_episodes=max_eps)
    bs = int(cfg.smoke.batch_size) if smoke else int(T.batch_size)
    # Loader memory. Every batch a worker prepares sits in shared memory until the main process takes it:
    # in flight = num_workers * prefetch_factor batches (plus a pinned copy with pin_memory). With cached DINOv3
    # features a sample is ~3.6 MB, so batch 128 = ~0.46 GB per batch; the first full run (12 workers x prefetch 4
    # = 48 batches, ~22 GB shared memory, plus pinned copies) was OOM-killed before step 1 (2026-11-24 07:15).
    # On the GB10 host and GPU share one memory, so pinning only duplicates batches: pin_memory defaults to off.
    nw = int(cfg.system.num_workers); pf = int(cfg.system.get("prefetch_factor", 2))
    pin = bool(cfg.system.get("pin_memory", False)); vnw = int(cfg.system.get("val_num_workers", 2))
    train_dl = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=pin, collate_fn=collate_fn,
                          drop_last=True, persistent_workers=nw > 0, prefetch_factor=pf if nw else None)
    g = torch.Generator(); g.manual_seed(0)
    val_dl = DataLoader(val_ds, batch_size=bs, shuffle=True, generator=g, num_workers=vnw, collate_fn=collate_fn, drop_last=False,
                        prefetch_factor=pf if vnw else None)
    sample_mb = sum(v.numel() * v.element_size() for v in train_ds[0].values() if torch.is_tensor(v)) / 2 ** 20
    inflight_gb = round(sample_mb * bs * nw * pf * (2 if pin else 1) / 1024, 2)

    vision, dino_h, n_reg, patch = ModelFactory.create_vision_encoder(os.path.expanduser(cfg.model.vision_encoder.checkpoint_path), dtype, dev)
    feat_layers = list(cfg.model.vision_encoder.feat_layers)
    tc_dim = dino_h if cfg.model.get("use_task_cond", False) else None
    am = ModelFactory.create_action_model(cfg, dino_hidden_size=dino_h, num_dino_layers=len(feat_layers), task_cond_dim=tc_dim, patch_size=patch)
    am.to(dev)   # fp32 master weights; bf16 autocast below
    ff = cfg.model.get("future_feat", {})
    wrapper = CachedVLAWrapper(vision_encoder=vision, action_model=am, time_sampler=T.time_sampler, feat_layers=feat_layers,
                         include_cls_register=cfg.model.vision_encoder.include_cls_register, num_register_tokens=n_reg,
                         device=dev, dtype=dtype, norm_stats_path=os.path.expanduser(cfg.dataset.norm_stats_path),
                         train_config=build_train_config_from_yaml(cfg), future_feat_target_layer=ff.get("target_layer", -1) if ff else -1)
    asp = cfg.get("action_space", None)
    if asp and asp.get("delta_state_index", None) is not None and len(asp.delta_state_index) == int(cfg.common.action_dim):
        wrapper.hold_didx = torch.tensor(list(asp.delta_state_index), dtype=torch.long, device=dev)
    if asp and not (str(asp.get("target", "absolute")) == "absolute" and str(asp.get("norm", "minmax")) == "minmax"):
        wrapper.space = ActionSpace(cfg, os.path.expanduser(cfg.dataset.norm_stats_path))
    n_train = sum(p.numel() for p in am.parameters() if p.requires_grad); n_vis = sum(p.numel() for p in vision.parameters())
    ema = EMA(am, float(T.ema_decay))

    stages = [dict(s) for s in T.stages]
    steps_per_epoch = len(train_dl)
    if smoke:
        for s in stages:
            s["max_steps"] = int(cfg.smoke.steps_per_stage)
    plan = [min(int(s["epochs"]) * steps_per_epoch, s.get("max_steps", 10 ** 12)) for s in stages]
    total_steps = sum(plan)
    groups = {k: list(v) for k, v in OmegaConf.to_container(cfg.eval.dim_groups, resolve=True).items()}
    exec_h = int(cfg.common.action_execution_horizon); nsteps = int(cfg.common.num_inference_steps)

    state = {"stage": 0, "stage_step": 0, "global_step": 0, "epoch": 0, "best": None}
    opt_state = sched_state = None
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        am.load_state_dict(ck["model_state_dict"]); ema.shadow = {k: v.to(dev) for k, v in ck["ema_state_dict"].items()}; ema.n = ck["ema_n"]
        state = ck["state"]; opt_state, sched_state = ck["optimizer_state_dict"], ck["scheduler_state_dict"]
    ema.shadow = {k: v.to(dev) for k, v in ema.shadow.items()}

    mf = open(os.path.join(run_dir, "metrics.jsonl"), "a")
    def log(d):
        d["t"] = time.time(); mf.write(json.dumps(d) + "\n"); mf.flush(); print(json.dumps(d), flush=True)
    log({"event": "start", "run_dir": run_dir, "smoke": smoke, "train_anchors": len(train_ds), "val_anchors": len(val_ds),
         "train_invalid_anchors": getattr(train_ds, "n_invalid_anchors", 0), "steps_per_epoch": steps_per_epoch, "plan_steps": plan,
         "batch": bs, "num_workers": nw, "prefetch_factor": pf, "pin_memory": pin, "sample_mb": round(sample_mb, 2),
         "loader_inflight_gb_est": inflight_gb, "mem": mem_snapshot(), "cached_features": bool(froot),
         "action_space": wrapper.space.describe() if wrapper.space is not None else "upstream absolute + minmax", "trainable_params": n_train, "frozen_vision_params": n_vis, "lila_root": LILA_ROOT, "torch": torch.__version__})

    def save(tag, extra=None):
        ck = {"model_state_dict": am.state_dict(), "ema_state_dict": {k: v.cpu() for k, v in ema.shadow.items()}, "ema_n": ema.n,
              "optimizer_state_dict": opt.state_dict(), "scheduler_state_dict": sched.state_dict(), "state": state,
              "config": OmegaConf.to_container(cfg, resolve=True)}
        torch.save(ck, os.path.join(run_dir, "last.pt.tmp")); os.replace(os.path.join(run_dir, "last.pt.tmp"), os.path.join(run_dir, "last.pt"))
        inf = {"model_state_dict": {k: v.cpu() for k, v in ema.shadow.items()}, "epoch": state["epoch"], "global_step": state["global_step"],
               "weights": "ema", **(extra or {})}
        torch.save(inf, os.path.join(run_dir, f"ema_{tag}.pt"))
        return os.path.join(run_dir, f"ema_{tag}.pt")

    t_start = time.time(); win_t = time.time(); win_n = 0; peak = {"rss_anon_gb": 0.0, "rss_shmem_gb": 0.0, "min_avail_gb": 1e9}
    for si in range(state["stage"], len(stages)):
        S = stages[si]
        opt = torch.optim.AdamW(am.parameters(), lr=float(S["lr"]), betas=tuple(T.betas), weight_decay=float(T.weight_decay))
        warm = int(T.warmup_steps) if si == 0 else 0
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(plan[si], warm, float(S["lr"]), float(S["lr_min"])))
        if opt_state is not None and si == state["stage"]:
            opt.load_state_dict(opt_state); sched.load_state_dict(sched_state); opt_state = None
        if state["stage"] != si:
            state.update(stage=si, stage_step=0)
        log({"event": "stage_start", "stage": S["name"], "lr": float(S["lr"]), "lr_min": float(S["lr_min"]), "steps": plan[si]})
        done_stage = state["stage_step"] >= plan[si]
        while not done_stage:
            torch.cuda.reset_peak_memory_stats()
            for batch in train_dl:
                if batch is None:
                    continue
                with torch.autocast("cuda", dtype=dtype):
                    loss, info = wrapper(batch)
                opt.zero_grad(set_to_none=True); loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(am.parameters(), float(T.grad_clip_norm))
                opt.step(); sched.step(); ema.update(am)
                state["stage_step"] += 1; state["global_step"] += 1; win_n += 1
                if state["global_step"] % int(T.log_every) == 0 or smoke:
                    now = time.time(); sps = win_n / max(1e-6, now - win_t); win_t, win_n = now, 0
                    left = total_steps - state["global_step"]
                    d = {"step": state["global_step"], "stage": S["name"], "epoch": state["epoch"], "loss": float(loss.item()),
                         "loss_mse": info["loss_mse"], "loss_future_feat": info.get("loss_future_feat", 0.0), "grad_norm": float(gn),
                         "lr": opt.param_groups[0]["lr"], "steps_per_s": round(sps, 3), "samples_per_s": round(sps * bs, 1),
                         "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "eta_h": round(left / max(sps, 1e-6) / 3600, 2)}
                    m = mem_snapshot(); d["mem"] = m
                    peak["rss_anon_gb"] = max(peak["rss_anon_gb"], m["rss_anon_gb"]); peak["rss_shmem_gb"] = max(peak["rss_shmem_gb"], m["rss_shmem_gb"])
                    peak["min_avail_gb"] = min(peak["min_avail_gb"], m["mem_available_gb"]); d["host_peak"] = dict(peak)
                    log(d)
                    json.dump({**d, "total_steps": total_steps, "run_dir": run_dir, "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
                              open(os.path.join(run_dir, "status.json"), "w"))
                if state["stage_step"] >= plan[si]:
                    done_stage = True; break
            state["epoch"] += 1
            ev = evaluate(wrapper, am, val_dl, int(cfg.smoke.eval_batches) if smoke else int(E.val_batches),
                          int(cfg.smoke.eval_batches) if smoke else int(E.sample_batches), nsteps, exec_h, groups)
            # EMA evaluation: swap weights in, evaluate, swap back
            raw = copy.deepcopy(am.state_dict()); am.load_state_dict(ema.shadow)
            ev_ema = evaluate(wrapper, am, val_dl, int(cfg.smoke.eval_batches) if smoke else int(E.val_batches),
                              int(cfg.smoke.eval_batches) if smoke else int(E.sample_batches), nsteps, exec_h, groups)
            am.load_state_dict(raw)
            tag = f"s{si + 1}_e{state['epoch']:03d}"
            path = save(tag, {"val": ev_ema})
            key = ev_ema.get("val_l1_exec_mean")
            if key is not None and (state["best"] is None or key < state["best"]["val_l1_exec_mean"]):
                state["best"] = {"val_l1_exec_mean": key, "ckpt": path, "epoch": state["epoch"]}
                torch.save(torch.load(path, weights_only=False), os.path.join(run_dir, "ema_best.pt"))
            log({"event": "epoch_end", "epoch": state["epoch"], "stage": S["name"], "step": state["global_step"], "raw": ev, "ema": ev_ema,
                 "ckpt": path, "best": state["best"], "elapsed_h": round((time.time() - t_start) / 3600, 3)})
        save(f"{S['name']}_end")
    log({"event": "done", "global_step": state["global_step"], "best": state["best"], "elapsed_h": round((time.time() - t_start) / 3600, 3)})
    json.dump({"state": "done", **state, "run_dir": run_dir}, open(os.path.join(run_dir, "status.json"), "w"))


if __name__ == "__main__":
    main()
