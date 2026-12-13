"""Train an OpenJEPA LeWM world model (github.com/honalele/OpenJEPA @ c6c11b7) on one Cross-Bot coffee skill.

Model: LeWM (ViT-tiny encoder, AdaLN causal predictor, SIGReg), trained from scratch; no pretrained weights.
Observation: bird's-eye RGB 224x224 (prepare.py). Action per plan step = FRAMESKIP recorded frames of
[acting-arm target - joint state (7), acting-arm gripper target (1)] -> 8 x FRAMESKIP dims, z-scored with train stats.
History = 3 steps: the predictor sees 3 (latent, action) pairs and predicts the next latents (teacher forced).
Validation: teacher-forced prediction loss and a 5-step open-loop latent rollout error, both against the
copy-last-latent baseline, on the 10 frozen validation episodes. Test episodes are never read here.
Usage: python train.py --data s1.npz --skill 1 --out <dir> [--steps 20000]"""
import argparse, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.environ.get("OPENJEPA_SRC", os.path.expanduser("~/Dhruv/ext/OpenJEPA")))
from openjepa.wm.lewm import LeWM, LeWMConfig, lewm_loss
from openjepa.wm.sigreg import SIGReg

ARM = {1: list(range(0, 7)), 4: list(range(8, 15))}
GRIP = {1: 7, 4: 15}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


def frame_actions(state, action, skill):
    """(N, 16) -> (N, 8): arm target minus state, gripper target."""
    return np.concatenate([action[:, ARM[skill]] - state[:, ARM[skill]], action[:, [GRIP[skill]]]], 1).astype(np.float32)


class Windows:
    def __init__(self, d, split, fs, k, skill, stats=None):
        self.fr = d["frames"]; self.fa = frame_actions(d["state"], d["action"], skill); self.fs, self.k = fs, k
        self.starts = []
        for s, L, sp in zip(d["ep_start"], d["ep_len"], d["ep_split"]):
            if sp == split:
                self.starts += [s + t for t in range(0, L - fs * (k + 1) + 1)]
        self.starts = np.array(self.starts)
        if stats is None:
            sel = np.concatenate([np.arange(s, s + L) for s, L, sp in zip(d["ep_start"], d["ep_len"], d["ep_split"]) if sp == "train"])
            m, sd = self.fa[sel].mean(0), self.fa[sel].std(0) + 1e-6
            stats = {"mean": m.tolist(), "std": sd.tolist()}
        self.stats = stats; self.m = np.array(stats["mean"], np.float32); self.sd = np.array(stats["std"], np.float32)

    def batch(self, idx, n_steps):
        """Frames at s, s+fs, ..., s+n_steps*fs and step actions for the first n_steps+1 steps."""
        out_f, out_a = [], []
        for s in self.starts[idx]:
            fi = s + self.fs * np.arange(n_steps + 1)
            out_f.append(self.fr[fi])
            a = (self.fa[s: s + self.fs * (n_steps + 1)] - self.m) / self.sd
            out_a.append(a.reshape(n_steps + 1, -1))
        return torch.from_numpy(np.stack(out_f)), torch.from_numpy(np.stack(out_a))


def to_pixels(fr, dev, aug=False):
    x = fr.to(dev, non_blocking=True).permute(0, 1, 4, 2, 3).float() / 255.0    # B, T, 3, H, W
    if aug:
        B = x.size(0)
        x = x * (1 + 0.1 * (torch.rand(B, 1, 1, 1, 1, device=dev) * 2 - 1)) + 0.05 * (torch.rand(B, 1, 3, 1, 1, device=dev) * 2 - 1)
        dx, dy = np.random.randint(-8, 9, 2)
        x = torch.roll(x, shifts=(int(dy), int(dx)), dims=(3, 4))
        x = x.clamp(0, 1)
    return (x - MEAN.to(dev)) / STD.to(dev)


@torch.no_grad()
def evaluate(model, sigreg, W, dev, k, n=512):
    model.eval(); g = np.random.default_rng(0); idx = g.choice(len(W.starts), min(n, len(W.starts)), replace=False)
    pred_l, copy_l, roll_l, roll_copy = [], [], [], []
    H = 5
    sub = np.array([i for i in idx if W.starts[i] + W.fs * (k + H) < len(W.fr)])
    for j in range(0, len(sub), 64):
        b = sub[j:j + 64]
        fr, ac = W.batch(b, k + H)
        z = model.encode(to_pixels(fr, dev)); a = ac.to(dev)
        p = model.predict(z[:, :k], a[:, :k])
        pred_l.append((p - z[:, 1:k + 1]).pow(2).mean().item()); copy_l.append((z[:, :k] - z[:, 1:k + 1]).pow(2).mean().item())
        zr = model.rollout(z[:1, :k].expand(len(b), -1, -1).contiguous() if False else z[:, :k], a[:, :k - 1], a[:, k - 1:k - 1 + H]) if False else None
        # per-sample rollout (rollout() broadcasts one history over N plans)
        errs, cerrs = [], []
        for i in range(len(b)):
            zr = model.rollout(z[i:i + 1, :k], a[i:i + 1, :k - 1], a[i:i + 1, k - 1:k - 1 + H])
            errs.append((zr[0, -1] - z[i, k - 1 + H]).pow(2).mean().item()); cerrs.append((z[i, k - 1] - z[i, k - 1 + H]).pow(2).mean().item())
        roll_l.append(np.mean(errs)); roll_copy.append(np.mean(cerrs))
    model.train()
    return {"val_pred": float(np.mean(pred_l)), "val_copy_last": float(np.mean(copy_l)), "val_roll5": float(np.mean(roll_l)), "val_roll5_copy": float(np.mean(roll_copy))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--skill", type=int, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--batch", type=int, default=64); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--frameskip", type=int, default=5); ap.add_argument("--history", type=int, default=3); ap.add_argument("--lambd", type=float, default=0.09)
    ap.add_argument("--eval-every", type=int, default=1000); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); dev = "cuda"; os.makedirs(a.out, exist_ok=True)
    d = dict(np.load(a.data)); tr = Windows(d, "train", a.frameskip, a.history, a.skill); va = Windows(d, "validation", a.frameskip, a.history, a.skill, tr.stats)
    cfg = LeWMConfig(action_dim=8 * a.frameskip, history=a.history); model = LeWM(cfg).to(dev); sig = SIGReg().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    meta = {"skill": a.skill, "frameskip": a.frameskip, "history": a.history, "action": "per frame [arm target - state (7), gripper target]",
            "arm_dims": ARM[a.skill], "grip_dim": GRIP[a.skill], "action_stats": tr.stats, "image": "bird_eye 848x480 -> 224x224 bilinear antialias, ImageNet norm",
            "config": cfg.__dict__, "train_windows": int(len(tr.starts)), "val_windows": int(len(va.starts)), "args": vars(a),
            "openjepa": "honalele/OpenJEPA@c6c11b7"}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    log = open(os.path.join(a.out, "log.jsonl"), "a"); best = 1e9; t0 = time.time(); model.train()
    for step in range(1, a.steps + 1):
        idx = np.random.randint(0, len(tr.starts), a.batch); fr, ac = tr.batch(idx, a.history)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, parts = lewm_loss(model, to_pixels(fr, dev, aug=True), ac.to(dev), sig, a.lambd)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step % 50 == 0:
            r = {"step": step, "loss": loss.item(), "pred": parts["pred"].item(), "sigreg": parts["sigreg"].item(), "lr": sched.get_last_lr()[0], "s_per_step": (time.time() - t0) / step}
            log.write(json.dumps(r) + "\n"); log.flush()
        if step % a.eval_every == 0 or step == a.steps:
            ev = evaluate(model, sig, va, dev, a.history); ev["step"] = step; log.write(json.dumps(ev) + "\n"); log.flush(); print(json.dumps(ev), flush=True)
            torch.save(model.state_dict(), os.path.join(a.out, "last.pt"))
            if ev["val_roll5"] < best:
                best = ev["val_roll5"]; torch.save(model.state_dict(), os.path.join(a.out, "best.pt")); json.dump(ev, open(os.path.join(a.out, "best.json"), "w"))
    print("done", best)


if __name__ == "__main__":
    main()
