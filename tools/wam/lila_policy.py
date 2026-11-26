"""LiLa-WAM inference wrapper for Cross-Bot: loads a train_lila.py run (EMA weights), builds the model input exactly
as the converters did, and returns joint-space actions with receding-horizon chunk execution (upstream
robotwin_infer.RobotWinInference semantics: predict a chunk, execute the first `action_execution_horizon` steps)."""
import os, sys, json
from collections import deque
import numpy as np, torch, cv2
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lila_data import LILA_ROOT  # noqa: E402,F401  (puts upstream on sys.path)
from models.model_runner import ModelFactory, VLAWrapper  # noqa: E402
from action_space import ActionSpace  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
XARM_CAMS = ["bird_eye", "left_wrist", "right_wrist"]     # tools/wam/convert_xarm_lerobot.py mosaic order
JPEG_Q = 95                                                 # converters store JPEG q95; inference applies the same round trip


def jpeg_roundtrip(rgb):
    ok, b = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
    return cv2.imdecode(b, cv2.IMREAD_COLOR)                # channels unchanged (RGB in, RGB out), as in training


def build_image(cfg, images):
    """images: {dataset key: HxWx3 uint8 RGB} -> HxWx3 uint8 RGB model image (before normalization)."""
    cam = list(cfg.dataset.camera_names)[0]; W, H = tuple(cfg.dataset.image_size)
    if cam == "mosaic3":
        vw = (W // 3, H)
        img = np.concatenate([cv2.resize(images[f"observation.images.{c}"], vw, interpolation=cv2.INTER_AREA) for c in XARM_CAMS], axis=1)
    elif cam == "head_rgb":
        img = cv2.resize(images["observation.images.head_d435"], (W, H), interpolation=cv2.INTER_AREA)
    else:
        raise ValueError(f"unknown camera layout {cam}")
    return jpeg_roundtrip(np.ascontiguousarray(img))


class LilaPolicy:
    def __init__(self, run_dir, ckpt="ema_best.pt", device="cuda", seed=0):
        self.cfg = cfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
        self.dev = torch.device(device); self.dtype = torch.bfloat16
        vis, h, nreg, patch = ModelFactory.create_vision_encoder(cfg.model.vision_encoder.checkpoint_path, self.dtype, self.dev)
        fl = list(cfg.model.vision_encoder.feat_layers)
        am = ModelFactory.create_action_model(cfg, dino_hidden_size=h, num_dino_layers=len(fl), task_cond_dim=h if cfg.model.use_task_cond else None, patch_size=patch)
        ck = torch.load(ckpt if os.path.isabs(ckpt) else os.path.join(run_dir, ckpt), map_location="cpu", weights_only=False)
        am.load_state_dict(ck["model_state_dict"], strict=True); am.to(self.dev).eval()
        self.ckpt_info = {k: ck.get(k) for k in ("epoch", "global_step", "weights")}
        self.w = VLAWrapper(vision_encoder=vis, action_model=am, time_sampler=cfg.training.time_sampler, feat_layers=fl,
                            include_cls_register=cfg.model.vision_encoder.include_cls_register, num_register_tokens=nreg,
                            device=self.dev, dtype=self.dtype, norm_stats_path=cfg.dataset.norm_stats_path, train_config=None)
        self.w.to(self.dev); self.am = am
        asp = cfg.get("action_space", None)
        self.space = None   # None = upstream absolute actions + min-max (tools/wam/action_space.py otherwise)
        if asp and not (str(asp.get("target", "absolute")) == "absolute" and str(asp.get("norm", "minmax")) == "minmax"):
            self.space = ActionSpace(cfg, cfg.dataset.norm_stats_path)
        self.L = int(cfg.common.action_chunk_size); self.D = int(cfg.common.action_dim)
        self.H = int(cfg.common.action_execution_horizon); self.steps = int(cfg.common.num_inference_steps)
        self.seed = seed; self.gen = torch.Generator(device=self.dev).manual_seed(seed); self.q = deque(); self.tc = None

    def set_task(self, task_name):
        v = np.load(os.path.join(self.cfg.dataset.task_cond_dir, task_name, "task_cond.npy")).astype(np.float32)
        self.tc = torch.from_numpy(v).to(self.dev, self.dtype)[None]; self.q.clear()
        self.gen.manual_seed(self.seed)   # deterministic sampling noise per skill start

    def reset(self):
        self.q.clear()

    @torch.no_grad()
    def predict_chunk(self, model_image_rgb, state):
        x = ((model_image_rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
        px = torch.from_numpy(np.ascontiguousarray(x)).to(self.dev)
        st = torch.as_tensor(np.asarray(state, np.float32)).to(self.dev, self.dtype)[None, None]
        feats = self.w.get_vision_features(px)
        qn = self.w.normalize_state(st) if self.space is None else self.space.norm_state(st.float()).to(self.dtype)
        a = torch.randn((1, self.L, self.D), device=self.dev, generator=self.gen).to(self.dtype)
        ts = torch.linspace(0, 1, self.steps + 1, device=self.dev)
        with torch.autocast(self.dev.type, dtype=self.dtype):
            for i in range(self.steps):
                v = self.am(t=ts[i].expand(1), noisy_actions=a, qpos_history=qn, dino_features_list=feats, task_cond=self.tc)["final_pred"]
                a = a + v.to(self.dtype) * (ts[i + 1] - ts[i])
        out = self.w.denormalize_action(a.float()) if self.space is None else self.space.decode(a.float(), st.float())
        return out[0].cpu().numpy()

    def act(self, images, state):
        if not self.q:
            chunk = self.predict_chunk(build_image(self.cfg, images), state)
            self.q.extend(chunk[: self.H])
        return self.q.popleft()
