"""Frozen encoders for retrieval and the visual/semantic understanding skills (paper App. C.1):
  visual   google/siglip2-base-patch16-224 and facebook/dinov2-base   (sim_vis = alpha cos_sig + (1-alpha) cos_dino)
  text     BAAI/bge-large-en-v1.5                                     (cosine similarity)
Multi-camera observations: each configured camera is embedded and the unit embeddings are averaged per encoder
(DEVIATIONS.md D-RET-2; the paper's robots retrieve from one observation).

FakeEncoders (deterministic random projections) exist ONLY for unit tests and the CPU replay smoke; the orchestrator
refuses them unless the config sets encoders.allow_fake: true, and results produced with them are labelled smoke.
"""
from __future__ import annotations
import hashlib
from typing import Dict, List, Optional, Sequence
import numpy as np

SIGLIP = "google/siglip2-base-patch16-224"
DINO = "facebook/dinov2-base"
BGE = "BAAI/bge-large-en-v1.5"


def _unit(x):
    x = np.asarray(x, np.float32); return x / max(float(np.linalg.norm(x)), 1e-12)


class Encoders:
    fake = False

    def __init__(self, device: str = "cpu", siglip: str = SIGLIP, dino: str = DINO, text: str = BGE, dtype: str = "float32"):
        self.device, self.names = device, {"siglip": siglip, "dino": dino, "text": text}
        self._m: Dict[str, object] = {}
        self.dtype = dtype

    def _load(self, k):
        if k in self._m:
            return self._m[k]
        import torch
        from transformers import AutoModel, AutoProcessor, AutoTokenizer, AutoImageProcessor
        name = self.names[k]
        if k == "siglip":
            proc = AutoProcessor.from_pretrained(name); model = AutoModel.from_pretrained(name)
        elif k == "dino":
            proc = AutoImageProcessor.from_pretrained(name); model = AutoModel.from_pretrained(name)
        else:
            proc = AutoTokenizer.from_pretrained(name); model = AutoModel.from_pretrained(name)
        model = model.to(self.device).eval()
        self._m[k] = (proc, model, torch)
        return self._m[k]

    @property
    def dims(self) -> Dict[str, int]:
        return {"siglip": 768, "dino": 768, "text": 1024}

    def image(self, images: Sequence[np.ndarray]) -> Dict[str, np.ndarray]:
        """images: list of HxWx3 uint8 (one per camera). Returns averaged unit embeddings per encoder."""
        out = {}
        for k in ("siglip", "dino"):
            proc, model, torch = self._load(k)
            with torch.inference_mode():
                x = proc(images=list(images), return_tensors="pt").to(self.device)
                if k == "siglip":
                    e = model.get_image_features(pixel_values=x["pixel_values"])
                    e = getattr(e, "pooler_output", e)
                else:
                    e = model(pixel_values=x["pixel_values"]).pooler_output
            e = e.float().cpu().numpy()
            out[k] = _unit(np.mean([_unit(v) for v in e], axis=0))
        return out

    def images_batch(self, batch: Sequence[Sequence[np.ndarray]], bs: int = 32) -> Dict[str, np.ndarray]:
        """batch: list over frames of per-camera images. Returns {"siglip": (N, D), "dino": (N, D)}."""
        res = {"siglip": [], "dino": []}
        for frame in batch:
            e = self.image(frame)
            for k in res:
                res[k].append(e[k])
        return {k: np.stack(v) for k, v in res.items()}

    def text(self, texts: Sequence[str]) -> np.ndarray:
        proc, model, torch = self._load("text")
        with torch.inference_mode():
            x = proc(list(texts), padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
            e = model(**x).last_hidden_state[:, 0]          # BGE uses the CLS token
        return np.stack([_unit(v) for v in e.float().cpu().numpy()])


class FakeEncoders:
    """Deterministic stand-in for tests/smoke: images -> fixed random projection of a 16x16 thumbnail; text -> hashed
    bag of words. Not semantic; never used for reported results."""
    fake = True

    def __init__(self, dim: int = 64, seed: int = 0):
        self.d = dim; rng = np.random.default_rng(seed)
        self.P = {"siglip": rng.standard_normal((16 * 16 * 3, dim)).astype(np.float32),
                  "dino": rng.standard_normal((16 * 16 * 3, dim)).astype(np.float32)}

    @property
    def dims(self) -> Dict[str, int]:
        return {"siglip": self.d, "dino": self.d, "text": self.d}

    @staticmethod
    def _thumb(img):
        img = np.asarray(img, np.float32)
        h, w = img.shape[:2]
        ys = (np.arange(16) * h // 16); xs = (np.arange(16) * w // 16)
        return (img[ys][:, xs, :3] / 255.0).reshape(-1)

    def image(self, images):
        out = {}
        for k in ("siglip", "dino"):
            out[k] = _unit(np.mean([_unit(self._thumb(i) @ self.P[k]) for i in images], axis=0))
        return out

    def images_batch(self, batch, bs: int = 32):
        res = [self.image(f) for f in batch]
        return {k: np.stack([r[k] for r in res]) for k in ("siglip", "dino")}

    def text(self, texts):
        out = []
        for t in texts:
            v = np.zeros(self.d, np.float32)
            for w in t.lower().split():
                h = int(hashlib.sha1(w.encode()).hexdigest(), 16)
                v[h % self.d] += 1.0 if (h >> 8) % 2 else -1.0
            out.append(_unit(v + 1e-3))
        return np.stack(out)


def make_encoders(cfg: Dict) -> object:
    if cfg.get("fake"):
        if not cfg.get("allow_fake"):
            raise ValueError("fake encoders requested without encoders.allow_fake: true (smoke/test only)")
        return FakeEncoders(dim=int(cfg.get("fake_dim", 64)))
    return Encoders(device=cfg.get("device", "cpu"), siglip=cfg.get("siglip", SIGLIP), dino=cfg.get("dino", DINO),
                    text=cfg.get("text", BGE))
