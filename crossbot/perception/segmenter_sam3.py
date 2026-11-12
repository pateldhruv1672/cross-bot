"""Official Meta SAM 3 (github.com/facebookresearch/sam3, weights huggingface.co/facebook/sam3, SAM License).
Runs only in the isolated env ~/Dhruv/envs/sam3 (torch 2.10.0+cu130 on the DGX Spark GB10). Pins in
configs/perception/sam3.yaml. No substitute model is used when SAM 3 is unavailable: construction raises."""
from __future__ import annotations

import glob
import os
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

from .types import Detection2D

DEFAULT_REPO = os.path.expanduser("~/Dhruv/third_party/sam3")


def _bpe(repo: str) -> str:
    p = os.path.join(repo, "sam3", "assets", "bpe_simple_vocab_16e6.txt.gz")
    if not os.path.exists(p):
        raise FileNotFoundError(f"SAM 3 tokenizer vocab missing: {p}")
    return p


def checkpoint(version: str = "sam3", revision: Optional[str] = None) -> str:
    """Download (or reuse the cache of) the gated official checkpoint. Needs an HF token with granted access."""
    from huggingface_hub import hf_hub_download
    repo = "facebook/sam3.1" if version == "sam3.1" else "facebook/sam3"
    name = "sam3.1_multiplex.pt" if version == "sam3.1" else "sam3.pt"
    hf_hub_download(repo_id=repo, filename="config.json", revision=revision)
    return hf_hub_download(repo_id=repo, filename=name, revision=revision)


class Sam3ImageSegmenter:
    """Text-prompted concept segmentation of single images (build_sam3_image_model + Sam3Processor)."""

    def __init__(self, repo: str = DEFAULT_REPO, revision: Optional[str] = None, confidence: float = 0.4,
                 device: str = "cuda", bf16: bool = True):
        import torch
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        self.torch = torch
        self.ckpt = checkpoint("sam3", revision)
        t = time.time()
        self.model = build_sam3_image_model(bpe_path=_bpe(repo), checkpoint_path=self.ckpt, load_from_HF=False, device=device)
        self.proc = Sam3Processor(self.model, device=device, confidence_threshold=confidence)
        self.load_s = time.time() - t
        self.bf16 = bf16
        self.name = "sam3-image"
        self.latency: List[dict] = []

    def segment(self, rgb: np.ndarray, concepts: Sequence[str]) -> List[Detection2D]:
        from PIL import Image
        torch = self.torch
        out: List[Detection2D] = []
        torch.cuda.synchronize(); t0 = time.time()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
            st = self.proc.set_image(Image.fromarray(rgb))
            torch.cuda.synchronize(); t1 = time.time()
            for c in concepts:
                st = self.proc.set_text_prompt(c, st)
                ms = st["masks"].squeeze(1).cpu().numpy().astype(bool)
                for i in range(len(st["scores"])):
                    out.append(Detection2D(c, float(st["scores"][i]), tuple(float(v) for v in st["boxes"][i].float().cpu().numpy()),
                                           ms[i], None, None, self.name))
        torch.cuda.synchronize(); t2 = time.time()
        self.latency.append({"encode_s": t1 - t0, "prompts_s": t2 - t1, "n_concepts": len(concepts), "total_s": t2 - t0})
        return out


class Sam3VideoTracker:
    """Official SAM 3 video predictor: one session per (sequence, concept); text prompt on the first frame, then
    propagate_in_video. Returned obj_ids are local to the session -> track_namespace = f"sam3video:{seq}:{concept}"."""

    def __init__(self, repo: str = DEFAULT_REPO, revision: Optional[str] = None, offload: bool = True):
        import torch
        from sam3.model_builder import build_sam3_video_predictor
        self.offload = offload
        self.torch = torch
        self.ckpt = checkpoint("sam3", revision)
        t = time.time()
        self.pred = build_sam3_video_predictor(checkpoint_path=self.ckpt, bpe_path=_bpe(repo))
        self.load_s = time.time() - t
        self.name = "sam3-video"
        self.latency: List[dict] = []

    def track(self, frames_dir: str, concept: str, seq: str, prompt_frame: int = 0, thresh: float = 0.5) -> Dict[int, List[Detection2D]]:
        """frames_dir: JPEG folder (00000.jpg ...). Returns frame_index -> detections with local track ids."""
        torch = self.torch
        n = len(glob.glob(os.path.join(frames_dir, "*.jpg")))
        torch.cuda.synchronize(); t0 = time.time()
        sid = self.pred.handle_request({"type": "start_session", "resource_path": frames_dir,
                                        "offload_video_to_cpu": self.offload, "offload_state_to_cpu": self.offload})["session_id"]
        res: Dict[int, List[Detection2D]] = {}
        try:
            self.pred.handle_request({"type": "add_prompt", "session_id": sid, "frame_index": prompt_frame, "text": concept})
            for r in self.pred.handle_stream_request({"type": "propagate_in_video", "session_id": sid,
                                                       "propagation_direction": "both", "start_frame_index": prompt_frame,
                                                       "output_prob_thresh": thresh}):
                o = r["outputs"]; fi = int(r["frame_index"])
                ids = np.asarray(o["out_obj_ids"]).tolist()
                probs = np.asarray(o["out_probs"], float).tolist()
                masks = np.asarray(o["out_binary_masks"]).astype(bool)
                boxes = np.asarray(o["out_boxes_xywh"], float)
                H, W = masks.shape[1:] if masks.ndim == 3 and len(masks) else (0, 0)
                dets = []
                for k, oid in enumerate(ids):
                    x, y, w, h = boxes[k]
                    if max(x, y, w, h) <= 1.5 and W:   # relative coordinates
                        x, w = x * W, w * W; y, h = y * H, h * H
                    dets.append(Detection2D(concept, float(probs[k]), (float(x), float(y), float(x + w), float(y + h)), masks[k],
                                            f"sam3video:{seq}:{concept}", int(oid), self.name))
                res[fi] = dets
        finally:
            self.pred.handle_request({"type": "close_session", "session_id": sid})
        torch.cuda.synchronize()
        self.latency.append({"seq": seq, "concept": concept, "frames": n, "total_s": time.time() - t0,
                             "per_frame_s": (time.time() - t0) / max(n, 1)})
        return res
