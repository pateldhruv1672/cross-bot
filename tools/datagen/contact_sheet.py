"""Contact sheet + preview video for recorded episodes (v1): N evenly spaced steps x 3 cameras (RGB) with phase labels,
and an mp4 of the bird-eye + wrist views when imageio-ffmpeg is available.  python tools/datagen/contact_sheet.py <episode_dir>... """
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

CAMS = ["left_wrist", "bird_eye", "right_wrist"]


def phase_steps(rows, max_rows=16):
    """Last step of every phase (the state each phase ends in) plus the first step; capped evenly at max_rows."""
    idx = [0] + [i for i in range(len(rows)) if i == len(rows) - 1 or rows[i + 1].get("phase") != rows[i].get("phase")]
    idx = sorted(set(idx))
    if len(idx) > max_rows:
        idx = [idx[int(round(k))] for k in np.linspace(0, len(idx) - 1, max_rows)]
    return idx


def sheet(ep: Path, n=8, w=280, steps=None, by_phase=False, name="contact_sheet.jpg"):
    rows = [json.loads(l) for l in (ep / "steps.jsonl").read_text().splitlines() if l.strip()]
    man = json.loads((ep / "manifest.json").read_text()) if (ep / "manifest.json").exists() else {}
    idx = np.array(steps if steps is not None else (phase_steps(rows) if by_phase else np.linspace(0, len(rows) - 1, min(n, len(rows))).astype(int)), int)
    h = int(w * 480 / 848); W_ = w * len(CAMS); out = Image.new("RGB", (W_, (h + 16) * len(idx) + 40), (20, 20, 22))
    d = ImageDraw.Draw(out)
    d.text((6, 6), f"{ep.name}  outcome={man.get('outcome')}  {str(man.get('failure_mode') or '')[:80]}  frames={len(rows)}", fill=(230, 230, 230))
    for r_, i in enumerate(idx):
        f = np.load(ep / "frames" / f"{i:06d}.npz")
        y = 40 + r_ * (h + 16)
        d.text((6, y), f"step {i}  t={rows[i].get('t_sim', 0):.2f}s  phase={rows[i].get('phase')}", fill=(200, 200, 200))
        for k, c in enumerate(CAMS):
            if f"{c}_rgb" in f:
                out.paste(Image.fromarray(f[f"{c}_rgb"]).resize((w, h)), (k * w, y + 14))
    p = ep / name; out.save(p, quality=85); return p


def video(ep: Path, fps=15):
    """Side-by-side preview mp4 (left wrist | bird-eye | right wrist), via OpenCV."""
    try:
        import cv2
    except Exception:
        return None
    rows = sorted((ep / "frames").glob("*.npz")); p = ep / "preview.mp4"
    wr = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), fps, (424 * len(CAMS), 240))
    for fp in rows:
        f = np.load(fp)
        ims = [np.asarray(Image.fromarray(f[f"{c}_rgb"]).resize((424, 240))) if f"{c}_rgb" in f else np.zeros((240, 424, 3), np.uint8) for c in CAMS]
        wr.write(cv2.cvtColor(np.concatenate(ims, axis=1), cv2.COLOR_RGB2BGR))
    wr.release(); return p


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("episodes", nargs="+"); ap.add_argument("--by-phase", action="store_true")
    ap.add_argument("--steps", default="", help="comma list of step indices"); ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--name", default="contact_sheet.jpg")
    a = ap.parse_args()
    for e in a.episodes:
        ep = Path(e); st = [int(s) for s in a.steps.split(",") if s.strip()] or None
        print(sheet(ep, steps=st, by_phase=a.by_phase, name=a.name), None if a.no_video else video(ep))
