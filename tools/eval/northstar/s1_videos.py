"""1x-speed videos of recorded harness episodes (simulation time): bird_eye | left_wrist at the recorder's 15 Hz, labelled.
Usage: python3 tools/eval/northstar/s1_videos.py <batch run dir> --policy <name>
Writes <run>/videos/<episode>_1x.mp4 and a JSON index. Needs numpy, Pillow and an ffmpeg with libx264 on PATH."""
import argparse, glob, json, os, subprocess
import numpy as np
from PIL import Image, ImageDraw

FPS = 15


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--policy", required=True); a = ap.parse_args()
    out = os.path.join(a.run, "videos"); os.makedirs(out, exist_ok=True); index = []
    for ep in sorted(glob.glob(os.path.join(a.run, "batch_*", "t*__*"))):
        frames = sorted(glob.glob(os.path.join(ep, "frames", "*.npz")))
        if not frames:
            continue
        name = os.path.basename(ep); dst = os.path.join(out, f"{name}_{a.policy}_1x.mp4")
        p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1696x520", "-r", str(FPS), "-i", "-",
                              "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", dst], stdin=subprocess.PIPE)
        for i, f in enumerate(frames):
            z = np.load(f); im = Image.new("RGB", (1696, 520), (250, 250, 250))
            im.paste(Image.fromarray(z["bird_eye_rgb"][..., :3]), (0, 40)); im.paste(Image.fromarray(z["left_wrist_rgb"][..., :3]), (848, 40))
            d = ImageDraw.Draw(im)
            d.text((10, 12), f"{a.policy}  {name}  sim t = {i / FPS:6.2f} s  (1x, simulation time)  left: bird_eye  right: left_wrist", fill=(24, 24, 27))
            p.stdin.write(np.asarray(im).tobytes())
        p.stdin.close(); rc = p.wait()
        index.append({"episode": name, "video": dst, "frames": len(frames), "sim_s": round(len(frames) / FPS, 2), "ok": rc == 0})
        print(json.dumps(index[-1]), flush=True)
    json.dump(index, open(os.path.join(out, "index.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
