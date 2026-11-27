
import numpy as np, json, glob, sys, os, subprocess
from PIL import Image, ImageDraw, ImageFont
import imageio_ffmpeg
ep, resdir, out = sys.argv[1], sys.argv[2], sys.argv[3]
SCENE = sys.argv[4] if len(sys.argv) > 4 else "788"
WHO = sys.argv[5] if len(sys.argv) > 5 else "DIAGNOSTIC: calls sent by a test driver (no planner)"
os.makedirs(out, exist_ok=True)
ff = imageio_ffmpeg.get_ffmpeg_exe()
frames = sorted(glob.glob(os.path.join(ep, "frames", "*.npz")))
rows = [json.loads(l) for l in open(os.path.join(ep, "steps.jsonl"), encoding="utf-8")]
calls = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(os.path.join(resdir, "*.json")))]
def _font(*names):     # Windows (laptop) or Linux (Spark) fonts
    for n in names:
        if os.path.exists(n):
            return n
    raise FileNotFoundError("no font among %s" % (names,))
F = _font("C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
FB = _font("C:/Windows/Fonts/segoeuib.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
ft, fb, fs = ImageFont.truetype(FB, 24), ImageFont.truetype(FB, 17), ImageFont.truetype(F, 15)
W, H = 848, 480
def label(c):
    p = c.get("params") or {}
    return "%s %s" % (c["skill"], ", ".join(str(v) for v in p.values()))
def panel(t, speed):
    im = Image.new("RGB", (W, H), (250, 250, 250)); d = ImageDraw.Draw(im)
    d.text((22, 14), "xArm station: generic primitives from shared memory", font=ft, fill=(24, 24, 27))
    d.text((22, 50), "scene %s · %s; arm chosen by reach unless the caller names one" % (SCENE, WHO), font=fs, fill=(82, 82, 91))
    d.text((22, 72), "sim t = %6.1f s    %s" % (t, speed), font=fb, fill=(19, 121, 91))
    y = 104
    for c in calls:
        t0, t1 = c.get("sim_t0") or 0, c.get("sim_t1") or 0
        if t < t0 - 0.05:
            col, mark = (161, 161, 170), "    "
        elif t <= t1 + 0.05 and t1 - t0 > 0.05:
            col, mark = (24, 24, 27), "now "
        else:
            col, mark = ((19, 121, 91), "ok  ") if c["success"] else ((190, 18, 60), "no  ")
        arm = (c.get("measured") or {}).get("arm")
        d.text((22, y), "%s %s  %s%s" % (mark, c["seq"], label(c), ("  [%s arm]" % arm) if arm and c["skill"] in ("place", "press") else ""), font=fs, fill=col)
        y += 21
        if t > t1 and not c["success"] and c.get("failure_reason"):
            d.text((60, y - 3), "refused: " + str(c["failure_reason"])[:78], font=fs, fill=(113, 113, 122)); y += 19
    fb_all = sorted({"%s %s" % (f["id"], f["where"]) for c in calls if (c.get("sim_t0") or 0) <= t for f in (c.get("fallbacks") or [])})
    d.text((22, max(y + 6, H - 30)), "fallbacks so far: " + (", ".join(fb_all) if fb_all else "none"), font=fs, fill=(146, 64, 14))
    return im
def cap(im, text):
    d = ImageDraw.Draw(im); d.rectangle([0, 0, 260, 30], fill=(255, 255, 255)); d.text((8, 4), text, font=fb, fill=(24, 24, 27)); return im
MISSING = {"n": 0}
def cam(z, key, label):     # a frame may hold no camera images (e.g. the first record before the render products exist)
    if key in z.files:
        return cap(Image.fromarray(z[key]), label)
    MISSING["n"] += 1; im = Image.new("RGB", (W, H), (39, 39, 42))
    ImageDraw.Draw(im).text((W // 2 - 120, H // 2 - 10), "no camera frame recorded", font=fb, fill=(212, 212, 216)); return cap(im, label)
def encode(path, fps_in, speed_text, step):
    p = subprocess.Popen([ff, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (2 * W, 2 * H), "-r", str(fps_in), "-i", "-",
                          "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", path], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for k in range(0, len(frames), step):
        z = np.load(frames[k]); t = rows[k]["t_sim"]
        g = Image.new("RGB", (2 * W, 2 * H))
        g.paste(cam(z, "bird_eye_rgb", "bird-eye camera"), (0, 0))
        g.paste(panel(t, speed_text), (W, 0))
        g.paste(cam(z, "left_wrist_rgb", "left arm wrist"), (0, H))
        g.paste(cam(z, "right_wrist_rgb", "right arm wrist"), (W, H))
        p.stdin.write(np.asarray(g, np.uint8).tobytes())
    p.stdin.close(); p.wait()
encode(os.path.join(out, "primitives_%s_multicam_1x.mp4" % SCENE), 15, "1x speed (simulation time)", 1)
encode(os.path.join(out, "primitives_%s_multicam_4x_speed.mp4" % SCENE), 15, "4x speed (sped up)", 4)
print("done", len(frames), "frames", rows[-1]["t_sim"], "s sim", "missing camera panels", MISSING["n"])
