"""Coffee-lab executor for the customer and the Go2, driven by the live e2e bridge (one Isaac Sim process).

    ./isaac.sh tools/e2e/go2_customer_executor.py --exec-dir ~/Dhruv/sim-eval/e2e/live/<run_id>/go2_customer [--auto-cmd survey]

What runs (Isaac Sim 6.0.1, PhysX 200 Hz, the built coffee_lab.usda; edits go to the session layer only):
  * Customer (guest_1 by default): an Isaac Sim character (the lab's own Reallusion-rigged asset) walks in from the corridor
    through the main entrance and sits on a free chair. The walk/sit motion is a PROCEDURAL cycle authored every frame on
    the character's own skeleton (thigh/calf/arm aim, feet kept on the floor), moved KINEMATICALLY along a scripted path.
    It is not isaacsim.replicator.agent: the lab's character rigs (RL_BoneRoot, 101 joints) differ from the People
    animation skeleton (docs/COFFEE_LAB.md) and IRA needs its motion library, a navmesh and the behavior runtime. The
    walking customer has no physics collider. The door's active leaf is opened by a scripted door operator (bolt
    retracted, hinge drive to 80 deg), then handed back to its closer; the badge read and the push are not simulated.
  * Go2: crossbot.robots.go2.locomotion.Go2FlatVelocityPolicy at 50 Hz with the DC-motor actuator torques every physics
    step (as tools/pilot/coffee_pilot.py). Navigation is PRIVILEGED: waypoint pure pursuit on the simulator base pose
    along a route authored on the lab map, plus a privileged stop when the customer is within 0.9 m.
  * Perception (what the facts come from): a D435i rig (d435i_rig.py observation model, colour-aligned depth) on the Go2
    head; SAM 3 'person' masks (shared server :18741) + aligned depth -> 3D points -> world via the robot pose; views are
    fused; the table is the one of the nearest seat on the lab map to the MEASURED position; Cosmos-Reason2 (vLLM :8001)
    gives a one-sentence description. Identity: association with the prior positions of the people already known on
    the map (layout); the new seated person is the customer. Simulator truth only goes to measured.truth_*.
Protocol (cross-bot/state/parallelRun/e2eLive/protocol): cmd/<seq>.json in, res/<seq>.json out (atomic), ready.json
while idle, keeps stepping and recording while idle, stops on STOP in the run dir or the executor dir.
Recording: fixed lab cameras (entrance, seating area, overview) + the Go2 head camera, JPEG at --cam-hz on the sim clock;
on exit 1x videos (per camera + 2x2 mosaic, sim time burnt in) are built from the sim timestamps.
"""
import argparse, base64, json, math, os, queue, re, subprocess, sys, threading, time, traceback, urllib.request

COSMOS_URL = os.environ.get("CROSSBOT_COSMOS_URL", "http://127.0.0.1:8001").rstrip("/")   # laptop: Spark over Tailscale
ap = argparse.ArgumentParser()
ap.add_argument("--exec-dir", required=True, help="<run dir>/go2_customer (cmd/, res/, ready.json live here)")
ap.add_argument("--usd", default=os.environ.get("CROSSBOT_COFFEE_LAB_USD") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "envs", "coffee_lab", "usd", "coffee_lab.usda"))
ap.add_argument("--cam-hz", type=float, default=10.0)
ap.add_argument("--customer-id", default="guest_1")
ap.add_argument("--customer-seat", default="chair_c_s1", help="free chair the customer sits on (layout prop id)")
ap.add_argument("--customer-delay", type=float, default=3.0, help="sim s before the customer starts walking")
ap.add_argument("--customer-speed", type=float, default=0.95, help="walking speed m/s")
ap.add_argument("--go2-cam-pitch", type=float, default=0.0, help="Go2 head D435i pitch (rad, + = down); sensors-suite mount position")
ap.add_argument("--auto-cmds", default="", help="dry run without a bridge: comma list skill@when, when = sim seconds or 'seated+S' "
                "(e.g. survey@4,survey@seated+2,locate_person@seated+2); written to cmd/ as the bridge would")
ap.add_argument("--exit-after-auto", type=float, default=-1.0, help="sim s after the last auto result to stop (<0: keep running)")
ap.add_argument("--arrival-id", default="guest_1", help="entity id given to the next NEW person who arrives (the person the order is for)")
ap.add_argument("--no-dock-return", action="store_true", help="stay at the last viewpoint instead of parking at the Go2 dock")
ap.add_argument("--max-wall", type=float, default=0.0, help="wall-clock limit in s (0 = none)")
ap.add_argument("--no-cosmos", action="store_true")
ap.add_argument("--vlm", choices=["qwen", "cosmos"], default="qwen", help="vision-language model that points at people and describes them")
ap.add_argument("--identity", choices=["agent", "baseline"], default="agent",
                help="agent: customer-memory LangGraph agent; baseline: old position-only person memory (labelled fallback)")
ap.add_argument("--customer-registry", default=None, help="customer memory file (default: <exec dir>/customer_registry.json)")
ap.add_argument("--sam3-port", type=int, default=18742, help="SAM 3 server (a dedicated instance; the shared :18741 is the fallback)")
ap.add_argument("--windowed", action="store_true")
ap.add_argument("--videos-only", default=None, help="only build the 1x videos for an existing rec dir and exit")
args = ap.parse_args()

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tools", "envs"))
EXEC = os.path.abspath(os.path.expanduser(args.exec_dir))
RUN_DIR = os.path.dirname(EXEC)
REC = os.path.join(EXEC, "rec")
EVD = os.path.join(EXEC, "evidence")
CMD_DIR, RES_DIR = os.path.join(EXEC, "cmd"), os.path.join(EXEC, "res")
NAME = "go2_customer"
SKILLS = ["survey", "locate_person"]
TILE = (640, 360)


def log(*a):
    print("[go2_customer]", time.strftime("%H:%M:%S"), *a, flush=True)


def jdump(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ recording + 1x videos
def _ffmpeg():
    import shutil
    exe = os.environ.get("CROSSBOT_FFMPEG") or shutil.which("ffmpeg")
    if not exe:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            exe = "ffmpeg"
    return exe


FFMPEG = _ffmpeg()


def build_videos(rec_dir, fps, cams_order=("entrance", "seating", "overview", "go2_head_d435i")):
    """Resample every camera onto one sim-time grid (nearest earlier frame) -> 1x videos (H.264) per camera + 2x2 mosaic."""
    import cv2
    import numpy as np
    idx = [json.loads(l) for l in open(os.path.join(rec_dir, "index.jsonl"), encoding="utf-8") if l.strip()]
    per = {}
    for r in idx:
        per.setdefault(r["cam"], []).append(r)
    for v in per.values():
        v.sort(key=lambda r: r["sim_t"])
    cams = [c for c in cams_order if c in per] + [c for c in per if c not in cams_order]
    if not cams:
        return {"frames": 0}
    t0 = min(per[c][0]["sim_t"] for c in cams); t1 = max(per[c][-1]["sim_t"] for c in cams)
    W, H = TILE
    out = {"sim_t0": round(t0, 3), "sim_t1": round(t1, 3), "fps": fps, "speed": "1x simulation time", "videos": {}}

    def writer(path, w, h):
        return subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                                 "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", path],
                                stdin=subprocess.PIPE)
    procs = {c: writer(os.path.join(rec_dir, f"{c}_1x.mp4"), W, H) for c in cams}
    mos = writer(os.path.join(rec_dir, "mosaic_1x.mp4"), 2 * W, 2 * H)
    ptr = {c: 0 for c in cams}; cache = {}
    n = 0; t = t0
    while t <= t1 + 1e-9:
        tiles = []
        for c in cams:
            rows = per[c]
            while ptr[c] + 1 < len(rows) and rows[ptr[c] + 1]["sim_t"] <= t + 1e-9:
                ptr[c] += 1
            r = rows[ptr[c]]
            if cache.get(c, (None,))[0] != r["idx"]:
                im = cv2.imread(os.path.join(rec_dir, c, r["file"]))
                im = cv2.resize(im, (W, H)) if im is not None else np.zeros((H, W, 3), np.uint8)
                cache[c] = (r["idx"], im)
            im = cache[c][1].copy()
            cv2.putText(im, f"{c}  t={t:6.2f}s  1x sim time", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(im, f"{c}  t={t:6.2f}s  1x sim time", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            procs[c].stdin.write(im.tobytes()); tiles.append(im)
        while len(tiles) < 4:
            tiles.append(np.zeros((H, W, 3), np.uint8))
        grid = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:4], 1)], 0)
        mos.stdin.write(grid.tobytes())
        n += 1; t = t0 + n / fps
    for p in list(procs.values()) + [mos]:
        p.stdin.close(); p.wait()
    out["frames"] = n
    out["videos"] = {c: os.path.join(rec_dir, f"{c}_1x.mp4") for c in cams}
    out["videos"]["mosaic"] = os.path.join(rec_dir, "mosaic_1x.mp4")
    out["frames_per_cam"] = {c: len(per[c]) for c in cams}
    return out


if args.videos_only:
    print(json.dumps(build_videos(os.path.abspath(os.path.expanduser(args.videos_only)), args.cam_hz), indent=1))
    sys.exit(0)

for d in (EXEC, REC, EVD, CMD_DIR, RES_DIR):
    os.makedirs(d, exist_ok=True)

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": not args.windowed, "width": 1280, "height": 720})

import numpy as np  # noqa: E402
import cv2  # noqa: E402
import omni.physx  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdSkel  # noqa: E402

from crossbot.robots.g1.ik import quat_xyzw_to_matrix  # noqa: E402
from crossbot.robots.go2.locomotion import Go2FlatVelocityPolicy, VelocityCommand  # noqa: E402
from crossbot.pilot import safety as SF  # noqa: E402
import coffee_layout as CL  # noqa: E402

PHYS_HZ, CTRL_HZ = 200, 50
DEC = PHYS_HZ // CTRL_HZ
GO2_ROOT = "/World/Robots/go2/robot"
REPORT = {"started_wall": time.time(), "exec_dir": EXEC, "args": vars(args), "errors": [], "events": []}


def ev(kind, **kw):
    e = {"sim_t": round(S["sim_t"], 3), "wall": round(time.time(), 2), "event": kind, **kw}
    REPORT["events"].append(e); log(kind, kw if kw else "")


def pump(n=1):
    for _ in range(n):
        app.update()


def npy(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy().astype(np.float64).copy()
    return np.array(x, dtype=np.float64, copy=True)


def T_from(pos, quat_xyzw):
    T = np.eye(4); T[:3, :3] = quat_xyzw_to_matrix(quat_xyzw); T[:3, 3] = pos
    return T


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


RX180 = np.diag([1.0, -1.0, -1.0, 1.0])          # USD camera (-Z fwd, +Y up) <-> optical (+Z fwd, +Y down)
C_LINK_TO_USDCAM = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def quat_wxyz_from_R(R):
    q = Gf.Matrix3d(*[float(v) for v in np.asarray(R, float).T.flatten()]).ExtractRotation().GetQuat()
    w, (x, y, z) = q.GetReal(), q.GetImaginary()
    return [float(w), float(x), float(y), float(z)]


def look_at_R(eye, target):
    z = np.asarray(eye, float) - np.asarray(target, float); z /= np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


# ------------------------------------------------------------------------------------------------ stage
ctx = omni.usd.get_context()
if not os.path.exists(args.usd):
    raise SystemExit(f"{args.usd} missing: build it with tools/envs/open_coffee_lab.py --rebuild")
ctx.open_stage(args.usd)
t0 = time.time(); pump(5)
while True:
    msg, loaded, total = ctx.get_stage_loading_status()
    if total == 0 and time.time() - t0 > 5:
        break
    if time.time() - t0 > 600:
        REPORT["errors"].append("stage load timeout"); break
    pump(1)
stage = ctx.get_stage()
session = stage.GetSessionLayer()
stage.SetEditTarget(Usd.EditTarget(session))      # every edit to the session layer; the .usda on disk is untouched
REPORT["load_s"] = round(time.time() - t0, 1)
log("stage loaded", REPORT["load_s"], "s", args.usd)

lay = CL.load()
PROPS = {p["id"]: p for p in CL.all_props(lay)}
SEATS = {k: p for k, p in PROPS.items() if p.get("semantic") == "seat" and p.get("table")}
TABLES = {k: p for k, p in PROPS.items() if p.get("semantic") == "delivery_table"}
PEOPLE = {pp["id"]: pp for pp in lay.get("people", [])}


def person_xy(pp):
    """Position of a layout person (seated: hip slightly behind the chair centre, as tools/envs/build_coffee_lab.py)."""
    if pp.get("seat"):
        s = PROPS[pp["seat"]]; yaw = math.radians(float(s.get("facing", 0.0))); back = float(pp.get("sit_back", 0.06))
        return np.array(s["pos"][:2], float) - back * np.array([math.cos(yaw), math.sin(yaw)])
    return np.array(pp["pos"][:2], float)


# ------------------------------------------------------------------------------------------------ customer (procedural walk / sit)
def _rot_from_to(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        axis = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0]); axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1 / (1 + c))


def _n(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


class Customer:
    """Kinematic customer: idle outside the door -> walk the path -> sit on the seat -> seated (procedural skeleton)."""
    STRIDE = 1.30      # m per gait cycle (two steps)

    def __init__(self, pid, seat_id, delay, speed):
        self.pid, self.seat_id, self.delay, self.speed = pid, seat_id, delay, speed
        pp = PEOPLE.get(pid)
        asset = lay["assets"][(pp or {}).get("asset", "person_f_business")]
        self.front = float(asset.get("front_yaw_offset", 90.0))
        root = os.environ.get("CROSSBOT_ISAAC_ASSETS_ROOT", lay["isaac_assets_root"])
        self.url = root.rstrip("/") + "/" + asset["path"]
        static = stage.GetPrimAtPath(f"/World/People/{pid}")
        if static:
            static.SetActive(False)          # the layout's posed stand-in for this person is replaced by the live one
        s = PROPS[seat_id]
        self.seat_yaw = float(s.get("facing", 0.0))
        self.seat_xy = person_xy({"seat": seat_id})
        self.table = s.get("table")
        # route: corridor -> through the active (west) leaf of the main entrance -> corridor between tables A and B ->
        # beside the chair (west side), then a sit transition onto the seat (authored on the lab map, layout.yaml)
        side = self.seat_xy + np.array([-0.55, -0.05])
        self.path = [np.array([1.05, -1.35]), np.array([1.05, 0.85]), np.array([2.80, 2.20]), np.array([2.80, side[1]]), side]
        self.seg = [float(np.linalg.norm(b - a)) for a, b in zip(self.path[:-1], self.path[1:])]
        self.walk_len = sum(self.seg)
        self.t_walk0 = delay
        self.t_walk1 = delay + self.walk_len / speed
        self.t_sit1 = self.t_walk1 + 1.8
        self.path_prim = "/World/People/customer_live"
        holder = UsdGeom.Xform.Define(stage, self.path_prim)
        holder.ClearXformOpOrder()
        self.op_t = holder.AddTranslateOp(); self.op_r = holder.AddRotateZOp()
        holder.GetPrim().SetCustomDataByKey("crossbot:id", pid)
        holder.GetPrim().SetCustomDataByKey("crossbot:semantic", "person")
        ch = stage.DefinePrim(self.path_prim + "/character", "Xform")
        ch.GetReferences().AddReference(self.url)
        self.phase = "outside"
        self.xy, self.heading = self.path[0].copy(), 90.0
        self.ready = False

    def bind(self):
        char = stage.GetPrimAtPath(self.path_prim + "/character")
        skp = next((p for p in Usd.PrimRange(char) if p.IsA(UsdSkel.Skeleton)), None)
        if skp is None:
            raise RuntimeError("customer character has no Skeleton (asset not loaded?)")
        sk = UsdSkel.Skeleton(skp)
        jt = sk.GetJointsAttr().Get()
        topo = UsdSkel.Topology(jt)
        self.par = [topo.GetParent(i) for i in range(len(jt))]
        names = [str(j).split("/")[-1] for j in jt]
        self.idx = {n: i for i, n in enumerate(names)}
        self.L0 = [np.array(m, float).T for m in sk.GetRestTransformsAttr().Get()]
        W0 = self._worlds(self.L0)
        P = lambda n: W0[self.idx[n]][:3, 3]
        self.up = np.array([0.0, 0.0, 1.0]) if P("Head")[2] > P("Hip")[2] else np.array([0.0, 1.0, 0.0])
        left = P("L_Thigh") - P("R_Thigh"); left -= self.up * np.dot(left, self.up); self.left = left / np.linalg.norm(left)
        self.fwd = np.cross(self.left, self.up)
        self.ankle0 = float(np.dot((P("L_Foot") + P("R_Foot")) / 2, self.up))
        anim = UsdSkel.Animation.Define(stage, self.path_prim + "/live_motion")
        anim.CreateJointsAttr(jt)
        self.a_tr, self.a_rot = anim.CreateTranslationsAttr(), anim.CreateRotationsAttr()
        anim.CreateScalesAttr([Gf.Vec3h(1, 1, 1)] * len(jt))
        UsdSkel.BindingAPI.Apply(skp).CreateAnimationSourceRel().SetTargets([anim.GetPath()])
        self.ready = True
        self.update(0.0)
        return {"joints": len(jt), "up": self.up.tolist(), "url": self.url}

    def _worlds(self, L):
        W = [None] * len(L)
        for i in range(len(L)):
            W[i] = L[i] if self.par[i] < 0 else W[self.par[i]] @ L[i]
        return W

    def _aim(self, L, bone, child, d):
        W = self._worlds(L)
        i, c = self.idx[bone], self.idx[child]
        v = W[c][:3, 3] - W[i][:3, 3]
        Rw = _rot_from_to(v, np.asarray(d, float)) @ W[i][:3, :3]
        p = self.par[i]
        L[i][:3, :3] = W[p][:3, :3].T @ Rw if p >= 0 else Rw

    def pose(self, phi, amp, sit):
        """phi: gait phase (rad), amp: 0..1 swing amplitude, sit: 0..1 blend into the seated pose."""
        up, fwd = self.up, self.fwd
        L = [m.copy() for m in self.L0]
        for s, side in (("L", 1.0), ("R", -1.0)):
            out = self.left * side
            ph = phi + (0.0 if s == "L" else math.pi)
            th = math.radians(24.0) * amp * math.sin(ph)                                  # thigh swing (+ forward)
            kn = math.radians(6.0 + 52.0 * amp * max(0.0, math.cos(ph)) ** 1.5)            # knee flexion, peaks in swing
            al = -math.radians(20.0) * amp * math.sin(ph)                                  # arm counter-swing
            thw = _n(-up * math.cos(th) + fwd * math.sin(th) + out * 0.03)
            caw = _n(-up * math.cos(th - kn) + fwd * math.sin(th - kn) + out * 0.02)
            uaw = _n(-up * math.cos(al) + fwd * math.sin(al) + out * 0.16)
            faw = _n(-up * math.cos(al + 0.30) + fwd * math.sin(al + 0.30) - out * 0.05)
            ths = _n(fwd * math.cos(math.radians(8)) - up * math.sin(math.radians(8)) + out * 0.08)
            cas = _n(-up + fwd * 0.08)
            uas = _n(-up * 0.85 + fwd * 0.42 + out * 0.10)
            fas = _n(fwd * 0.85 + up * 0.02 - out * 0.35)
            b = float(sit)
            self._aim(L, f"{s}_Thigh", f"{s}_Calf", _n((1 - b) * thw + b * ths))
            self._aim(L, f"{s}_Calf", f"{s}_Foot", _n((1 - b) * caw + b * cas))
            self._aim(L, f"{s}_Upperarm", f"{s}_Forearm", _n((1 - b) * uaw + b * uas))
            self._aim(L, f"{s}_Forearm", f"{s}_Hand", _n((1 - b) * faw + b * fas))
        W = self._worlds(L)
        low = min(float(np.dot(W[self.idx["L_Foot"]][:3, 3], up)), float(np.dot(W[self.idx["R_Foot"]][:3, 3], up)))
        L[self.idx["Hip"]][:3, 3] += up * (self.ankle0 - low)                              # lower foot on the floor
        mats = [Gf.Matrix4d(*[float(x) for x in m.T.flatten()]) for m in L]
        self.a_tr.Set([Gf.Vec3f(*m.ExtractTranslation()) for m in mats])
        self.a_rot.Set([Gf.Quatf(m.ExtractRotationQuat()) for m in mats])

    def _along(self, s):
        for a, b, l in zip(self.path[:-1], self.path[1:], self.seg):
            if s <= l:
                d = (b - a) / max(l, 1e-9)
                return a + d * s, math.degrees(math.atan2(d[1], d[0]))
            s -= l
        a, b = self.path[-2], self.path[-1]
        return b.copy(), math.degrees(math.atan2(*(b - a)[::-1]))

    def update(self, t):
        if not self.ready:
            return
        if t < self.t_walk0:
            self.phase = "outside"; self.xy, self.heading = self.path[0].copy(), 90.0
            phi, amp, sit = 0.0, 0.0, 0.0
        elif t < self.t_walk1:
            self.phase = "walking"
            s = (t - self.t_walk0) * self.speed
            self.xy, h = self._along(s)
            dh = wrap(math.radians(h - self.heading))                   # smooth turns at the corners
            self.heading = math.degrees(math.radians(self.heading) + dh * 0.25)
            ramp = min(1.0, (t - self.t_walk0) / 0.6, (self.t_walk1 - t) / 0.6)
            phi, amp, sit = 2 * math.pi * s / self.STRIDE, max(0.0, ramp), 0.0
        elif t < self.t_sit1:
            self.phase = "sitting_down"
            u = (t - self.t_walk1) / (self.t_sit1 - self.t_walk1); e = u * u * (3 - 2 * u)
            self.xy = (1 - e) * self.path[-1] + e * self.seat_xy
            if not hasattr(self, "h_end"):
                self.h_end = self.heading
            self.heading = self.h_end + math.degrees(wrap(math.radians(self.seat_yaw - self.h_end))) * min(1.0, e * 1.5)
            phi, amp, sit = 0.0, 0.0, e
        else:
            self.phase = "seated"; self.xy, self.heading = self.seat_xy.copy(), self.seat_yaw
            phi, amp, sit = 0.0, 0.0, 1.0
        self.op_t.Set(Gf.Vec3d(float(self.xy[0]), float(self.xy[1]), 0.0))
        self.op_r.Set(float(self.heading + self.front))
        self.pose(phi, amp, sit)


class DoorOperator:
    """Scripted door operator for the main entrance active leaf: retract the bolt and drive the hinge open, later hand
    the leaf back to its closer (original drive) and re-throw the bolt."""

    def __init__(self, door_id="main_entrance"):
        self.ok = False
        d = next(x for x in lay["doors"] if x["id"] == door_id)
        g = CL.door_geometry(lay, d)
        self.open_sign = float(g["open_sign"])
        root = stage.GetPrimAtPath(f"/World/Doors/{door_id}")
        act = next((c for c in root.GetChildren() if c.GetName().startswith("Panel") and c.GetCustomDataByKey("crossbot:active")), None)
        if act is None:
            act = next(c for c in root.GetChildren() if c.GetName().startswith("Panel"))
        ap_ = str(act.GetPath())
        self.hinge = None
        for p in Usd.PrimRange(root):
            if p.IsA(UsdPhysics.RevoluteJoint) and "Hinge" in p.GetName():
                j = UsdPhysics.RevoluteJoint(p)
                tg = [str(x) for x in (j.GetBody0Rel().GetTargets() + j.GetBody1Rel().GetTargets())]
                if ap_ in tg:
                    self.hinge = p
        self.bolt = stage.GetPrimAtPath(ap_ + "/BoltJoint")
        self.hd = UsdPhysics.DriveAPI(self.hinge, "angular") if self.hinge else None
        self.bd = UsdPhysics.DriveAPI(self.bolt, "linear") if self.bolt else None
        if self.hd:
            self.orig = {k: getattr(self.hd, f"Get{k}Attr")().Get() for k in ("TargetPosition", "Stiffness", "Damping")}
            self.bolt_orig = self.bd.GetTargetPositionAttr().Get() if self.bd else None
            self.ok = True
        self.state = "closed"
        self.info = {"panel": ap_, "hinge": str(self.hinge.GetPath()) if self.hinge else None, "open_sign": self.open_sign,
                     "closer": {k: (float(v) if v is not None else None) for k, v in getattr(self, "orig", {}).items()}}

    def open(self, deg=80.0):
        if not self.ok:
            return
        if self.bd:
            self.bd.GetTargetPositionAttr().Set(-0.022)
        self.hd.GetTargetPositionAttr().Set(self.open_sign * deg)
        self.hd.GetStiffnessAttr().Set(3.0); self.hd.GetDampingAttr().Set(1.2)
        self.state = "opening"

    def release(self):
        if not self.ok:
            return
        for k, v in self.orig.items():
            if v is not None:
                getattr(self.hd, f"Get{k}Attr")().Set(v)
        self.state = "closing"

    def rethrow(self):
        if self.ok and self.bd and self.bolt_orig is not None:
            self.bd.GetTargetPositionAttr().Set(self.bolt_orig)
        self.state = "closed"


# ------------------------------------------------------------------------------------------------ build scene additions
S = {"steps": 0, "sim_t": 0.0, "err": None, "go2_cmd": (0.0, 0.0, 0.0), "go2_dead": False, "go2_ms": []}
customer = Customer(args.customer_id, args.customer_seat, args.customer_delay, args.customer_speed)
door = DoorOperator("main_entrance")
REPORT["door"] = door.info
pump(5)
t0 = time.time()
while time.time() - t0 < 300:                 # wait for the character reference to load
    msg, loaded, total = ctx.get_stage_loading_status()
    if total == 0 and any(p.IsA(UsdSkel.Skeleton) for p in Usd.PrimRange(stage.GetPrimAtPath(customer.path_prim))):
        break
    pump(1)
REPORT["customer"] = {"id": customer.pid, "bind": customer.bind(), "seat": customer.seat_id, "table": customer.table,
                      "path": [p.round(3).tolist() for p in customer.path], "walk_m": round(customer.walk_len, 2),
                      "t_walk": [round(customer.t_walk0, 2), round(customer.t_walk1, 2)], "t_seated": round(customer.t_sit1, 2),
                      "motion": "procedural walk/sit cycle on the character's own skeleton, kinematic path (not replicator.agent)"}
log("customer", REPORT["customer"])


def find(root, pred):
    p0 = stage.GetPrimAtPath(root)
    return [p for p in Usd.PrimRange(p0) if pred(p)] if p0 else []


arts = find(GO2_ROOT, lambda p: p.HasAPI(UsdPhysics.ArticulationRootAPI))
GO2_ART = str(arts[0].GetPath()) if arts else None
base = find(GO2_ROOT, lambda p: p.GetName() == "base" and p.HasAPI(UsdPhysics.RigidBodyAPI))
GO2_BASE = str(base[0].GetPath()) if base else None
if not GO2_ART or not GO2_BASE:
    raise SystemExit(f"Go2 articulation/base not found under {GO2_ROOT}")

from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera  # noqa: E402
FIXED = {  # name: (eye, target, hfov) in the coffee-lab frame, below the 2.7 m ceiling
    "entrance": ((3.05, 2.75, 2.20), (1.10, 0.00, 0.95), 78.0),
    "seating": ((5.75, 8.30, 2.35), (3.00, 4.40, 0.45), 82.0),
    "overview": ((6.45, 0.22, 2.55), (2.60, 6.40, 0.00), 100.0),
}
cams = {}
for name, (eye, tgt, hfov) in FIXED.items():
    path = f"/World/E2ECameras/{name}"
    Rm = look_at_R(eye, tgt)
    xf = UsdGeom.Xform.Define(stage, path)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*eye))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(*quat_wxyz_from_R(Rm)))
    cam = RtxCamera(f"{path}/cam", tick_rate=args.cam_hz, translations=np.zeros(3), orientations=np.array([1.0, 0, 0, 0]))
    u = UsdGeom.Camera(stage.GetPrimAtPath(f"{path}/cam"))
    Wc, Hc = TILE
    ha = 2 * 10.0 * math.tan(math.radians(hfov / 2))
    u.GetFocalLengthAttr().Set(10.0); u.GetHorizontalApertureAttr().Set(ha); u.GetVerticalApertureAttr().Set(ha * Hc / Wc)
    u.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0))
    cams[name] = {"kind": "scene", "sensor": CameraSensor(cam, resolution=(Hc, Wc), annotators=["rgb"]), "eye": eye, "target": tgt, "hfov": hfov}

import d435i_rig as RIG  # noqa: E402
from crossbot.sensors.specs import load_suite  # noqa: E402
sen = load_suite("go2").sensors["d435"]
p_ = float(args.go2_cam_pitch)
Ry = np.array([[math.cos(p_), 0, math.sin(p_)], [0, 1, 0], [-math.sin(p_), 0, math.cos(p_)]])
T_base_rig = np.eye(4); T_base_rig[:3, 3] = np.array(sen.xyz, float); T_base_rig[:3, :3] = Ry @ C_LINK_TO_USDCAM
rig = RIG.D435iRig(stage, f"{GO2_BASE}/e2e_head_d435i", T_base_rig[:3, 3], quat_wxyz_from_R(T_base_rig[:3, :3]), args.cam_hz, 7)
T_rig_color = np.eye(4); T_rig_color[0, 3] = RIG.PROFILE["rgb_to_depth_offset_m"]
T_rig_color_opt = T_rig_color @ RX180
KC = RIG.K["color"]
cams["go2_head_d435i"] = {"kind": "rig"}
REPORT["cameras"] = {k: ({"eye": v["eye"], "target": v["target"], "hfov_deg": v["hfov"], "res": TILE} if v["kind"] == "scene" else
                         {"mount": f"Go2 base {list(sen.xyz)} (sensors suite, estimate), pitch {p_} rad (head-level override)",
                          "res": [RIG.W, RIG.H], "K_color": KC, "align_backend": RIG.ALIGN_BACKEND}) for k, v in cams.items()}


class JpegRec:
    """Non-dropping JPEG writer: <rec>/<cam>/<idx>.jpg + index.jsonl (cam, idx, sim_t, wall)."""

    def __init__(self, d):
        self.d, self.counts = d, {}
        self.q = queue.Queue(maxsize=600)
        self.index = open(os.path.join(d, "index.jsonl"), "a", encoding="utf-8")
        self.th = threading.Thread(target=self._w, daemon=True); self.th.start()

    def frame(self, cam, sim_t, rgb):
        i = self.counts.get(cam, 0); self.counts[cam] = i + 1
        self.q.put((cam, i, sim_t, rgb))

    def _w(self):
        while True:
            it = self.q.get()
            if it is None:
                break
            cam, i, st, rgb = it
            os.makedirs(os.path.join(self.d, cam), exist_ok=True)
            fn = f"{i:06d}.jpg"
            cv2.imwrite(os.path.join(self.d, cam, fn), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
            self.index.write(json.dumps({"cam": cam, "idx": i, "file": fn, "sim_t": round(st, 4), "wall": round(time.time(), 3)}) + "\n")
            self.index.flush()

    def close(self):
        self.q.put(None); self.th.join(timeout=120); self.index.close()


rec = JpegRec(REC)
LAST = {}
LAST_RAW = {}


def keyframes(tag):
    for c, im in LAST.items():
        cv2.imwrite(os.path.join(EVD, f"key_{tag}_{c}.jpg"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])


# ------------------------------------------------------------------------------------------------ play + Go2 control
tl = omni.timeline.get_timeline_interface()
tl.play()
from isaacsim.core.simulation_manager import SimulationManager  # noqa: E402


class Handle:
    def __init__(self, root):
        self.root, self.art, self.valid = root, None, False

    def bind(self):
        view = None
        for _ in range(300):
            view = SimulationManager.get_physics_sim_view()
            if view is not None:
                break
            app.update()
        self.backend = SimulationManager.get_backend() or "numpy"
        self.art = view.create_articulation_view(self.root)
        assert self.art is not None and self.art.count == 1, f"articulation {self.root} not found"
        raw_q, raw_g = self.art.get_dof_positions(), self.art.get_dof_stiffnesses()
        self.dev, self.gdev = getattr(raw_q, "device", None), getattr(raw_g, "device", None)
        if self.backend == "torch":
            import torch
            self.torch = torch
            self.idx0 = torch.tensor([0], dtype=torch.int32, device=self.dev)
        else:
            self.idx0 = np.array([0], dtype=np.int32)
        self.dofs = list(self.art.shared_metatype.dof_names)
        self.links = list(self.art.shared_metatype.link_names)
        self.dof = {n: i for i, n in enumerate(self.dofs)}
        self.valid = True
        return self

    def ten(self, a, gain=False):
        a = np.ascontiguousarray(a, dtype=np.float32)
        return self.torch.as_tensor(a, device=self.gdev if gain else self.dev) if self.backend == "torch" else a

    def state(self):
        tr, vel = npy(self.art.get_root_transforms())[0], npy(self.art.get_root_velocities())[0]
        return npy(self.art.get_dof_positions())[0], npy(self.art.get_dof_velocities())[0], tr, vel


pump(2)
o = Handle(GO2_ART).bind()
pol = Go2FlatVelocityPolicy()
missing = [n for n in pol.joint_names if n not in o.dof]
if missing:
    raise SystemExit(f"Go2 USD lacks policy joints {missing}")
o.idx = np.array([o.dof[n] for n in pol.joint_names])
q_ = npy(o.art.get_dof_positions())
o.targets = q_.copy(); o.targets[0, o.idx] = pol.default_joint_pos
o.kp, o.kd = npy(o.art.get_dof_stiffnesses()), npy(o.art.get_dof_dampings())
o.kp[0, o.idx] = 0.0; o.kd[0, o.idx] = 0.0               # DC-motor actuator: torques from the model, PhysX gains 0
o.art.set_dof_stiffnesses(o.ten(o.kp, gain=True), o.idx0); o.art.set_dof_dampings(o.ten(o.kd, gain=True), o.idx0)
o.tau = np.zeros_like(q_)
o.pt = pol.default_joint_pos.copy()
o.base_idx = o.links.index("base")
go2_fall = SF.FallMonitor("go2", **SF.GO2_FALL)


def go2_pose():
    _, _, tr, _ = o.state()
    return tr[:3].copy(), SF.yaw_from_quat_xyzw(tr[3:7]), tr


def go2_tick(t):
    qq, qd, tr, vel = o.state()
    R = quat_xyzw_to_matrix(tr[3:7])
    lin_b, ang_b, grav_b = R.T @ vel[:3], R.T @ vel[3:6], R.T @ np.array([0.0, 0.0, -1.0])
    vx, vy, wz = S["go2_cmd"]
    if S["go2_dead"]:
        return
    t_c = time.perf_counter()
    o.pt = pol.step(lin_b, ang_b, grav_b, VelocityCommand(vx, vy, wz), qq[o.idx], qd[o.idx])
    S["go2_ms"].append((time.perf_counter() - t_c) * 1000)
    if go2_fall.check(t, float(tr[2]), SF.tilt_deg_from_quat_xyzw(tr[3:7])):
        S["go2_dead"] = True; S["go2_fall"] = go2_fall.reason


def go2_torque():
    qq, qd = npy(o.art.get_dof_positions())[0], npy(o.art.get_dof_velocities())[0]
    tau = -2.0 * qd[o.idx] if S["go2_dead"] else pol.pd_torque(o.pt, qq[o.idx], qd[o.idx])
    o.tau[0, o.idx] = tau
    o.art.set_dof_actuation_forces(o.ten(o.tau, gain=True), o.idx0)


def on_step(dt):
    try:
        S["steps"] += 1
        t = S["steps"] / PHYS_HZ
        S["sim_t"] = t
        if not o.valid:
            return
        go2_torque()
        if S["steps"] % DEC == 0:
            go2_tick(t)
    except Exception:
        S["err"] = traceback.format_exc()


sub = omni.physx.get_physx_interface().subscribe_physics_step_events(on_step)


# ------------------------------------------------------------------------------------------------ perception
class Perception:
    def __init__(self):
        self.seg, self.err, self.port = None, None, None
        self.cosmos_key = ""
        envf = os.path.expanduser("~/.config/crossbot/vllm.env")
        for line in (open(envf).read().splitlines() if os.path.exists(envf) else []):
            k, _, v = line.partition("=")
            if "KEY" in k.upper() and v.strip():
                self.cosmos_key = v.strip().strip('"')
        self.connect()

    def connect(self):
        """The SAM 3 server serves ONE client at a time: a busy server never accepts the handshake, so connect in a thread
        with a timeout (dedicated server first, the shared :18741 as fallback) instead of blocking the simulation."""
        from crossbot.perception.sam3_client import Sam3Client
        kf = os.path.expanduser("~/.config/crossbot/sam3_server.key")
        key = os.environ.get("SAM3_SERVER_KEY") or (open(kf).read().strip() if os.path.exists(kf) else "")
        errs = []
        for port in dict.fromkeys([args.sam3_port, 18741]):
            box = {}

            def f():
                try:
                    box["c"] = Sam3Client(port, key=key, timeout_s=8.0)
                except Exception as e:
                    box["e"] = e
            th = threading.Thread(target=f, daemon=True); th.start(); th.join(15.0)
            if "c" in box:
                self.seg, self.port, self.err = box["c"], port, None
                return True
            errs.append(f":{port} {type(box['e']).__name__}: {box['e']}" if "e" in box else f":{port} handshake not accepted (server busy with another client)")
        self.err = "SAM 3 unavailable: " + "; ".join(errs)
        return False

    def describe(self, crop):
        if args.no_cosmos:
            return None, "disabled"
        if args.vlm == "qwen":
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)); t = time.time()
            try:
                txt = qwen_chat([{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()}},
                                 {"type": "text", "text": "Describe the person in this image in one short sentence: clothing, hair, and whether they are sitting or standing. Answer with the sentence only."}], max_tokens=80)
            except Exception as e:
                return None, f"error: {str(e)[:160]}"
            return txt.strip()[:300], f"{time.time() - t:.1f}s"
        ok, buf = cv2.imencode(".png", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        body = {"model": "cosmos-reason2-8b", "temperature": 0, "max_tokens": 600, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()}},
            {"type": "text", "text": "Describe the person in this image in one short sentence: clothing, and whether they are sitting or standing. Answer with the sentence only."}]}]}
        req = urllib.request.Request(COSMOS_URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": "Bearer " + self.cosmos_key, "Content-Type": "application/json"})
        t = time.time()
        try:
            m = json.load(urllib.request.urlopen(req, timeout=90))["choices"][0]["message"]
        except Exception as e:
            return None, f"error: {str(e)[:160]}"
        txt = " ".join(str(m.get(k) or "") for k in ("content", "reasoning_content", "reasoning")).strip()   # vLLM reasoning parser puts the answer in 'reasoning' 
        if "</think>" in txt:
            txt = txt.split("</think>")[-1].strip()
        return txt[:300], f"{time.time() - t:.1f}s"

    def scan(self, tag):
        """One Go2 head RGB-D view -> person detections with world positions (from depth + the robot's pose)."""
        raw = rig.fetch()
        if raw is None:
            return {"tag": tag, "error": "no camera frame"}
        pr = rig.process(raw)
        _, _, tr = go2_pose()
        lt = npy(o.art.get_link_transforms())[0]
        T_wc = T_from(lt[o.base_idx, :3], lt[o.base_idx, 3:7]) @ T_base_rig @ T_rig_color_opt
        rgb, dep = pr["rgb"], pr["aligned_mm"].astype(np.float32) / 1000.0
        cv2.imwrite(os.path.join(EVD, f"{tag}_rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(EVD, f"{tag}_aligned_depth_mm.png"), pr["aligned_mm"].astype(np.uint16))
        out = {"tag": tag, "sim_t": round(S["sim_t"], 3), "T_world_color_optical": np.round(T_wc, 5).tolist(), "dets": [],
               "pose_source": "simulator base pose (privileged localisation)"}
        if self.seg is None and not self.connect():
            out["error"] = self.err; return out
        t = time.time()
        try:
            dets = self.seg.segment(rgb, ["person"])
        except Exception as e:
            self.seg = None
            if not self.connect():
                out["error"] = f"SAM 3: {e}; reconnect: {self.err}"; return out
            dets = self.seg.segment(rgb, ["person"])
        out["sam3_s"] = round(time.time() - t, 2)
        t = time.time()
        pts, ctxt = cosmos_points(rgb)
        out["cosmos_points"] = None if pts is None else [[round(a, 1), round(b, 1)] for a, b in pts]
        out["cosmos_s"], out["cosmos_raw_tail"] = round(time.time() - t, 2), ctxt
        vis = rgb.copy()
        for a_, b_ in (pts or []):
            cv2.drawMarker(vis, (int(a_), int(b_)), (0, 255, 0), cv2.MARKER_CROSS, 22, 3)
        for k, d in enumerate(dets):
            r = {"k": k, "score": round(float(d.score), 3), "box": [round(float(v), 1) for v in d.box_xyxy]}
            if pts is not None:
                mk = cv2.dilate(d.mask.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
                inside = [j for j, (a_, b_) in enumerate(pts) if 0 <= int(b_) < mk.shape[0] and 0 <= int(a_) < mk.shape[1] and mk[int(b_), int(a_)]]
                r["cosmos_agree"] = bool(inside)
                if inside and inside[0] < len(VLM_ATTRS):
                    r["vlm_posture"], r["appearance"] = VLM_ATTRS[inside[0]].get("posture"), VLM_ATTRS[inside[0]].get("appearance")
                r["accepted"] = bool(r["cosmos_agree"] and d.score >= 0.35)
            else:
                r["cosmos_agree"] = None; r["accepted"] = bool(d.score >= 0.5)
            m = d.mask & (dep > 0.2) & (dep < 8.0)
            r["mask_px"], r["depth_px"] = int(d.mask.sum()), int(m.sum())
            if not r["accepted"] or m.sum() < 150:
                r["rejected"] = ("not confirmed by a Cosmos point" if pts is not None and not r["cosmos_agree"] else "low score") if not r["accepted"] else "too few depth pixels"
                r["accepted"] = False
                out["dets"].append(r); continue
            zm = float(np.median(dep[m]))
            sel = m & (np.abs(dep - zm) < 0.35)
            v, u = np.nonzero(sel)
            Z = dep[v, u]; X = (u - KC["cx"]) / KC["fx"] * Z; Y = (v - KC["cy"]) / KC["fy"] * Z
            pw = (T_wc[:3, :3] @ np.stack([X, Y, Z]) + T_wc[:3, 3:4]).T
            pw = pw[(pw[:, 2] > 0.02) & (pw[:, 2] < 2.2)]
            if len(pw) < 100:
                r["rejected"] = "too few 3D points"; r["accepted"] = False; out["dets"].append(r); continue
            r.update({"xy": np.round(np.median(pw[:, :2], 0), 3).tolist(), "z_med": round(float(np.median(pw[:, 2])), 3),
                      "z_top": round(float(np.percentile(pw[:, 2], 97)), 3), "n_points": int(len(pw)), "range_m": round(zm, 3)})
            out["dets"].append(r)
            col = np.array([255, 80, 40], np.uint8)
            vis[d.mask] = (0.55 * vis[d.mask] + 0.45 * col).astype(np.uint8)
            x0, y0, x1, y1 = map(int, d.box_xyxy)
            cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 255, 0), 2)
            cv2.putText(vis, f"person {d.score:.2f} {zm:.2f}m", (x0, max(14, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
            r["crop"] = [max(0, x0 - 20), max(0, y0 - 20), min(RIG.W, x1 + 20), min(RIG.H, y1 + 20)]
            r["_rgb"] = rgb
        cv2.imwrite(os.path.join(EVD, f"{tag}_sam3_person.jpg"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        try:
            excl = np.zeros(dep.shape, bool)
            for d in dets:
                excl |= cv2.dilate(d.mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
            out["map_new_obstacle_cells"] = observe_obstacles(dep, T_wc, excl, tag)
        except Exception as e:
            out["map_error"] = f"{type(e).__name__}: {e}"
        return out

    def observe_only(self, tag):
        """Head RGB-D view used only to update the obstacle map (e.g. when the robot is stuck)."""
        raw = rig.fetch()
        if raw is None:
            return 0
        pr = rig.process(raw)
        lt = npy(o.art.get_link_transforms())[0]
        T_wc = T_from(lt[o.base_idx, :3], lt[o.base_idx, 3:7]) @ T_base_rig @ T_rig_color_opt
        return observe_obstacles(pr["aligned_mm"].astype(np.float32) / 1000.0, T_wc, None, tag)


perc = Perception()
REPORT["perception"] = {"sam3": f"connected :{perc.port}" if perc.seg else perc.err, "cosmos": "disabled" if args.no_cosmos else COSMOS_URL + " cosmos-reason2-8b"}
log("perception", REPORT["perception"])


# ------------------------------------------------------------------------------------------------ map knowledge (memory priors)
# Only MAP knowledge is used by the robot: occupancy grid (Nav2 map), regions, seats and tables (coffee_lab_semantic.json).
# Who sits where (semantic 'occupied_by', layout 'people') is never read: people come only from perception.
import yaml  # noqa: E402
MAPS = os.path.join(REPO, "envs", "coffee_lab", "maps")
SEM = json.load(open(os.path.join(MAPS, "coffee_lab_semantic.json"), encoding="utf-8"))
SEM_SEATS = [{"id": s["id"], "table": s.get("table"), "pos": np.array(s["pos"][:2], float)} for s in SEM["seats"]]
SEM_TABLES = {t["id"]: t for t in SEM["delivery_tables"]}
REGIONS = dict(SEM.get("regions", {}))


class OccMap:
    def __init__(self, yaml_path, inflate_m=0.35):
        y = yaml.safe_load(open(yaml_path, encoding="utf-8"))
        img = cv2.imread(os.path.join(os.path.dirname(yaml_path), y["image"]), cv2.IMREAD_UNCHANGED)
        self.res, self.ox, self.oy = float(y["resolution"]), float(y["origin"][0]), float(y["origin"][1])
        self.H, self.W = img.shape[:2]
        self.free = img > 250                              # trinary: 254 free, 0 occupied, 205 unknown
        k = int(math.ceil(inflate_m / self.res))
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        self.blocked_static = cv2.dilate((~self.free).astype(np.uint8), disk) > 0
        self.blocked = self.blocked_static.copy()
        self.inflate_m = inflate_m

    def rc(self, x, y):
        return int(self.H - 1 - math.floor((y - self.oy) / self.res)), int(math.floor((x - self.ox) / self.res))

    def xy(self, r, c):
        return np.array([self.ox + (c + 0.5) * self.res, self.oy + (self.H - 1 - r + 0.5) * self.res])

    def ok(self, r, c):
        return 0 <= r < self.H and 0 <= c < self.W and not self.blocked[r, c]

    def set_people(self, xys, radius=0.30):
        """Perceived people become obstacles (radius + robot inflation) for planning."""
        self.blocked = self.blocked_static.copy()
        k = int(math.ceil((radius + self.inflate_m) / self.res))
        for x, y in xys:
            r, c = self.rc(x, y)
            cv2.circle(self.blocked.view(np.uint8), (c, r), k, 1, -1)

    def nearest_ok(self, r, c, max_r=20):
        if self.ok(r, c):
            return r, c
        for d in range(1, max_r):
            for dr in range(-d, d + 1):
                for dc in (-d, d) if abs(dr) != d else range(-d, d + 1):
                    if self.ok(r + dr, c + dc):
                        return r + dr, c + dc
        return None

    def line_ok(self, a, b):
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) + 1
        for i in range(n + 1):
            r = int(round(a[0] + (b[0] - a[0]) * i / n)); c = int(round(a[1] + (b[1] - a[1]) * i / n))
            if not self.ok(r, c):
                return False
        return True

    def astar(self, start_xy, goal_xy):
        """8-connected A* on the inflated grid, then line-of-sight shortcutting. Returns world waypoints or None."""
        import heapq
        s = self.nearest_ok(*self.rc(*start_xy)); g = self.nearest_ok(*self.rc(*goal_xy))
        if s is None or g is None:
            return None
        h = lambda p: math.hypot(p[0] - g[0], p[1] - g[1])
        openq = [(h(s), 0.0, s)]; came = {s: None}; cost = {s: 0.0}
        steps = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
        while openq:
            _, gc, p = heapq.heappop(openq)
            if p == g:
                break
            if gc > cost.get(p, 1e18):
                continue
            for dr, dc, w in steps:
                q = (p[0] + dr, p[1] + dc)
                if not self.ok(*q):
                    continue
                nc = gc + w
                if nc < cost.get(q, 1e18):
                    cost[q] = nc; came[q] = p; heapq.heappush(openq, (nc + h(q), nc, q))
        if g not in came:
            return None
        cells = [g]
        while came[cells[-1]] is not None:
            cells.append(came[cells[-1]])
        cells.reverse()
        pts = [cells[0]]; i = 0
        while i < len(cells) - 1:
            j = len(cells) - 1
            while j > i + 1 and not self.line_ok(cells[i], cells[j]):
                j -= 1
            pts.append(cells[j]); i = j
        return [self.xy(*p) for p in pts[1:]], cost[g] * self.res


OCC = OccMap(os.path.join(MAPS, "coffee_lab.yaml"))
CAM_HFOV = 2 * math.degrees(math.atan(RIG.W / 2 / KC["fx"]))


def _occluder_mask():
    """Cells that block the head camera's view: occupied map cells except low furniture (table tops and chairs, over
    which a seated person's torso is visible). Walls, cabinets, plants, sofas and appliances block."""
    occ = ~OCC.free
    low = np.zeros(occ.shape, np.uint8)
    for t in SEM_TABLES.values():
        cx, cy = t["centre"][:2]; sx, sy = (t.get("size") or [1.0, 1.0])[:2]; a = math.radians(t.get("yaw_deg", 0.0))
        hx = (abs(sx * math.cos(a)) + abs(sy * math.sin(a))) / 2 + 0.15; hy = (abs(sx * math.sin(a)) + abs(sy * math.cos(a))) / 2 + 0.15
        r0, c0 = OCC.rc(cx - hx, cy + hy); r1, c1 = OCC.rc(cx + hx, cy - hy)
        low[max(r0, 0):r1 + 1, max(c0, 0):c1 + 1] = 1
    for s in SEM_SEATS:
        r, c = OCC.rc(*s["pos"]); cv2.circle(low, (c, r), int(0.4 / OCC.res), 1, -1)
    return occ & (low == 0)


OCCLUDE = _occluder_mask()


def line_of_sight(C, T_, skip_end=0.35, n=48):
    """(N, M) bool: straight ray from each viewpoint C to each target T_ crosses no occluding map cell (the last
    skip_end metres before the target are ignored, the target itself may stand next to furniture)."""
    t = np.linspace(0.0, 1.0, n)[None, None, :, None]
    D = (T_[None, :, :] - C[:, None, :])                                  # N, M, 2
    L = np.linalg.norm(D, axis=2)                                         # N, M
    P = C[:, None, None, :] + D[:, :, None, :] * t                        # N, M, n, 2
    rr = (OCC.H - 1 - np.floor((P[..., 1] - OCC.oy) / OCC.res)).astype(int)
    cc = np.floor((P[..., 0] - OCC.ox) / OCC.res).astype(int)
    inb = (rr >= 0) & (rr < OCC.H) & (cc >= 0) & (cc < OCC.W)
    hit = np.zeros(rr.shape, bool)
    hit[inb] = OCCLUDE[rr[inb], cc[inb]]
    near_end = (L[:, :, None] * (1.0 - t[..., 0])) < skip_end
    return ~(hit & ~near_end).any(axis=2)


OBS_NAV = np.zeros((OCC.H, OCC.W), bool)      # obstacles the robot has SEEN with its head depth camera (map memory)
OBS_OCC = np.zeros((OCC.H, OCC.W), bool)


def observe_obstacles(dep, T_wc, exclude=None, tag=""):
    """Map update from one head RGB-D view: points 0.08-0.6 m high become navigation obstacles, points above 0.5 m
    become view occluders (people masks excluded). Unmapped objects (plants, bins) are learned this way."""
    global OCCLUDE
    h, w = dep.shape
    ys, xs = np.mgrid[0:h:4, 0:w:4]
    z = dep[ys, xs]
    m = np.isfinite(z) & (z > 0.15) & (z < 3.5)
    if exclude is not None:
        m &= ~exclude[ys, xs]
    Z = z[m]; X = (xs[m] - KC["cx"]) / KC["fx"] * Z; Y = (ys[m] - KC["cy"]) / KC["fy"] * Z
    P = (T_wc[:3, :3] @ np.stack([X, Y, Z]) + T_wc[:3, 3:4]).T
    def mark(Q, M):
        if not len(Q):
            return 0
        rr = (OCC.H - 1 - np.floor((Q[:, 1] - OCC.oy) / OCC.res)).astype(int); cc = np.floor((Q[:, 0] - OCC.ox) / OCC.res).astype(int)
        ok = (rr >= 0) & (rr < OCC.H) & (cc >= 0) & (cc < OCC.W)
        cnt = np.zeros((OCC.H, OCC.W), np.int32); np.add.at(cnt, (rr[ok], cc[ok]), 1)
        new = (cnt >= 3) & ~M & OCC.free                 # only cells the prior map calls free
        M |= new
        return int(new.sum())
    n_nav = mark(P[(P[:, 2] > 0.08) & (P[:, 2] < 0.6)], OBS_NAV)
    n_occ = mark(P[P[:, 2] > 0.5], OBS_OCC)
    if n_nav:
        k = int(math.ceil(OCC.inflate_m / OCC.res))
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        OCC.blocked_static |= cv2.dilate(OBS_NAV.astype(np.uint8), disk) > 0
        OCC.blocked |= OCC.blocked_static
    if n_occ:
        OCCLUDE = OCCLUDE | OBS_OCC
    if n_nav or n_occ:
        ev("map_update", tag=tag, new_obstacle_cells=n_nav, new_occluder_cells=n_occ, total_obstacle_cells=int(OBS_NAV.sum()))
    return n_nav


def plan_views(region_ids, start_xy, people_xy=(), max_views=5, rng=(1.3, 4.0), min_clear=0.65):
    """Next-best-view coverage of the target regions from the map alone: targets = seats on the map inside the regions
    (weight 3) + free cells sampled every 0.4 m (weight 1); candidates = reachable inflated-free cells within 1 m of the
    regions, 12 headings; a target counts as seen inside the colour FOV (minus 4 deg) and range; greedy gain minus travel."""
    boxes = [REGIONS[r] for r in region_ids if r in REGIONS]
    inside = lambda p: any(b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3] for b in boxes)
    T_, W_ = [], []
    for s in SEM_SEATS:
        if inside(s["pos"]):
            T_.append(s["pos"]); W_.append(3.0)
    for b in boxes:
        for x in np.arange(b[0] + 0.2, b[2], 0.4):
            for y in np.arange(b[1] + 0.2, b[3], 0.4):
                r, c = OCC.rc(x, y)
                if 0 <= r < OCC.H and 0 <= c < OCC.W and OCC.free[r, c]:
                    T_.append(np.array([x, y])); W_.append(1.0)
    T_ = np.array(T_); W_ = np.array(W_)
    OCC.set_people(people_xy)
    # room to turn and to leave: viewpoints at least min_clear from anything occupied (map + obstacles seen so far)
    free_now = OCC.free & ~OBS_NAV
    clear = cv2.distanceTransform(free_now.astype(np.uint8), cv2.DIST_L2, 5) * OCC.res
    cands = []
    for b in boxes:
        for x in np.arange(b[0] - 1.0, b[2] + 1.0, 0.3):
            for y in np.arange(b[1] - 1.0, b[3] + 1.0, 0.3):
                r, c = OCC.rc(x, y)
                if OCC.ok(r, c) and OCC.ok(*OCC.rc(x + 0.05, y)) and OCC.ok(*OCC.rc(x - 0.05, y)) and clear[r, c] >= min_clear:
                    cands.append(OCC.xy(r, c))
    if not cands or not len(T_):
        return [], {"error": "no candidate viewpoints or no targets", "regions": region_ids}
    C = np.array(cands)
    d = np.linalg.norm(T_[None, :, :] - C[:, None, :], axis=2)
    bear = np.arctan2(T_[None, :, 1] - C[:, None, 1], T_[None, :, 0] - C[:, None, 0])
    yaws = np.radians(np.arange(0, 360, 30))
    half = math.radians(CAM_HFOV / 2 - 4)
    q = np.where((d > 1.2) & (d < 3.5), 1.0, 0.5)
    vis = (np.abs((bear[:, None, :] - yaws[None, :, None] + np.pi) % (2 * np.pi) - np.pi) < half) & ((d > rng[0]) & (d < rng[1]))[:, None, :]
    los = line_of_sight(C, T_)
    vis &= los[:, None, :]
    seen = np.zeros(len(T_), bool); cur = np.array(start_xy, float); views = []
    total_seat = W_[W_ > 1].sum()
    for _ in range(max_views):
        gain = ((vis & ~seen[None, None, :]) * (W_[None, :] * q)[:, None, :]).sum(2)    # (N, K)
        score = gain - 0.4 * np.linalg.norm(C - cur, axis=1)[:, None]
        i, k = np.unravel_index(int(np.argmax(score)), score.shape)
        if gain[i, k] < 2.0:
            break
        views.append({"xy": C[i].round(3).tolist(), "yaw_deg": float(math.degrees(yaws[k])), "gain": round(float(gain[i, k]), 1)})
        seen |= vis[i, k]; cur = C[i]
        if W_[(W_ > 1) & seen].sum() >= 0.95 * total_seat and seen.mean() > 0.8:
            break
    info = {"regions": region_ids, "targets": int(len(T_)), "seat_targets": int((W_ > 1).sum()), "candidates": int(len(C)),
            "coverage_cells": round(float(seen[W_ == 1].mean()), 3) if (W_ == 1).any() else None,
            "coverage_seats": round(float(seen[W_ > 1].mean()), 3) if (W_ > 1).any() else None, "hfov_deg": round(CAM_HFOV, 1),
            "occlusion": "map line of sight (walls, cabinets, plants block; tables and chairs do not)", "los_pairs_clear": round(float(los.mean()), 3)}
    return views, info


def table_of(xy):
    """Table of the nearest seat on the map (or nearest table centre when no seat is within 1 m)."""
    s = min(SEM_SEATS, key=lambda s: float(np.linalg.norm(s["pos"] - xy)))
    ds = float(np.linalg.norm(s["pos"] - xy))
    if ds < 1.0 and s["table"]:
        return s["table"], s["id"], ds
    t = min(SEM_TABLES.values(), key=lambda t: float(np.linalg.norm(np.array(t["centre"]) - xy)))
    return t["id"], None, float(np.linalg.norm(np.array(t["centre"]) - xy))


# ------------------------------------------------------------------------------------------------ person memory (the Go2's)
class PersonMemory:
    """The Go2's person tracks, persisted in the executor dir so they survive commands and restarts. Association by
    position (seated people move little; gate 0.8 m); a person seen where nobody was before, in a region this memory has
    already surveyed, is a NEW ARRIVAL. IDs: the run may name the expected arrival (--arrival-id, e.g. the person the
    order is for); everybody else gets guest_<n> (smallest unused n)."""

    def __init__(self, path, arrival_id):
        self.path, self.arrival_id = path, arrival_id
        d = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
        self.tracks = d.get("tracks", {}); self.surveyed = set(d.get("surveyed_regions", []))

    def save(self):
        jdump(self.path, {"tracks": self.tracks, "surveyed_regions": sorted(self.surveyed), "arrival_id": self.arrival_id})

    def _new_id(self, arrival):
        if arrival and self.arrival_id and self.arrival_id not in self.tracks:
            return self.arrival_id
        n = 1
        while f"guest_{n}" in self.tracks or f"guest_{n}" == self.arrival_id:
            n += 1
        return f"guest_{n}"

    def update(self, persons, regions, t):
        baseline = all(r in self.surveyed for r in regions)
        out = []
        for p in sorted(persons, key=lambda p: (p["xy"][0], p["xy"][1])):
            best, bd = None, 0.8
            for tid, tr in self.tracks.items():
                dd = float(np.linalg.norm(np.array(tr["xy"]) - p["xy"]))
                if dd < bd:
                    best, bd = tid, dd
            if best is None:
                tid = self._new_id(arrival=baseline)
                self.tracks[tid] = {"xy": p["xy"].round(3).tolist(), "first_seen_sim": round(t, 2), "n_obs": 0, "new_arrival": baseline}
                p["id"], p["identity"] = tid, ("new arrival (not present in the earlier survey of this region)" if baseline
                                               else "registered on the first survey of this region")
                p["new"] = True
            else:
                tid = best; tr = self.tracks[tid]
                tr["xy"] = (0.5 * np.array(tr["xy"]) + 0.5 * p["xy"]).round(3).tolist()
                p["id"], p["identity"], p["new"] = tid, f"same person as before ({bd:.2f} m from the remembered position)", False
            tr = self.tracks[tid]
            tr.update({"last_seen_sim": round(t, 2), "n_obs": tr.get("n_obs", 0) + 1, "posture": p["posture"], "table": p["table"]})
            if p.get("description"):
                tr["description"] = p["description"]
            out.append(p)
        self.surveyed |= set(regions)
        self.save()
        return out


import types  # noqa: E402
from crossbot.agents.team.go2.customer_memory import Registry, build_customer_memory_agent, qwen_json  # noqa: E402
REG = Registry(args.customer_registry or os.path.join(EXEC, "customer_registry.json"))
MEMP = types.SimpleNamespace(tracks=REG.customers)
OLD_MEMP = PersonMemory(os.path.join(EXEC, "person_memory_baseline.json"), args.arrival_id)   # baseline only (--identity baseline)
FALLBACKS_USED = []      # read-only view used by planning (remembered people as obstacles)
CM_AGENT = build_customer_memory_agent(
    REG, arrival_id=args.arrival_id,
    llm=None if args.no_cosmos else (lambda prompt: qwen_json(QWEN_URL, perc.cosmos_key, QWEN_MODEL, prompt)))


QWEN_URL = os.environ.get("CROSSBOT_QWEN_URL", "http://127.0.0.1:8002").rstrip("/")
QWEN_MODEL = os.environ.get("CROSSBOT_QWEN_MODEL", "qwen3.5-35b-a3b")
VLM_ATTRS = []          # per point of the last vlm_points() call: {"posture", "appearance"}


def qwen_chat(content, max_tokens=500, timeout=60):
    body = {"model": QWEN_MODEL, "temperature": 0, "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": content}]}
    req = urllib.request.Request(QWEN_URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + perc.cosmos_key, "Content-Type": "application/json"})
    m = json.load(urllib.request.urlopen(req, timeout=timeout))["choices"][0]["message"]
    return str(m.get("content") or m.get("reasoning") or "")


def qwen_points(rgb):
    """Qwen3.5 points at every person and says posture + appearance. -> (pixel points, note); VLM_ATTRS filled."""
    VLM_ATTRS.clear()
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    q = ('List every person (a human, not a robot) in this image as JSON only: [{"point_2d": [x, y], "posture": "sitting|standing|walking", '
         '"appearance": "short description of clothing and hair"}] with x, y the torso centre. Answer [] if there is no person.')
    try:
        txt = qwen_chat([{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()}},
                         {"type": "text", "text": q}])
    except Exception as e:
        return None, f"error: {str(e)[:120]}"
    h, w = rgb.shape[:2]
    s_, e_ = txt.find("["), txt.rfind("]")
    try:
        items = json.loads(txt[s_:e_ + 1]) if s_ >= 0 else []
    except Exception:
        items = []
    pts = []
    for it in items if isinstance(items, list) else []:
        pt = it.get("point_2d") or it.get("point") if isinstance(it, dict) else None
        if not pt or len(pt) < 2:
            continue
        p = (float(pt[0]) / 1000 * w, float(pt[1]) / 1000 * h)
        if all(abs(p[0] - a) + abs(p[1] - b) > 8 for a, b in pts):
            pts.append(p); VLM_ATTRS.append({"posture": it.get("posture"), "appearance": it.get("appearance")})
    return pts, txt[-200:]


def cosmos_points(rgb):
    """Person pointing by the configured VLM (Qwen3.5 default; Cosmos-Reason2 with --vlm cosmos). Pixel points."""
    if args.no_cosmos:
        return None, "disabled"
    if args.vlm == "qwen":
        return qwen_points(rgb)
    VLM_ATTRS.clear()
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    q = ('Point to every person (a human, not a robot) in the image. Answer only JSON: {"points": [[x, y], ...]} with x, y in '
         '0-1000 normalised image coordinates. If there is no person answer {"points": []}.')
    body = {"model": "cosmos-reason2-8b", "temperature": 0, "max_tokens": 160, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()}},
        {"type": "text", "text": q}]}]}
    req = urllib.request.Request(COSMOS_URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + perc.cosmos_key, "Content-Type": "application/json"})
    try:
        m = json.load(urllib.request.urlopen(req, timeout=45))["choices"][0]["message"]
    except Exception as e:
        return None, f"error: {str(e)[:120]}"
    txt = " ".join(str(m.get(k) or "") for k in ("content", "reasoning_content", "reasoning"))
    h, w = rgb.shape[:2]
    pts = []
    for xs, ys in re.findall(r"\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]", txt):
        p = (float(xs) / 1000 * w, float(ys) / 1000 * h)
        if all(abs(p[0] - a) + abs(p[1] - b) > 8 for a, b in pts):
            pts.append(p)
    return pts, txt[-160:]


def fuse(scans):
    dets = [d for s in scans for d in s.get("dets", []) if "xy" in d and d.get("accepted")]
    clusters = []
    for d in sorted(dets, key=lambda d: -d["n_points"]):
        xy = np.array(d["xy"])
        c = next((c for c in clusters if np.linalg.norm(c["xy"] - xy) < 0.6), None)
        if c is None:
            clusters.append({"xy": xy.copy(), "w": d["n_points"], "views": [d], "z_top": d["z_top"], "z_med": d["z_med"]})
        else:
            w = c["w"] + d["n_points"]
            c["xy"] = (c["xy"] * c["w"] + xy * d["n_points"]) / w; c["w"] = w
            c["views"].append(d); c["z_top"] = max(c["z_top"], d["z_top"])
    out = []
    for c in clusters:
        table, seat, sd = table_of(c["xy"])
        out.append({"xy": c["xy"], "z_med": c["z_med"], "z_top": c["z_top"], "views": len(c["views"]),
                    "best": max(c["views"], key=lambda v: v["n_points"]), "seat": seat, "table": table, "seat_dist_m": round(sd, 3),
                    "posture": "sitting" if c["z_top"] < 1.45 else "standing"})
    return out


# ------------------------------------------------------------------------------------------------ survey / locate_person
class Survey:
    """Generic: survey(targets=[region ids]) / locate_person(person). Viewpoints from the map (plan_views), paths from A*,
    people from Cosmos + SAM 3 + depth, identity from the Go2's person memory. Nothing here is specific to one layout."""

    def __init__(self, cmd):
        self.cmd, self.seq, self.skill = cmd, str(cmd.get("seq")), cmd.get("skill")
        self.params = cmd.get("params") or {}
        self.want = self.params.get("person") if self.skill == "locate_person" else None
        self.t0, self.w0 = S["sim_t"], time.time()
        p, yaw, _ = go2_pose()
        self.start = p.copy(); self.path_len = 0.0; self.last = p.copy()
        tg = self.params.get("targets") or []
        if isinstance(tg, str):
            tg = [tg]
        if self.want and not tg:                       # look first where memory last saw the person, else the seating area
            tr = MEMP.tracks.get(self.want)
            tg = [next((r for r, b in REGIONS.items() if tr and b[0] <= tr["xy"][0] <= b[2] and b[1] <= tr["xy"][1] <= b[3]), "seating_area")]
        self.targets = [r for r in tg if r in REGIONS] or ["seating_area"]
        self.regions = {r: REGIONS[r] for r in self.targets}
        known = [tr["xy"] for tr in MEMP.tracks.values()]
        t_ = time.time()
        self.views, self.plan_info = plan_views(self.targets, p[:2], people_xy=known)
        self.plan_info["plan_s"] = round(time.time() - t_, 2)
        self.vi, self.stage, self.wps, self.scans, self.done = 0, "plan_path", [], [], False
        self.turn_t0 = None; self.guard_t0 = None; self.legs = []
        ev("task_start", seq=self.seq, skill=self.skill, params=self.params, start_xy=np.round(p[:2], 3).tolist(),
           views=self.views, plan=self.plan_info)

    def in_targets(self, xy):
        return any(b[0] <= xy[0] <= b[2] and b[1] <= xy[1] <= b[3] for b in self.regions.values())

    def depth_guard(self):
        """Robot's own head depth camera: forward motion stops if anything is closer than 0.45 m in the central band."""
        raw = LAST_RAW.get("go2")
        if raw is None:
            return False
        z = raw["truth"]; h, w = z.shape
        band = z[int(h * 0.35):int(h * 0.95), int(w * 0.35):int(w * 0.65)]
        band = band[np.isfinite(band) & (band > 0.05)]
        return bool(band.size and np.percentile(band, 3) < 0.45)

    def step(self, t):
        p, yaw, _ = go2_pose()
        self.path_len += float(np.linalg.norm(p[:2] - self.last[:2])); self.last = p.copy()
        if S["go2_dead"]:
            return self.finish(False, f"go2 fell: {S.get('go2_fall')}")
        budget = 45.0 + 75.0 * max(1, len(self.views))
        if t - self.t0 > budget:
            return self.finish(False, f"survey timed out ({budget:.0f} sim s)")
        vx = wz = 0.0
        if self.stage in ("nav", "turn") and getattr(self, "view_t0", None) is not None and t - self.view_t0 > 70.0:
            ev("view_skipped", view=self.vi, reason="not reached in 70 sim s", xy=np.round(p[:2], 3).tolist())
            self.vi += 1; self.stage = "plan_path"; self.view_t0 = None
        if self.stage == "nav" and t - getattr(self, "prog_t", -1e9) > 10.0:
            self.prog_t = t
            ev("nav_progress", view=self.vi, xy=np.round(p[:2], 3).tolist(), yaw_deg=round(math.degrees(yaw), 1),
               waypoint=np.round(self.wps[0], 3).tolist() if self.wps else None, left=len(self.wps))
        if self.stage == "backup":
            if t - self.backup_t0 > 1.6:
                self.stage = "plan_path"
            else:
                S["go2_cmd"] = (-0.3, 0.0, 0.0); return
        if self.stage == "plan_path":
            if self.vi >= len(self.views):
                self.stage = "report"
            else:
                v = self.views[self.vi]
                if np.linalg.norm(np.array(v["xy"]) - p[:2]) < 0.15:
                    self.wps, plen = [], 0.0
                else:
                    r = OCC.astar(p[:2], v["xy"])
                    if r is None:
                        ev("view_unreachable", view=v); self.vi += 1; S["go2_cmd"] = (0.0, 0.0, 0.0); return
                    self.wps, plen = [np.array(w) for w in r[0]], r[1]
                if getattr(self, "view_t0", None) is None:
                    self.view_t0 = t
                self.best_d, self.best_e, self.best_t = 1e9, 9.0, t
                self.legs.append({"view": self.vi, "waypoints": [np.round(w, 3).tolist() for w in self.wps], "astar_len_m": round(plen, 2)})
                self.stage = "nav"
        elif self.stage == "nav":
            if not self.wps:
                self.stage = "turn"
            else:
                w = self.wps[0]; d = w - p[:2]; dist = float(np.linalg.norm(d))
                e_now = abs(wrap(math.atan2(d[1], d[0]) - yaw))
                if dist < self.best_d - 0.1 or e_now < getattr(self, "best_e", 9.0) - 0.15:   # closer, or turned toward it
                    self.best_d, self.best_e, self.best_t = min(dist, self.best_d), min(e_now, getattr(self, "best_e", 9.0)), t
                elif t - self.best_t > 8.0:                    # no progress for 8 s: step back and plan again
                    self.backups = getattr(self, "backups", 0) + 1
                    ev("stuck", view=self.vi, xy=np.round(p[:2], 3).tolist(), waypoint=np.round(w, 3).tolist(), dist=round(dist, 2), backups=self.backups)
                    try:
                        perc.observe_only(f"cmd{self.seq}_stuck{self.backups}")
                    except Exception as e:
                        ev("map_error", reason=f"{type(e).__name__}: {e}")
                    if self.backups > 3:
                        ev("view_skipped", view=self.vi, reason="stuck"); self.vi += 1; self.backups = 0; self.view_t0 = None; self.stage = "plan_path"
                    else:
                        self.stage, self.backup_t0 = "backup", t
                    S["go2_cmd"] = (0.0, 0.0, 0.0); return
                if dist < (0.12 if len(self.wps) == 1 else 0.22):
                    self.wps.pop(0); self.best_d, self.best_e, self.best_t = 1e9, 9.0, t
                else:
                    e = wrap(math.atan2(d[1], d[0]) - yaw)
                    if abs(e) > 0.6:
                        wz = math.copysign(max(0.4, min(1.0, 1.6 * abs(e))), e)
                    else:
                        vx = min(0.55, 0.9 * dist + 0.1) * max(0.0, math.cos(e)); wz = float(np.clip(2.0 * e, -1.0, 1.0))
                        if self.depth_guard():
                            vx = 0.0
                            if self.guard_t0 is None:
                                self.guard_t0 = t; ev("depth_guard_stop")
                            elif t - self.guard_t0 > 3.0:          # something unmapped in front: learn it, step back, replan
                                try:
                                    perc.observe_only(f"cmd{self.seq}_guard")
                                except Exception as e:
                                    ev("map_error", reason=f"{type(e).__name__}: {e}")
                                self.guard_t0 = None; self.backups = getattr(self, "backups", 0) + 1
                                if self.backups > 3:
                                    ev("view_skipped", view=self.vi, reason="blocked"); self.vi += 1; self.backups = 0; self.view_t0 = None; self.stage = "plan_path"
                                else:
                                    self.stage, self.backup_t0 = "backup", t
                                S["go2_cmd"] = (0.0, 0.0, 0.0); return
                        else:
                            self.guard_t0 = None
        elif self.stage == "turn":
            e = wrap(math.radians(self.views[self.vi]["yaw_deg"]) - yaw)
            if self.turn_t0 is None:
                self.turn_t0 = t
            if abs(e) < 0.08 or t - self.turn_t0 > 10.0:
                self.stage, self.settle_t, self.turn_t0 = "settle", t, None
            else:
                wz = math.copysign(max(0.4, min(0.9, 1.5 * abs(e))), e)
        elif self.stage == "settle":
            if t - self.settle_t > 1.2:
                tag = f"cmd{self.seq}_view{self.vi}"
                keyframes(tag)
                sc = perc.scan(tag)
                sc["go2_pose"] = {"xy": np.round(p[:2], 3).tolist(), "yaw_deg": round(math.degrees(yaw), 1)}
                sc["planned_view"] = self.views[self.vi]
                self.scans.append(sc)
                ev("scan", tag=tag, cosmos_points=sc.get("cosmos_points"), dets=[{k: v for k, v in d.items() if k not in ("_rgb", "crop")} for d in sc.get("dets", [])], error=sc.get("error"))
                self.vi += 1; self.stage = "plan_path"; self.view_t0 = None; self.backups = 0
        if self.stage == "report":
            S["go2_cmd"] = (0.0, 0.0, 0.0)
            return self.report()
        S["go2_cmd"] = (vx, 0.0, wz)

    def report(self):
        allp = fuse(self.scans)
        outside = [{"xy": np.round(p["xy"], 3).tolist(), "z_top": p["z_top"], "sam3_score": p["best"]["score"]} for p in allp if not self.in_targets(p["xy"])]
        persons = [p for p in allp if self.in_targets(p["xy"])]
        for pp in persons:
            b = pp["best"]
            x0, y0, x1, y1 = b["crop"]
            pp["description"], pp["cosmos_latency"] = perc.describe(np.ascontiguousarray(b["_rgb"][y0:y1, x0:x1]))
        # what this survey could see: map seats in a scanned view's FOV, range and line of sight (for departures)
        visible = []
        for sc in self.scans:
            gp = sc.get("go2_pose")
            if not gp:
                continue
            C0 = np.array([gp["xy"]], float); yw = math.radians(gp["yaw_deg"])
            Ts = np.array([s["pos"] for s in SEM_SEATS], float)
            dv = Ts - C0; dist = np.linalg.norm(dv, axis=1); bear = np.arctan2(dv[:, 1], dv[:, 0])
            infov = (np.abs((bear - yw + np.pi) % (2 * np.pi) - np.pi) < math.radians(CAM_HFOV / 2 - 4)) & (dist > 0.6) & (dist < 4.0)
            los = line_of_sight(C0, Ts)[0]
            visible += [Ts[k].round(3).tolist() for k in np.nonzero(infov & los)[0]]
        dets_in = []
        for k_, pp in enumerate(persons):
            b = pp["best"]
            dets_in.append({"k": k_, "xy": [float(pp["xy"][0]), float(pp["xy"][1])], "table": pp["table"], "seat": pp["seat"],
                            "posture": b.get("vlm_posture") or pp["posture"], "appearance": b.get("appearance") or pp.get("description")})
        if args.identity == "baseline":                     # old behaviour, kept only as a labelled baseline
            FALLBACKS_USED.append({"id": "F6", "where": "go2 executor identity", "why": "--identity baseline: position-only person memory"})
            old_ = OLD_MEMP.update(persons, self.targets, S["sim_t"])
            cm_out = {"decisions": [{"k": k_, "id": p_["id"], "decision": "new arrival" if p_.get("new") else "known", "how": p_.get("identity")}
                                    for k_, p_ in enumerate(old_)], "log": ["baseline person memory"], "facts": []}
        else:
            cm_out = CM_AGENT.invoke({"detections": dets_in, "visible": visible, "regions": list(self.targets), "t": round(S["sim_t"], 2)})
        by_k = {d.get("k"): d for d in cm_out["decisions"] if d.get("k") is not None}
        for k_, pp in enumerate(persons):
            d = by_k.get(k_, {})
            pp["id"] = d.get("id", f"unknown_{k_}")
            pp["identity"] = d.get("how") or d.get("decision")
            pp["new"] = d.get("decision") == "new arrival"
        self.cm = {"decisions": cm_out["decisions"], "log": cm_out.get("log"), "facts": cm_out.get("facts"), "visible_seats": len(visible)}
        # simulator truth, for scoring only: nearest actor (layout people + the live customer) to each perceived person
        actors = {pid: person_xy(pp) for pid, pp in PEOPLE.items() if pid != customer.pid}
        actors[customer.pid] = customer.seat_xy if customer.phase == "seated" else customer.xy
        actor_table = {pid: PROPS[pp["seat"]]["table"] for pid, pp in PEOPLE.items() if pp.get("seat") and pid != customer.pid}
        actor_table[customer.pid] = customer.table if customer.phase == "seated" else None
        facts, mp = [], []
        for pp in persons:
            pos = [round(float(pp["xy"][0]), 3), round(float(pp["xy"][1]), 3), round(float(pp["z_med"]), 3)]
            ta = min(actors, key=lambda k: np.linalg.norm(actors[k] - pp["xy"]))
            rec_ = {"id": pp["id"], "new_arrival": bool(pp.get("new")), "identity": pp["identity"], "appearance": REG.customers.get(pp["id"], {}).get("appearance"),
                    "position": pos, "posture": pp["posture"], "table": pp["table"], "nearest_seat": pp["seat"], "seat_dist_m": pp["seat_dist_m"],
                    "views": pp["views"], "z_top": pp["z_top"], "description": pp["description"], "cosmos_latency": pp["cosmos_latency"],
                    "sam3_score": pp["best"]["score"], "cosmos_point_in_mask": pp["best"].get("cosmos_agree"), "n_points": pp["best"]["n_points"],
                    "range_m": pp["best"]["range_m"],
                    "truth_actor": ta, "truth_position_xy": np.round(actors[ta], 3).tolist(),
                    "truth_position_error_m": round(float(np.linalg.norm(actors[ta] - pp["xy"])), 3), "truth_table": actor_table.get(ta),
                    "truth_table_correct": actor_table.get(ta) == pp["table"]}
            mp.append(rec_)
            if pp["posture"] == "sitting" and pp["seat_dist_m"] < 1.0:
                facts.append({"s": pp["id"], "p": "sitting_at", "o": pp["table"], "source": "perception", "position": pos,
                              "description": pp["description"], "new_arrival": rec_["new_arrival"]})
        for d in self.cm["decisions"]:
            if d.get("decision") == "left":
                facts.append({"s": d["id"], "p": "left", "o": d.get("table"), "source": "perception (customer-memory agent)"})
        want = self.want
        hit = next((m for m in mp if m["id"] == want), None) if want else None
        n_plan, n_scan = len(self.views), len(self.scans)
        errs = [s.get("error") for s in self.scans if s.get("error")]
        complete = n_plan > 0 and n_scan >= max(1, math.ceil(0.6 * n_plan)) and not errs
        ok = complete and ((hit is not None) if self.skill == "locate_person" else True)
        reason = None if ok else (f"incomplete survey: {n_scan}/{n_plan} planned views scanned" + (f"; perception errors: {errs[:2]}" if errs else "")
                                  if not complete else f"{want} not found in {self.targets}")
        p, yaw, _ = go2_pose()
        measured = {"persons": mp, "target": want, "target_regions": self.regions, "new_arrivals": [m["id"] for m in mp if m["new_arrival"]],
                    "detections_outside_target_regions": outside, "view_plan": {"views": self.views, **self.plan_info}, "legs": self.legs,
                    "go2": {"start_xy": np.round(self.start[:2], 3).tolist(), "end_xy": np.round(p[:2], 3).tolist(), "end_yaw_deg": round(math.degrees(yaw), 1),
                            "path_m": round(self.path_len, 2), "views": len(self.scans)},
                    "methods": {
                        "viewpoints": "next-best-view coverage of the target regions on the occupancy map (seats + free cells), greedy gain minus travel",
                        "navigation": "A* on the inflated Nav2 occupancy map (+ remembered people as obstacles), pure pursuit; forward stop from the head depth camera",
                        "localisation": "simulator base pose (privileged odometry)",
                        "detection": f"{'Qwen3.5-35B' if args.vlm == 'qwen' else 'Cosmos-Reason2'} points at persons (posture, appearance); SAM 3 'person' masks accepted where a VLM point falls inside",
                        "position": "mask + D435i colour-aligned depth (observation model) -> 3D -> world; views fused (0.6 m)",
                        "table": "table of the nearest seat on the map to the measured position",
                        "identity": "Go2 customer-memory agent (LangGraph): position association, Qwen appearance re-identification, new arrivals, departures; persistent registry",
                        "truth": "simulator actors only in truth_* (scoring)"},
                    "customer_memory_agent": self.cm, "customer_registry": REG.customers,
                    "fallbacks": FALLBACKS_USED + [
                        {"id": "F7", "where": "go2 executor localisation", "why": "base pose for navigation and back-projection comes from the simulator (no odometry/localisation stack in this executor yet)"},
                        {"id": "S1", "where": "scenario", "why": "customer walk and door opening are scripted scenario actors, not robot behaviour"}],
                    "scans": [{**{k: v for k, v in s.items() if k != "dets"}, "dets": [{k: v for k, v in d.items() if k not in ("_rgb",)} for d in s.get("dets", [])]} for s in self.scans]}
        if hit:
            measured.update({"truth_position_error_m": hit["truth_position_error_m"], "measured_table": hit["table"], "truth_table": hit["truth_table"]})
        evid = sorted(os.path.join(EVD, f) for f in os.listdir(EVD) if f.startswith(f"cmd{self.seq}_") or f.startswith(f"key_cmd{self.seq}_"))
        return self.finish(ok, reason, facts, measured, evid)

    def finish(self, ok, reason, facts=None, measured=None, evid=None):
        S["go2_cmd"] = (0.0, 0.0, 0.0)
        res = {"seq": self.cmd.get("seq"), "skill": self.skill, "robot": self.cmd.get("robot"), "success": bool(ok), "failure_reason": reason,
               "facts": facts or [], "measured": measured or {}, "evidence": evid or [], "sim_t0": round(self.t0, 3), "sim_t1": round(S["sim_t"], 3),
               "wall_s": round(time.time() - self.w0, 2), "executor": NAME}
        jdump(os.path.join(RES_DIR, f"{self.seq}.json"), res)
        keyframes(f"res{self.seq}")
        ev("task_done", seq=self.seq, success=bool(ok), reason=reason, facts=facts or [], new_arrivals=(measured or {}).get("new_arrivals"))
        self.done = True
        return res


def unsupported(cmd, why):
    res = {"seq": cmd.get("seq"), "skill": cmd.get("skill"), "robot": cmd.get("robot"), "success": False, "failure_reason": why, "facts": [],
           "measured": {}, "evidence": [], "sim_t0": round(S["sim_t"], 3), "sim_t1": round(S["sim_t"], 3), "wall_s": 0.0, "executor": NAME}
    jdump(os.path.join(RES_DIR, f"{cmd.get('seq')}.json"), res)
    ev("task_rejected", seq=cmd.get("seq"), reason=why)


# ------------------------------------------------------------------------------------------------ main loop
def write_ready(busy):
    jdump(os.path.join(EXEC, "ready.json"), {"executor": NAME, "skills": SKILLS, "t_wall": time.time(), "sim_t": round(S["sim_t"], 3),
                                             "busy": busy, "customer": customer.phase, "go2_dead": S["go2_dead"], "pid": os.getpid()})


done = {os.path.splitext(f)[0] for f in os.listdir(RES_DIR) if f.endswith(".json")}
task, auto_done_t, auto_i = None, None, 0
AUTO = [tuple(x.strip().split("@", 1)) for x in args.auto_cmds.split(",") if x.strip()]
_dk = next((d for d in SEM.get("docks", []) if d.get("robot") == "go2"), None)
DOCK = (np.array(_dk["pose"][:2], float), float(_dk["pose"][2])) if _dk else (np.array([0.5, 1.7]), 90.0)
park = None
cap_period = 1.0 / args.cam_hz
last_cap, last_ready, last_live = -1e9, 0.0, 0.0
wall0, frames = time.time(), 0
door_t_open = max(0.0, customer.t_walk0 - 1.4)
marks = set()
write_ready(False)
ev("ready", usd=args.usd, customer_seat=customer.seat_id, door=door.info.get("hinge"))
stop_reason = None
try:
    while app.is_running():
        app.update(); frames += 1
        t = S["sim_t"]
        if S["err"]:
            REPORT["errors"].append({"step_callback": S["err"][-2000:]}); log("step error", S["err"][-800:]); S["err"] = None
        customer.update(t)
        if door.state == "closed" and t >= door_t_open and customer.phase in ("outside", "walking") and "door_open" not in marks:
            door.open(); marks.add("door_open"); ev("door_open", by="scripted door operator")
        if door.state == "opening" and customer.phase != "outside" and customer.xy[1] > 1.6:
            door.release(); ev("door_released_to_closer")
            door.closing_t = t
        if door.state == "closing" and t - getattr(door, "closing_t", t) > 6.0:
            door.rethrow(); ev("door_bolt_rethrown")
        if customer.phase == "walking" and customer.xy[1] > 0.0 and "through_door" not in marks:
            marks.add("through_door"); ev("customer_through_door", xy=np.round(customer.xy, 2).tolist()); keyframes("customer_through_door")
        if customer.phase == "seated" and "seated" not in marks:
            marks.add("seated"); ev("customer_seated", seat=customer.seat_id, table=customer.table, xy=np.round(customer.seat_xy, 3).tolist())
        if customer.phase == "seated" and t > customer.t_sit1 + 1.0 and "seated_key" not in marks:
            marks.add("seated_key"); keyframes("customer_seated")
        # cameras on the sim clock
        if t - last_cap >= cap_period - 1e-9 and t > 0:
            for name, c in cams.items():
                try:
                    if c["kind"] == "scene":
                        d, _ = c["sensor"].get_data("rgb")
                        if d is None:
                            continue
                        rgb = np.ascontiguousarray(np.array(d.numpy()[..., :3], dtype=np.uint8))
                    else:
                        raw = rig.fetch()
                        if raw is None:
                            continue
                        rgb = raw["rgb"]; LAST_RAW["go2"] = raw
                    LAST[name] = rgb; rec.frame(name, t, rgb)
                except Exception as e:
                    if len(REPORT["errors"]) < 60:
                        REPORT["errors"].append(f"capture {name}: {type(e).__name__}: {e}")
            last_cap = t
        # dry run: commands written to cmd/ on a schedule, exactly as the bridge would (no bridge in this test)
        if AUTO and auto_i < len(AUTO):
            sk, when = AUTO[auto_i]
            due = (customer.phase == "seated" and t >= customer.t_sit1 + float(when.split("+")[1] or 0)) if when.startswith("seated") else t >= float(when)
            if due and task is None:
                seq = "%04d" % (auto_i + 1)
                cmd = {"seq": seq, "robot": "go2", "skill": sk, "t_wall": time.time(),
                       "params": {"targets": ["seating_area"]} if sk == "survey" else {"person": args.arrival_id},
                       "note": "dry-run command written by the executor's --auto-cmds (standalone test, no bridge)"}
                if not os.path.exists(os.path.join(CMD_DIR, seq + ".json")):
                    jdump(os.path.join(CMD_DIR, seq + ".json"), cmd)
                ev("auto_cmd_written", seq=seq, skill=sk, when=when)
                auto_i += 1
        # commands
        if task is None:
            for f in sorted(os.listdir(CMD_DIR)):
                if not f.endswith(".json") or os.path.splitext(f)[0] in done:
                    continue
                stem = os.path.splitext(f)[0]
                try:
                    cmd = json.load(open(os.path.join(CMD_DIR, f), encoding="utf-8"))
                except Exception:
                    continue           # partially written; retry next loop
                cmd.setdefault("seq", stem)
                done.add(stem)
                if cmd.get("skill") in SKILLS:
                    park = None
                    try:
                        task = Survey(cmd)
                    except Exception:
                        tb = traceback.format_exc(); REPORT["errors"].append({"task_init": tb[-2000:]}); log(tb)
                        unsupported(cmd, "executor error: " + tb.strip().splitlines()[-1][:300]); task = None
                else:
                    unsupported(cmd, f"skill {cmd.get('skill')!r} not offered by {NAME} (offers {SKILLS})")
                break
        if task is not None:
            try:
                r = task.step(t)
            except Exception:
                tb = traceback.format_exc(); REPORT["errors"].append({"task": tb[-2000:]}); log(tb)
                if not task.done:
                    task.finish(False, "executor error: " + tb.strip().splitlines()[-1][:300])
            if task is not None and task.done:
                if AUTO and auto_i >= len(AUTO) and str(task.seq) == "%04d" % len(AUTO):
                    auto_done_t = t
                task = None
                if not args.no_dock_return:
                    pr, _, _ = go2_pose()
                    OCC.set_people([tr["xy"] for tr in MEMP.tracks.values()])
                    rr = OCC.astar(pr[:2], DOCK[0])
                    park = {"wps": [np.array(w) for w in rr[0]] if rr else [], "yaw": DOCK[1]} if rr else None
                    if park:
                        ev("parking", to=np.round(DOCK[0], 2).tolist())
        if task is None and park is not None:         # idle behaviour: drive back to the dock (A*), then stand
            pr, yaw_, _ = go2_pose(); vx_ = wz_ = 0.0
            if park["wps"]:
                w = park["wps"][0]; d = w - pr[:2]; dist = float(np.linalg.norm(d))
                if dist < (0.12 if len(park["wps"]) == 1 else 0.22):
                    park["wps"].pop(0)
                else:
                    e = wrap(math.atan2(d[1], d[0]) - yaw_)
                    if abs(e) > 0.6:
                        wz_ = math.copysign(max(0.4, min(1.0, 1.6 * abs(e))), e)
                    else:
                        vx_ = min(0.5, 0.9 * dist + 0.1) * max(0.0, math.cos(e)); wz_ = float(np.clip(2.0 * e, -1.0, 1.0))
            else:
                e = wrap(math.radians(park["yaw"]) - yaw_)
                if abs(e) < 0.1:
                    park = None; ev("parked")
                else:
                    wz_ = math.copysign(max(0.4, min(0.9, 1.5 * abs(e))), e)
            S["go2_cmd"] = (vx_, 0.0, wz_)
        if task is None and time.time() - last_ready > 1.0:
            write_ready(False); last_ready = time.time()
        if time.time() - last_live > 1.0:
            p, yaw, _ = go2_pose()
            jdump(os.path.join(EXEC, "live_state.json"), {"sim_t": round(t, 3), "wall": time.time(), "frames": frames, "customer": customer.phase,
                  "customer_xy": np.round(customer.xy, 3).tolist(), "go2_xy": np.round(p[:2], 3).tolist(), "go2_yaw_deg": round(math.degrees(yaw), 1),
                  "go2_cmd": S["go2_cmd"], "task": task.seq if task else None, "door": door.state,
                  "rtf": round(t / max(time.time() - wall0, 1e-6), 3)})
            last_live = time.time()
        if os.path.exists(os.path.join(RUN_DIR, "STOP")) or os.path.exists(os.path.join(EXEC, "STOP")):
            stop_reason = "STOP file"; break
        if auto_done_t is not None and args.exit_after_auto >= 0 and t - auto_done_t >= args.exit_after_auto:
            stop_reason = "dry run finished"; break
        if args.max_wall > 0 and time.time() - wall0 > args.max_wall:
            stop_reason = f"wall limit {args.max_wall}s"; break
except Exception:
    REPORT["errors"].append({"main_loop": traceback.format_exc()}); stop_reason = "exception"
    log(traceback.format_exc())
wall = time.time() - wall0
ev("stopping", reason=stop_reason)
REPORT["timing"] = {"sim_seconds": round(S["sim_t"], 3), "wall_seconds": round(wall, 1), "real_time_factor": round(S["sim_t"] / max(wall, 1e-6), 3),
                    "frames": frames, "go2_policy_ms_median": round(float(np.median(S["go2_ms"])), 3) if S["go2_ms"] else None}
REPORT["stop_reason"] = stop_reason
REPORT["recorded_frames"] = dict(rec.counts)
jdump(os.path.join(EXEC, "report.json"), REPORT)
sub = None
rec.close()
try:
    REPORT["videos"] = build_videos(REC, args.cam_hz)
except Exception:
    REPORT["errors"].append({"videos": traceback.format_exc()})
jdump(os.path.join(EXEC, "report.json"), REPORT)
log("done", REPORT["timing"], REPORT.get("videos", {}).get("videos"))
app.close()
