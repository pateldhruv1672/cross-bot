"""Isaac Sim 6.2 standalone scene + safe HTTP bridge.

Run ONLY with Isaac Sim's python.sh, not a normal virtualenv. The bridge is
intentionally localhost-only, serializes Kit calls onto the simulation thread,
and rejects commands until named joint mappings are explicitly configured.

Isaac Sim 6.2 still includes these deprecated Core API compatibility wrappers.
They are used here for a minimal readable research prototype; migrate to the
Core Experimental API for long-term maintenance.
"""
import argparse
import base64
import io
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

parser = argparse.ArgumentParser()
parser.add_argument("--headless", action="store_true")
parser.add_argument("--port", type=int, default=8765)
parser.add_argument("--asset-root", default=None, help="Path to Isaac asset root containing Isaac/Robots")
parser.add_argument("--g1-usd", default=None, help="Custom G1 + Revo2 USD; stock G1 does not model Revo2")
parser.add_argument("--joint-map", default="configs/sim_joint_map.json")
parser.add_argument("--simready", default=None, help="Optional locally downloaded, licensed SimReady prop manifest")
parser.add_argument("--camera-mounts", default=None, help="JSON camera parent-prim mounts, verified against each USD")
parser.add_argument("--warehouse", dest="warehouse", action="store_true", default=True,
                     help="Load the Isaac Sim Simple_Warehouse environment instead of a bare ground plane (default on)")
parser.add_argument("--no-warehouse", dest="warehouse", action="store_false", help="Use a bare ground plane instead")
args = parser.parse_args()

# CRITICAL: no Omniverse imports before SimulationApp is instantiated.
from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": args.headless})
import numpy as np
from pxr import UsdGeom, UsdPhysics, Gf, Usd
from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.core.api.objects import DynamicSphere, FixedCuboid
from isaacsim.storage.native import get_assets_root_path

ROOT = Path(__file__).resolve().parent.parent
conf_path = Path(args.joint_map)
if not conf_path.is_absolute():
    conf_path = ROOT/conf_path
joint_map = json.loads(conf_path.read_text()) if conf_path.exists() else {}
asset_root = args.asset_root or get_assets_root_path()
if not asset_root:
    raise RuntimeError("Isaac asset root unavailable; set --asset-root to a valid Isaac Sim assets folder")

world = World(stage_units_in_meters=1.0, physics_dt=1/120, rendering_dt=1/30)
warehouse_loaded = False
if args.warehouse:
    try:
        add_reference_to_stage(
            usd_path=asset_root.rstrip("/") + "/Isaac/Environments/Simple_Warehouse/warehouse.usd",
            prim_path="/World/warehouse",
        )
        warehouse_loaded = True
    except Exception:
        warehouse_loaded = False
if not warehouse_loaded:
    world.scene.add_default_ground_plane()
# Spread out with real clearance so robots don't visually overlap; each pair
# shares a working area but stands well clear of its neighbor.
robot_assets = {
    "xarm_left": ("Ufactory/xarm7/xarm7.usd", (-0.25, -0.4, 0)),
    "xarm_right": ("Ufactory/xarm7/xarm7.usd", (-0.25, 0.4, 0)),
    "g1_revo2": ("Unitree/G1/g1.usd", (3.0, -1.2, 0.8)),
    "go2": ("Unitree/Go2/go2.usd", (3.0, 1.5, 0.4)),
}
class CompositeArticulation:
    """Aggregates multiple PhysX articulation roots under one robot name.

    Some official robot USD assets (e.g. the bundled UFactory xArm7) split the
    arm and the mimic-jointed gripper into separate ArticulationRootAPI prims
    instead of one combined articulation. This exposes them as one flat,
    name-indexed articulation so the rest of the bridge can treat every robot
    uniformly.
    """

    def __init__(self, wrappers):
        self._wrappers = wrappers

    def _effective_wrappers(self):
        # Some assets (e.g. the bundled UFactory xArm7) tag two prims with
        # ArticulationRootAPI that PhysX resolves to the same underlying
        # articulation; each wrapper then reports an identical dof_names list.
        # Keep only the first wrapper for each distinct DOF set so joint
        # counts and names are not silently doubled.
        seen = []
        result = []
        for w in self._wrappers:
            names = tuple(w.dof_names)
            if names in seen:
                continue
            seen.append(names)
            result.append(w)
        return result

    def _offsets(self):
        offsets = []
        offset = 0
        for w in self._effective_wrappers():
            offsets.append(offset)
            offset += len(w.dof_names)
        return offsets

    @property
    def dof_names(self):
        names = []
        for w in self._effective_wrappers():
            names.extend(w.dof_names)
        return names

    @property
    def num_dof(self):
        return sum(w.num_dof for w in self._effective_wrappers())

    def get_joint_positions(self):
        return np.concatenate([w.get_joint_positions() for w in self._effective_wrappers()])

    def apply_action(self, action):
        positions = np.asarray(action.joint_positions)
        indices = np.asarray(action.joint_indices)
        for wrapper, offset in zip(self._effective_wrappers(), self._offsets()):
            n = len(wrapper.dof_names)
            mask = (indices >= offset) & (indices < offset + n)
            if np.any(mask):
                wrapper.apply_action(ArticulationAction(
                    joint_positions=positions[mask],
                    joint_indices=indices[mask] - offset,
                ))


robots = {}
articulation_paths = {}
status = {"scene_ready": False, "warnings": [], "camera_keys": [], "asset_root": asset_root}
for name, (path, position) in robot_assets.items():
    prim_path = f"/World/{name}"
    usd = args.g1_usd if name == "g1_revo2" and args.g1_usd else asset_root.rstrip('/') + "/Isaac/Robots/" + path
    add_reference_to_stage(usd_path=usd, prim_path=prim_path)
    # Set robot root pose before physics initialization.
    prim = world.stage.GetPrimAtPath(prim_path) if hasattr(world, "stage") else None
    if prim is None or not prim.IsValid():
        import omni.usd
        prim = omni.usd.get_context().get_stage().GetPrimAtPath(prim_path)
    # Some official assets (e.g. Unitree Go2) gate the physics layer behind a
    # "Physics" variant set that defaults to "None" (visuals-only); select the
    # PhysX variant so joints/ArticulationRootAPI actually compose onto the stage.
    variant_sets = prim.GetVariantSets()
    if "Physics" in variant_sets.GetNames():
        physics_vset = variant_sets.GetVariantSet("Physics")
        if "physx" in physics_vset.GetVariantNames():
            physics_vset.SetVariantSelection("physx")
    # Some official assets (e.g. Unitree Go2) split geometry/physics/sensors
    # behind USD payload arcs that a plain reference does not auto-load.
    prim.Load(Usd.LoadWithDescendants)
    xf = UsdGeom.Xformable(prim)
    translate_op = next(
        (op for op in xf.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeTranslate),
        None,
    )
    if translate_op is None:
        translate_op = xf.AddTranslateOp()
    translate_op.Set(Gf.Vec3d(*position))
    articulation_roots = [str(p.GetPath()) for p in Usd.PrimRange(prim)
                          if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if not articulation_roots:
        raise RuntimeError(f"No articulation root found in {name}. "
                           "Inspect the downloaded USD; the robot cannot be controlled safely.")
    articulation_paths[name] = articulation_roots
    sub_wrappers = []
    for i, root in enumerate(articulation_roots):
        w = SingleArticulation(prim_path=root, name=f"{name}_{i}")
        world.scene.add(w)
        sub_wrappers.append(w)
    robots[name] = sub_wrappers[0] if len(sub_wrappers) == 1 else CompositeArticulation(sub_wrappers)
    if name == "g1_revo2" and not args.g1_usd:
        status["warnings"].append("Stock G1 USD lacks verified Revo2 finger mapping; supply --g1-usd for actual G1 policy control")

# Primitive physics props make a reproducible baseline even without third-party assets.
world.scene.add(FixedCuboid(prim_path="/World/table", name="table", position=np.array([0.45, 0, 0.39]),
                           scale=np.array([0.9, 0.8, 0.75]), color=np.array([0.5, 0.48, 0.45])))
world.scene.add(DynamicSphere(prim_path="/World/red_ball", name="red_ball", position=np.array([0.20, -0.08, 0.82]),
                             radius=0.035, color=np.array([0.95, 0.12, 0.12])))
world.scene.add(FixedCuboid(prim_path="/World/cyan_bowl", name="cyan_bowl", position=np.array([0.25, 0.07, 0.78]),
                           scale=np.array([0.14, 0.14, 0.02]), color=np.array([0.12, 0.80, 0.89])))

# Optional external SimReady props: only local USDs the user explicitly downloaded.
if args.simready:
    manifest = json.loads(Path(args.simready).read_text())
    for idx, prop in enumerate(manifest.get("props", [])):
        usd = prop.get("local_usd")
        if not usd or not Path(usd).is_file():
            raise FileNotFoundError(f"SimReady prop '{prop.get('name')}' has no valid local_usd")
        prim_path = f"/World/SimReadyProp{idx}"
        add_reference_to_stage(usd_path=str(Path(usd).resolve()), prim_path=prim_path)
        import omni.usd
        prim = omni.usd.get_context().get_stage().GetPrimAtPath(prim_path)
        UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(*prop.get("world_position", [0, 0, 0])))

# Camera setup is best-effort and reported. Missing images block VLA inference.
cameras = {}
try:
    from isaacsim.sensors.camera import Camera
    overhead = Camera(prim_path="/World/overhead_camera", name="overhead_camera",
                      position=np.array([0.25, 0.0, 2.4]), resolution=(224, 224), frequency=15)
    world.scene.add(overhead)
    overhead.initialize()
    cameras["overhead"] = overhead
except Exception as exc:
    status["warnings"].append(f"Camera sensor unavailable: {exc}")

# Optional per-robot cameras attached to an EXISTING articulated link (not a
# mislabelled overhead camera). Every configured link must really exist.
if args.camera_mounts:
    from isaacsim.sensors.camera import Camera
    mounts = json.loads(Path(args.camera_mounts).read_text())
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    for key, spec in mounts.items():
        parent = spec.get("parent_prim", "")
        if not parent or not stage.GetPrimAtPath(parent).IsValid():
            raise RuntimeError(f"Camera {key}: invalid parent_prim {parent!r}. Inspect the USD tree.")
        # Isaac Sim cameras look down their own local -Z by default (identity
        # orientation). A camera parented at a link's origin with no rotation
        # commonly looks straight into that link's own body -- verified empirically
        # per-mount (see docs/ISAAC_SIM.md); "orientation_wxyz" lets a mount
        # correct for that instead of being silently stuck pointed into solid mesh.
        camera = Camera(prim_path=parent.rstrip("/") + "/cogport_" + key,
                        name="cogport_" + key,
                        translation=np.asarray(spec.get("translation", [0,0,0]), dtype=float),
                        orientation=np.asarray(spec.get("orientation_wxyz", [1,0,0,0]), dtype=float),
                        resolution=tuple(spec.get("resolution", [640,480])),
                        frequency=int(spec.get("frequency", 30)))
        world.scene.add(camera)
        camera.initialize()
        cameras[key] = camera

world.reset()
if not args.headless:
    try:
        import omni.usd
        # Elevated 3/4 view framing the whole spread-out scene, not Kit's
        # arbitrary default camera pose (which can look up from below/behind
        # and make an upright robot appear inverted on screen).
        stage = omni.usd.get_context().get_stage()
        persp_prim = stage.GetPrimAtPath("/OmniverseKit_Persp")
        if persp_prim.IsValid():
            xf = UsdGeom.Xformable(persp_prim)
            xf.ClearXformOpOrder()
            xf.AddTranslateOp().Set(Gf.Vec3d(5.0, -5.0, 4.0))
            xf.AddRotateXYZOp().Set(Gf.Vec3d(-55.0, 0.0, 40.0))
        else:
            status["warnings"].append("Viewport camera prim /OmniverseKit_Persp not found; using Kit default pose")
    except Exception as exc:
        status["warnings"].append(f"Viewport camera framing failed: {exc}")
for name, robot in robots.items():
    try:
        status[name] = {"joints": list(robot.dof_names), "dofs": int(robot.num_dof)}
    except Exception as exc:
        status["warnings"].append(f"Articulation inspection failed for {name}: {exc}")
status["camera_keys"] = list(cameras)
status["articulation_roots"] = articulation_paths
status["scene_ready"] = True

initial = {"red_ball": [0.20, -0.08, 0.82], "cyan_bowl": [0.25, 0.07, 0.78]}
requests = queue.Queue()


def gather_observation(robot_name):
    if robot_name not in robots:
        raise ValueError("Unknown robot")
    joint_names = list(robots[robot_name].dof_names)
    joint_positions = robots[robot_name].get_joint_positions().tolist()
    obj_pos, _ = world.scene.get_object("red_ball").get_world_pose()
    goal_pos, _ = world.scene.get_object("cyan_bowl").get_world_pose()
    obj = np.asarray(obj_pos)
    goal = np.asarray(goal_pos)
    # Simple independent pose-based success proxy, not contact/grasp ground truth.
    placed = bool(np.linalg.norm(obj[:2] - goal[:2]) < 0.09 and abs(obj[2]-goal[2]) < 0.15)
    lifted = bool(obj[2] > initial["red_ball"][2] + 0.08)
    images = {}
    for key, cam in cameras.items():
        try:
            from PIL import Image
            image = cam.get_rgba()
            if image is not None:
                buffer = io.BytesIO()
                Image.fromarray(np.uint8(image[..., :3])).save(buffer, format="PNG")
                images[key] = base64.b64encode(buffer.getvalue()).decode()
        except Exception as exc:
            status["warnings"].append(f"Camera {key} capture failure: {exc}")
    return {"robot": robot_name, "joint_names": joint_names, "joint_positions": joint_positions,
            "images_png_base64": images, "objects": {
                "red_ball": {"xyz": obj.tolist(), "frame": "world"},
                "cyan_bowl": {"xyz": goal.tolist(), "frame": "world"}},
            "verified": {"pick_object": lifted, "place_object": placed, "task_complete": placed},
            "verification_method": "world_pose_heuristic_not_grasp_contact"}


def run_command(payload):
    name, targets = payload.get("robot"), payload.get("targets", {})
    if name not in robots or not isinstance(targets, dict):
        return {"ok": False, "error": "Unknown robot or malformed targets"}
    allowed = joint_map.get(name, {}).get("allowed_joint_names", [])
    if not allowed:
        return {"ok": False, "error": "NO_APPROVED_JOINT_MAP; inspect /status and populate configs/sim_joint_map.json"}
    if name == "g1_revo2" and not args.g1_usd:
        return {"ok": False, "error": "G1 Revo2 USD not configured"}
    joints = list(robots[name].dof_names)
    actual = robots[name].get_joint_positions()
    values, indices = [], []
    max_delta = joint_map[name].get("max_delta_rad", 0.06)
    for joint, value in targets.items():
        if joint not in allowed or joint not in joints:
            return {"ok": False, "error": f"Unapproved or nonexistent joint: {joint}"}
        idx = joints.index(joint)
        value = float(value)
        if not np.isfinite(value) or abs(value - float(actual[idx])) > max_delta:
            return {"ok": False, "error": f"Unsafe joint delta: {joint}"}
        indices.append(idx)
        values.append(value)
    if not values:
        return {"ok": False, "error": "Empty targets"}
    robots[name].apply_action(ArticulationAction(joint_positions=np.asarray(values), joint_indices=np.asarray(indices)))
    return {"ok": True, "applied_joint_names": list(targets)}


def process_request(route, body):
    u = urlparse(route)
    if u.path == "/status":
        return status
    if u.path == "/prims":
        name = parse_qs(u.query).get("robot", [None])[0]
        if name not in robots:
            return {"error": "Unknown robot"}
        import omni.usd
        root = omni.usd.get_context().get_stage().GetPrimAtPath(f"/World/{name}")
        return {"robot": name, "prims": [str(p.GetPath()) for p in Usd.PrimRange(root)
                if any(token in p.GetName().lower() for token in ("head", "camera", "wrist", "hand", "torso"))]}
    if u.path == "/observe":
        name = parse_qs(u.query).get("robot", [None])[0]
        return gather_observation(name)
    if u.path == "/command":
        return run_command(body)
    if u.path == "/reset":
        # Reset the entire scene so all robot/prop states are reproducible.
        world.reset()
        return {"ok": True, "note": "World reset; confirm initial prop poses and policy buffer reset"}
    return {"error": "Unknown endpoint"}


class Handler(BaseHTTPRequestHandler):
    def _serve(self, post=False):
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length)) if post and length else None
            finished = threading.Event()
            reply = {}
            requests.put((self.path, payload, finished, reply))
            if not finished.wait(30):
                raise TimeoutError("Isaac main loop did not respond")
            result = reply.get("data", {"error": "No response"})
            status_code = 200 if "error" not in result else 400
        except Exception as exc:
            result, status_code = {"error": str(exc)}, 500
        data = json.dumps(result).encode()
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._serve(False)

    def do_POST(self):
        self._serve(True)

    def log_message(self, fmt, *a):
        pass


server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
print(f"[cogport] Isaac Sim bridge listening at http://127.0.0.1:{args.port}")
print("[cogport] Joint names:", json.dumps({k: v for k, v in status.items() if k in robots}, indent=2))
try:
    while simulation_app.is_running():
        # Headless means "no GUI window", not "no rendering": camera sensors
        # still need the render pass to populate get_rgba(), so always render.
        world.step(render=True)
        for _ in range(10):
            try:
                route, body, finished, reply = requests.get_nowait()
            except queue.Empty:
                break
            try:
                reply["data"] = process_request(route, body)
            except Exception as exc:
                reply["data"] = {"error": str(exc)}
            finally:
                finished.set()
finally:
    server.shutdown()
    simulation_app.close()
