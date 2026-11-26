"""ArUco fiducials on FIXED fixtures of the xArm coffee station (coffee machine, handover coaster, tray), and their
measurement from the robot's own cameras. Cups are never tagged: their pose comes from SAM 3 + depth (manip.py).

Tags are flat, matte, non-colliding printed stickers (a textured quad 0.6 mm above the surface, no physics API), so they
change the rendered images only, never contacts or the planner scene. Layout (all poses in the PARENT frame):

  machine  frame: origin = footprint centre on the table top, +x = front direction (geo machine facing), +z up
           ids 0, 1: 60 mm markers on the machine top, front-left / front-right
  handover frame: coaster centre on the table top, axes = station axes      id 2: 50 mm marker beside the coaster
  tray     frame: tray root (centre of the base bottom), +x along its length id 3: 40 mm marker in a base corner

Marker frame = OpenCV ArUco convention (corner 0 top-left at (-s/2, +s/2, 0), x right, y up, z out of the surface).
The quad's texture coordinates are chosen so that the USD quad frame IS that marker frame.

Measurement: detect() returns per-tag T_world_tag (cv2 SOLVEPNP_IPPE_SQUARE on the 4 refined corners) with reprojection
error and pixel size; fixture_poses() turns them into machine (x, y, facing), handover xy and tray (x, y, yaw), averaging
the two machine tags (position mean, circular yaw mean). Nothing here reads simulator state; truth is used only by the
caller's evaluation."""
from __future__ import annotations
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import numpy as np

DICT = "DICT_4X4_50"
BORDER_MODULES = 1            # white quiet zone (in marker modules) around the 6-module black marker in the texture
MODULES = 6                   # 4x4 data + 1-module black border on each side
TAGS = [
    {"id": 0, "parent": "machine", "size": 0.060, "xy": (-0.075, +0.075), "label": "machine_top_front_left"},
    {"id": 1, "parent": "machine", "size": 0.060, "xy": (-0.075, -0.075), "label": "machine_top_front_right"},
    {"id": 2, "parent": "handover", "size": 0.050, "xy": (0.0, 0.105), "label": "handover_coaster"},
    {"id": 3, "parent": "tray", "size": 0.040, "xy": None, "label": "tray_corner"},
]
LIFT_M = 0.0006


def _Rz(yaw):
    c, s = math.cos(yaw), math.sin(yaw); R = np.eye(4); R[:2, :2] = [[c, -s], [s, c]]; return R


def _T(xyz, yaw=0.0):
    M = _Rz(yaw); M[:3, 3] = xyz; return M


def texture_side(size):
    """Edge length of the printed square incl. the white quiet zone."""
    return size * (MODULES + 2 * BORDER_MODULES) / MODULES


def parent_frames(geo: Dict, sc: Dict) -> Dict[str, np.ndarray]:
    """World (station-frame) poses of the tag parents for this scene, from the SCENE DEFINITION (used to place tags and,
    separately, as evaluation truth)."""
    m = geo["machine"]; top = float(geo["top"])
    out = {"machine": _T((m["pos"][0], m["pos"][1], top), math.radians(float(m["facing"])))}
    fx = sc.get("fixtures") or {}
    if "handover_spot" in fx:
        out["handover"] = _T(fx["handover_spot"]["pos"])
    if "tray" in fx:
        t = fx["tray"]; out["tray"] = _T(t["pos"], math.radians(float(t["yaw_deg"])))
    return out


def tag_in_parent(tag: Dict, geo: Dict, sc: Dict) -> np.ndarray:
    """4x4 parent <- marker."""
    if tag["parent"] == "machine":
        w, d, h = geo["machine"]["dims"]
        x = d / 2 + tag["xy"][0] - texture_side(tag["size"]) / 2     # front edge minus inset
        return _T((x, tag["xy"][1], h + LIFT_M), -math.pi / 2)        # marker x points to the machine's right
    if tag["parent"] == "handover":
        return _T((tag["xy"][0], tag["xy"][1], LIFT_M))
    if tag["parent"] == "tray":
        t = sc["fixtures"]["tray"]
        if t.get("tag_xy") is not None:          # declared sticker position in the tray frame (cafe flat tray, layout.yaml fiducial.xy)
            return _T((float(t["tag_xy"][0]), float(t["tag_xy"][1]), float(t.get("floor", 0.008)) + LIFT_M))
        L, W, H = t["size"]; e = texture_side(tag["size"]) / 2 + 0.012 + 0.006
        return _T((L / 2 - e, W / 2 - e, 0.008 + LIFT_M))
    raise ValueError(tag["parent"])


def truth(geo: Dict, sc: Dict) -> Dict[int, np.ndarray]:
    pf = parent_frames(geo, sc)
    return {t["id"]: pf[t["parent"]] @ tag_in_parent(t, geo, sc) for t in TAGS if t["parent"] in pf}


# ----------------------------------------------------------------------------------------------- textures and USD
def marker_png(tag_id: int, out_dir, px_per_module: int = 60) -> str:
    import cv2
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT))
    mk = cv2.aruco.generateImageMarker(d, int(tag_id), MODULES * px_per_module)
    b = BORDER_MODULES * px_per_module
    img = cv2.copyMakeBorder(mk, b, b, b, b, cv2.BORDER_CONSTANT, value=255)
    p = Path(out_dir) / f"aruco_{DICT.lower()}_id{tag_id}.png"; p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), img); return str(p)


def add_tags(stage, root: str, geo: Dict, sc: Dict, tex_dir, parent_prims: Optional[Dict[str, str]] = None) -> List[Dict]:
    """Define the sticker quads under `root` (a per-episode path, e.g. the task path that reset() clears). Returns what
    was placed (id, world pose) for the episode metadata."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
    placed = []
    T_true = truth(geo, sc)
    UsdGeom.Xform.Define(stage, root)
    for t in TAGS:
        if t["id"] not in T_true:
            continue
        tex = Path(tex_dir) / f"aruco_{DICT.lower()}_id{t['id']}.png"
        if not tex.exists():
            raise FileNotFoundError(tex)
        pprim = (parent_prims or {}).get(t["parent"])      # e.g. the rigid tray body: the sticker moves with it
        path = f"{pprim}/aruco_tag_{t['id']}" if pprim else f"{root}/tag_{t['id']}"
        e = texture_side(t["size"]) / 2
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr([Gf.Vec3f(-e, -e, 0), Gf.Vec3f(e, -e, 0), Gf.Vec3f(e, e, 0), Gf.Vec3f(-e, e, 0)])
        mesh.CreateFaceVertexCountsAttr([4]); mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 4); mesh.SetNormalsInterpolation("vertex")
        mesh.CreateDoubleSidedAttr(False)
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set(Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)]))
        M = tag_in_parent(t, geo, sc) if pprim else T_true[t["id"]]
        xf = UsdGeom.Xformable(mesh); xf.ClearXformOpOrder()
        xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Matrix4d(*M.T.flatten().tolist()))
        mat = UsdShade.Material.Define(stage, path + "/mat")
        sh = UsdShade.Shader.Define(stage, path + "/mat/surface"); sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.95)
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        rd = UsdShade.Shader.Define(stage, path + "/mat/st"); rd.CreateIdAttr("UsdPrimvarReader_float2")
        rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tx = UsdShade.Shader.Define(stage, path + "/mat/tex"); tx.CreateIdAttr("UsdUVTexture")
        tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(tex).replace("\\", "/"))
        tx.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
        tx.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        placed.append({"id": t["id"], "label": t["label"], "size_m": t["size"], "T_world_tag": T_true[t["id"]].round(6).tolist(),
                       "parent_prim": pprim, "why": "tray pose estimate of the xArm (bird-eye ArUco)" if pprim else None})
    return placed


# ----------------------------------------------------------------------------------------------- measurement
def detect(rgb: np.ndarray, K: np.ndarray, T_world_cam: np.ndarray, dist: Optional[np.ndarray] = None) -> List[Dict]:
    """T_world_cam = world <- OPTICAL frame (x right, y down, z forward)."""
    import cv2
    sizes = {t["id"]: t["size"] for t in TAGS}
    grey = rgb if rgb.ndim == 2 else cv2.cvtColor(rgb[..., :3], cv2.COLOR_RGB2GRAY)
    prm = cv2.aruco.DetectorParameters(); prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICT)), prm)
    corners, ids, _ = det.detectMarkers(grey)
    out = []
    if ids is None:
        return out
    dist = np.zeros(5) if dist is None else dist
    for c, i in zip(corners, ids.ravel()):
        i = int(i)
        if i not in sizes:
            continue
        s = sizes[i] / 2
        obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float64)
        img = c.reshape(4, 2).astype(np.float64)
        ok, rv, tv = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        proj, _ = cv2.projectPoints(obj, rv, tv, K, dist)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
        Tc = np.eye(4); Tc[:3, :3] = cv2.Rodrigues(rv)[0]; Tc[:3, 3] = tv.ravel()
        out.append({"id": i, "T_world_tag": T_world_cam @ Tc, "reproj_px": err, "corners_px": img.tolist(), "side_px": float(np.mean(np.linalg.norm(img - np.roll(img, 1, 0), axis=1))),
                    "range_m": float(np.linalg.norm(tv))})
    return out


def support_z(tag_id: int, geo: Dict, sc: Dict) -> float:
    """Height of the surface a tag is printed on, from the FIXED station model (table top, machine model height, tray
    model base thickness); no per-episode pose enters."""
    t = next(t for t in TAGS if t["id"] == tag_id); top = float(geo["top"])
    if t["parent"] == "machine":
        return top + float(geo["machine"]["dims"][2]) + LIFT_M
    if t["parent"] == "tray":
        return top + 0.008 + LIFT_M
    return top + LIFT_M


def plane_pose(det: Dict, K: np.ndarray, T_world_cam: np.ndarray, plane_z: float, dist: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """Marker pose from its 4 image corners intersected with the known horizontal support plane (z = plane_z). Removes
    the range (scale) error of the single-tag PnP: at 20-30 px a ~0.5 px corner bias is a 3-7 % range error, while the
    ray directions stay accurate. Returns world <- marker (upright), or None if a ray misses the plane."""
    import cv2
    px = np.asarray(det["corners_px"], np.float64).reshape(-1, 1, 2)
    und = cv2.undistortPoints(px, K, np.zeros(5) if dist is None else dist).reshape(-1, 2)
    R, o = T_world_cam[:3, :3], T_world_cam[:3, 3]
    P = []
    for u, v in und:
        d = R @ np.array([u, v, 1.0])
        if abs(d[2]) < 1e-9:
            return None
        s = (plane_z - o[2]) / d[2]
        if s <= 0:
            return None
        P.append(o + s * d)
    P = np.array(P)                                  # corners 0..3 = TL, TR, BR, BL of the marker (x right, y up)
    ex = (P[1] - P[0]) + (P[2] - P[3]); ey = (P[0] - P[3]) + (P[1] - P[2])
    yaw = math.atan2(ex[1] - ey[0], ex[0] + ey[1])   # mean of the x-edge heading and the y-edge heading minus 90 deg
    M = _T(P.mean(axis=0), yaw); M[2, 3] = plane_z
    return M


def plane_detect(rgb, K, T_world_cam, geo, sc, dist=None) -> List[Dict]:
    """detect() + plane_pose(): T_world_tag replaced by the plane solve, PnP pose kept as T_world_tag_pnp."""
    out = []
    for d in detect(rgb, K, T_world_cam, dist):
        M = plane_pose(d, K, T_world_cam, support_z(d["id"], geo, sc), dist)
        if M is None:
            continue
        d = dict(d, T_world_tag_pnp=d["T_world_tag"], T_world_tag=M, solve="plane"); out.append(d)
    return out


def _yaw(M):
    return math.atan2(M[1, 0], M[0, 0])


def fixture_poses(dets: Sequence[Dict], geo: Dict, sc: Dict, upright: bool = True) -> Dict:
    """Parent poses implied by the detected tags. Machine: mean of its tags (circular yaw mean) -> pos xy + facing deg.
    The machine's interaction features follow from the measured pose through coffee_station.magnifica_features (caller)."""
    by_parent: Dict[str, List[np.ndarray]] = {}
    for dct in dets:
        t = next(t for t in TAGS if t["id"] == dct["id"])
        if t["parent"] == "tray" and "tray" not in (sc.get("fixtures") or {}):
            continue
        Tt = dct["T_world_tag"]
        if upright:      # fixtures lie on horizontal surfaces: keep the tag's position and heading, drop its tilt (a few
            # degrees of IPPE tilt error times the tag->parent lever arm became 25-47 mm of parent height in the synthetic test)
            Tt = _T(Tt[:3, 3], math.atan2(Tt[1, 0], Tt[0, 0]))
        P = Tt @ np.linalg.inv(tag_in_parent(t, geo, sc))
        by_parent.setdefault(t["parent"], []).append(P)
    out = {}
    for p, Ms in by_parent.items():
        xyz = np.mean([M[:3, 3] for M in Ms], axis=0)
        yaw = math.atan2(np.mean([math.sin(_yaw(M)) for M in Ms]), np.mean([math.cos(_yaw(M)) for M in Ms]))
        out[p] = {"xyz": xyz.tolist(), "yaw_deg": math.degrees(yaw), "n_tags": len(Ms)}
    return out
