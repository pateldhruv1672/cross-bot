"""Per-episode scene sampling for the coffee station (pure numpy; the Isaac layer applies the result).

Station frame = scene.py frame: origin on the floor under the table centre, +y towards the arm bases (back edge),
z up, metres. The coffee machine pose comes from envs/coffee_lab/layout.yaml (owned by the coffee_env workstream) and
its features from tools/envs/coffee_station.magnifica_features, so moving the machine there moves every target here.
"""
from __future__ import annotations
import json, os, math, sys
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np

TRAY_BASE_M = 0.008          # tray floor thickness (coffee_station_task tray base box): objects rest on it, not on the rims

# Serving tray model (Dhruv 2026-11-26 12:37 PT, fullCafeTrial/trayDecision): the xArm scenes use the SAME tray as the G1
# demonstration recordings and the G1 pickup test: crossbot/robots/g1/tray.py:47 FLAT_TRAY (TraySpec 0.448 x 0.329 m,
# 35 mm rim, 14 mm walls, 8 mm floor, 0.6 kg) built as tray_sim.py:377-390 @88a5338 (rigid body, CCD, five wood boxes,
# wood physics material mu 0.45/0.40). Laid with its 0.448 m side along the station x, like the old tray.
# ArUco id 3 sits on its floor, parented to the tray body, ONLY because the xArm's tray pose estimate reads it; the tag
# position is the cafe tray's (envs/coffee_lab/layout.yaml flat_tray.fiducial.xy), so both scenes carry the same tray.
# Baseline (labelled): CROSSBOT_XARM_TRAY=fixture_v1 = the old static procedural fixture tray 0.40 x 0.28, 18 mm rims.
TRAY_MODEL_ENV = "CROSSBOT_XARM_TRAY"
G1_FLAT_TRAY = {"model": "g1_flat_tray", "size": [0.448, 0.329, 0.035], "wall": 0.014, "floor": 0.008, "mass": 0.6,
                "mu": [0.45, 0.40], "rgb": [0.55, 0.36, 0.20], "ccd": True, "tag_xy": [0.1553, 0.0953],
                "source": "crossbot/robots/g1/tray.py:47 FLAT_TRAY + tray_sim.py:377-390 @88a5338 (G1 demonstrations, pickup test)"}


def tray_model() -> str:
    import os
    m = os.environ.get(TRAY_MODEL_ENV, "g1_flat")
    if m not in ("g1_flat", "fixture_v1"):
        raise ValueError(f"{TRAY_MODEL_ENV}={m!r}: expected g1_flat or fixture_v1")
    return m
HANDOVER_REACH_M = 0.62      # xArm-7 reach ~0.70 m; keep handover grasps away from the limit
import yaml
from . import objects as O

ROOT = Path(__file__).resolve().parents[2]


def setup_path(root: Path = ROOT) -> Path:
    """setup.json, or the materialized variant named by CROSSBOT_SETUP (same contract as
    crossbot.experiments.base_spacing.load_setup, used by the base-spacing ablation)."""
    p = os.environ.get("CROSSBOT_SETUP")
    return Path(p) if p else Path(root) / "setup.json"


def load_setup(root: Path = ROOT) -> Dict:
    return json.loads(setup_path(root).read_text())


def setup_fingerprint(root: Path = ROOT) -> Dict:
    """What an episode was recorded against: setup file, its sha256 prefix, base separation, and overrides."""
    import hashlib
    sp = setup_path(root); raw = sp.read_bytes(); st = json.loads(raw)
    a, b = (np.array(st["arms"][k]["base_xy"], float) for k in ("left", "right"))
    return {"setup_file": str(sp), "setup_sha256": hashlib.sha256(raw).hexdigest()[:16], "base_separation_m": round(float(np.linalg.norm(a - b)), 3),
            "overrides": {k: os.environ[k] for k in ("CROSSBOT_ARM_BASE_X", "CROSSBOT_MACHINE_POSE") if os.environ.get(k)}}


def station_geometry(root: Path = ROOT) -> Dict:
    setup = load_setup(root)
    lay = yaml.safe_load((root / "envs/coffee_lab/layout.yaml").read_text())
    sys.path.insert(0, str(root / "tools" / "envs"))
    import coffee_station as cs                      # coffee_env agent's module: features of the Magnifica stand-in
    top = float(setup["table"]["top_height"])
    st = lay["xarm_station"]
    mach = dict(next(i for i in st["items"] if i.get("semantic") == "coffee_machine"))
    ov = os.environ.get("CROSSBOT_MACHINE_POSE")      # "x,y,facing": proposal verification only; the committed layout stays canonical
    if ov:
        x, y, fdeg = (float(v) for v in ov.split(","))
        mach.update(pos=[x, y], facing=fdeg, override=True)
    feats = cs.magnifica_features((mach["pos"][0], mach["pos"][1], top), float(mach["facing"]))
    w, d, h = cs.MAGNIFICA["dims"]
    tray = next((i for i in st["items"] if i.get("semantic") == "tray"), None)
    bases = {s: [a["base_xy"][0], a["base_xy"][1]] for s, a in setup["arms"].items()}
    bx = os.environ.get("CROSSBOT_ARM_BASE_X")        # "xl,xr": quick proposals only, applied on top of CROSSBOT_SETUP/setup.json; the ablation uses CROSSBOT_SETUP
    if bx:
        xl, xr = (float(v) for v in bx.split(",")); bases["left"][0], bases["right"][0] = xl, xr
    return {"top": top, "table_size": setup["table"]["size"][:2], "machine": {"pos": [mach["pos"][0], mach["pos"][1]], "facing": float(mach["facing"]),
            "dims": [w, d, h], "features": feats, "asset": mach.get("asset")}, "tray_nominal": tray["pos"] if tray else [-0.30, -0.25],
            "arm_bases": bases, "magnifica_spec": cs.MAGNIFICA, "mesh_source": getattr(cs, "MESH_SOURCE", None), "machine_override": bool(mach.get("override")),
            "handover_spot": (st.get("handover_spot") or {}).get("pos")}


def machine_footprint(geo: Dict, margin: float = 0.03):
    """Oriented rectangle (centre, half extents, yaw) of the machine plus margin, incl. the protruding drip tray."""
    m = geo["machine"]; w, d, _ = m["dims"]
    prot = float(geo["magnifica_spec"]["drip_tray"]["protrude"])
    yaw = math.radians(m["facing"])
    f = np.array([math.cos(yaw), math.sin(yaw)])
    c = np.array(m["pos"]) + f * prot / 2
    return c, np.array([w / 2 + margin, d / 2 + prot / 2 + margin]), yaw


def _in_rect(p, c, half, yaw, r=0.0):
    """Is a disc (centre p, radius r) overlapping the machine rectangle? half = [half width (machine right), half depth (front)]."""
    f = np.array([math.cos(yaw), math.sin(yaw)]); rt = np.array([math.cos(yaw - math.pi / 2), math.sin(yaw - math.pi / 2)])
    d = np.asarray(p, float)[:2] - c
    return abs(float(d @ rt)) <= half[0] + r and abs(float(d @ f)) <= half[1] + r


WORK = {"x": (-0.42, 0.42), "y": (-0.36, 0.12)}

UNDER_SPOUT_SPAWN_VERSION = "v2-reviewed-slot-target"
UNDER_SPOUT_TARGET = {"away_m": 0.014, "lateral_away_from_wand_m": 0.004}   # == collect.SPOUT_PROFILE (tested)
UNDER_SPOUT_JITTER_M = 0.003


def under_spout_target(geo: Dict, spout_xy) -> np.ndarray:
    """In-slot cup position used by the reviewed placement: outlet + 14 mm along the machine facing + 4 mm sideways away
    from the steam-wand obstacle (same rule as collect.spout_targets with profile=True)."""
    from crossbot.datagen import world as W
    fy = math.radians(geo["machine"]["facing"]); md = np.array([math.cos(fy), math.sin(fy)]); lat = np.array([-md[1], md[0]])
    wand = next((b for b in W.static_obstacles(geo) if b["name"] == "machine_steam_wand"), None)
    s = float(np.sign(np.dot(np.asarray(wand["pos"][:2], float) - np.asarray(spout_xy[:2], float), lat))) if wand else 0.0
    return np.asarray(spout_xy[:2], float) + UNDER_SPOUT_TARGET["away_m"] * md - s * UNDER_SPOUT_TARGET["lateral_away_from_wand_m"] * lat


LID_STAGING = {"x": (0.05, 0.40), "y": (-0.05, 0.08)}     # fallback region (arm B side), used only if the annulus is blocked
# Lid next to the handover spot: 0.11-0.15 m from its centre (>= cup 37.6 + lid 40.6 + 30 mm clearance), 0
# to -60 deg from +x (arm B side, inside the sampler WORK band y <= 0.12 - r, away from the cup's approach from the spout
# on -x). lid_v13-v15 carried it 0.17 m.
LID_NEAR = {"r": (0.11, 0.15), "ang_deg": (-60.0, 0.0)}


def task_cups(cfg: Dict) -> List[str]:
    """Cup families of the serving chain (tasks.yaml cup_place.objects); the press scenes use the same cup."""
    return list(cfg["tasks"]["cup_place"]["objects"])       # reachable central band of the table (both arms), station frame



def tray_footprint_conflicts(sc, margin=0.005):
    """Objects (or fixtures) whose footprint overlaps the tray footprint (+margin). The tray is spawned at the sampled pose
    with the placement radius of the old tray, so a larger tray can overlap a nearby object; the scene RECORDS it (a run
    must not start on a conflicted layout) instead of silently moving anything."""
    t = (sc.get("fixtures") or {}).get("tray")
    if not t:
        return []
    L, W = float(t["size"][0]) / 2 + margin, float(t["size"][1]) / 2 + margin
    c, s = math.cos(math.radians(t["yaw_deg"])), math.sin(math.radians(t["yaw_deg"]))
    out = []
    for o in sc.get("objects", []):
        d = o["dims"]; r = max(d.get("top_d", 0), d.get("d", 0), d.get("bottom_d", 0)) / 2 or math.hypot(d.get("x", 0), d.get("y", 0)) / 2
        dx, dy = o["pos"][0] - t["pos"][0], o["pos"][1] - t["pos"][1]
        u, v = c * dx + s * dy, -s * dx + c * dy
        qx, qy = max(abs(u) - L, 0.0), max(abs(v) - W, 0.0)
        if math.hypot(qx, qy) < r:
            out.append({"id": o["id"], "pos": [round(o["pos"][0], 3), round(o["pos"][1], 3)], "radius_m": round(r, 3)})
    return out

class SceneSampler:
    def __init__(self, cfg: Dict, geo: Optional[Dict] = None):
        self.cfg = cfg; self.geo = geo or station_geometry(); self.R = cfg["randomization"]

    def arm_a(self) -> str:
        """Arm A = the arm whose base is nearest the machine's control panel (serving workflow)."""
        b = self.geo["machine"]["features"]["buttons"]; c = np.mean([v[:2] for v in b.values()], axis=0)
        return min(self.geo["arm_bases"], key=lambda s: float(np.linalg.norm(np.asarray(self.geo["arm_bases"][s]) - c)))

    def _free(self, p, r, placed, extra=()):
        if not (WORK["x"][0] + r <= p[0] <= WORK["x"][1] - r and WORK["y"][0] + r <= p[1] <= WORK["y"][1] - r):
            return False
        c, half, yaw = machine_footprint(self.geo)
        if _in_rect(p, c, half, yaw, r):
            return False
        for q, rq in list(placed) + list(extra):
            if np.linalg.norm(np.asarray(p[:2]) - np.asarray(q[:2])) < r + rq + 0.02:
                return False
        return True

    def _clear(self, p, r, placed):
        """On the table top, off the machine footprint and clear of placed fixtures (no WORK-band restriction)."""
        L, Wd = self.geo["table_size"]
        if not (abs(p[0]) <= L / 2 - r and abs(p[1]) <= Wd / 2 - r):
            return False
        c, half, yaw = machine_footprint(self.geo)
        if _in_rect(p, c, half, yaw, r):
            return False
        return all(np.linalg.norm(np.asarray(p[:2]) - np.asarray(q[:2])) >= r + rq + 0.02 for q, rq in placed)

    def _place(self, rng, r, placed, extra=(), region=None, tries=400):
        reg = region or WORK
        for _ in range(tries):
            p = np.array([rng.uniform(*reg["x"]), rng.uniform(*reg["y"])])
            if self._free(p, r, placed, extra):
                return p
        return None

    def sample(self, job) -> Dict:
        """Returns a JSON-serialisable scene: objects, fixtures (tray, mat, spot), lighting, texture, camera jitter, goal."""
        cfg, R, geo = self.cfg, self.R, self.geo
        rng = np.random.default_rng(job.seed)
        task = cfg["tasks"][job.task]; var = task["variants"][job.variant]
        test = job.split == "test"
        held_fam = set(cfg["splits"].get("heldout_object_families", []))
        colors_ok = None if test else [c for c in O.PALETTE if c not in O.HELDOUT_COLORS]
        top = geo["top"]; feats = geo["machine"]["features"]
        placed: List = []; out = {"job": job.to_dict(), "top": top, "machine": geo["machine"], "objects": [], "fixtures": {}}
        # fixtures --------------------------------------------------------------------------------
        tn = np.array(geo["tray_nominal"], float) + rng.uniform(-1, 1, 2) * R["tray_xy_jitter_m"]
        tray = {"pos": [float(tn[0]), float(tn[1]), top], "size": [0.40, 0.28, 0.018], "yaw_deg": float(rng.uniform(-10, 10))}
        if tray_model() == "g1_flat":        # same pose (same rng draws), the G1 tray instead of the fixture tray
            tray.update(json.loads(json.dumps(G1_FLAT_TRAY)))
        else:
            tray.update({"model": "fixture_v1", "label": "BASELINE: old static procedural fixture tray (0.40 x 0.28, 18 mm rims)"})
        tov = os.environ.get("CROSSBOT_TRAY_POSE")      # "x,y,yaw_deg" station frame: an exact tray pose for a named experiment
        if tov:                                          # (e.g. the G1 pickup spot at the table edge); rng draws above unchanged
            tx_, ty_, tyaw_ = (float(v) for v in tov.split(","))
            tn = np.array([tx_, ty_]); tray.update(pos=[tx_, ty_, top], yaw_deg=tyaw_, pose_override=tov)
        out["fixtures"]["tray"] = tray; placed.append((tn, 0.22 if not tov else 0.30))   # radius unchanged unless overridden
        # handover spot between the arms (serving workflow): coaster-sized marker, reachable by both arms
        hs = None                 # anywhere both arms reach comfortably (<= HANDOVER_REACH_M from each base, layout-adaptive)
        bases = [np.asarray(b, float) for b in self.geo["arm_bases"].values()]
        nominal = self.geo.get("handover_spot")
        for _ in range(400):
            c = (np.asarray(nominal[:2], float) + rng.uniform(-0.04, 0.04, 2)) if nominal else np.array([rng.uniform(-0.15, 0.15), rng.uniform(*WORK["y"])])
            # the canonical handover spot (layout.yaml) lies outside the WORK sampling band (y 0.10 vs band max 0.12 minus
            # the 6 cm radius), so _free() rejected it on almost every seed and the marker was silently omitted; check
            # it only against the table, the machine and the placed fixtures
            free = self._clear(c, 0.06, placed) if nominal else self._free(c, 0.06, placed)
            if all(np.linalg.norm(c - b) <= HANDOVER_REACH_M for b in bases) and free:
                hs = c; break
        if hs is not None:
            out["fixtures"]["handover_spot"] = {"pos": [float(hs[0]), float(hs[1]), top], "radius": 0.055}
            placed.append((hs, 0.06))
        mat_p = self._place(rng, 0.10, placed)
        mat_col = str(rng.choice([c for c in ("green", "blue", "red", "black", "brown") if colors_ok is None or c in colors_ok]))
        if mat_p is not None:
            out["fixtures"]["mat"] = {"pos": [float(mat_p[0]), float(mat_p[1]), top], "size": [0.18, 0.18, 0.004], "color": mat_col,
                                      "rgb": O.PALETTE[mat_col], "yaw_deg": float(rng.uniform(-30, 30))}
            placed.append((mat_p, 0.12))
        # target object ---------------------------------------------------------------------------
        fams = [f for f in task.get("objects", []) if (test or f not in held_fam)]
        target = None
        if job.task != "press_button" or var.get("needs_cup_under_spout"):
            fam = str(rng.choice(fams)) if fams else "paper_cup"
            if job.task == "press_button":
                fam = str(rng.choice(task_cups(cfg)))
            spout_task = job.task == "press_button" or "under_spout" in (var.get("from"), var.get("to")) or bool(var.get("chain"))
            # under the brew head there is 118 mm above the drip tray: spout cups are never scaled up
            target = O.sample_instance(rng, fam, "target", allow_colors=colors_ok, scale=(R["object_scale"][0], 1.0) if spout_task else R["object_scale"])
            target.yaw_deg = float(rng.uniform(*R["object_yaw_deg"]))
            if target.asset and target.asset.get("part") == "cup":
                target.asset = O.asset_block(target.family, var.get("fill", "empty")); target.mass = target.asset["payload_mass_kg"]
        frm = var.get("from", "table"); goal = None
        spout = np.array(feats["cup_place"][:2]); spout_z = float(feats["cup_place"][2])
        if target is not None:
            r = target.footprint_radius()
            if job.task == "cup_place" and frm == "under_spout" and target.asset and target.asset.get("part") == "cup":
                # UNDER_SPOUT_SPAWN v2 (cup-reliability 2026-11-12, distribution change): the D00864 cup starts where the
                # reviewed placement puts it (14 mm out from the outlet along the facing axis, 4 mm away from the steam
                # wand; collect.SPOUT_PROFILE), +-3 mm. v1 (outlet +-8 mm) put the cup 3.9-4.2 mm inside the machine-body
                # block and its profile model 9-16 mm inside the padded body: every retrieval was unplannable.
                p = under_spout_target(geo, spout) + rng.uniform(-UNDER_SPOUT_JITTER_M, UNDER_SPOUT_JITTER_M, 2); z = spout_z
            elif job.task == "press_button" or frm == "under_spout":
                p = spout + rng.uniform(-0.008, 0.008, 2); z = spout_z
            elif frm == "tray":
                p = tn + rng.uniform(-0.08, 0.08, 2) * np.array([1, 0.6]); z = top + (tray["floor"] if "floor" in tray else tray["size"][2])
            elif frm == "handover_spot" and hs is not None:
                p = hs + rng.uniform(-0.012, 0.012, 2); z = top
            elif spout_task and frm == "table":
                # the cup will be side-grasped pointing INTO the machine and slid straight in: start it on the table in
                # front of the brew recess, 15-32 cm out along the facing axis, within +-12 cm laterally
                fy = math.radians(geo["machine"]["facing"]); fv = np.array([math.cos(fy), math.sin(fy)]); rv = np.array([-fv[1], fv[0]])
                front = np.array(feats["front_centre"][:2])
                cs_ = [front + fv * a + rv * b for a in (0.15, 0.32) for b in (-0.12, 0.12)]
                lo_, hi_ = np.min(cs_, axis=0), np.max(cs_, axis=0)
                p = self._place(rng, r, placed, region={"x": (float(lo_[0]), float(hi_[0])), "y": (float(lo_[1]), float(hi_[1]))}); z = top
            elif frm == "table_far_side":
                # handover: start on the side whose arm will NOT do the placing (right side of the table)
                p = self._place(rng, r, placed, region={"x": (0.18, 0.40), "y": (-0.34, 0.05)}); z = top
            else:
                p = self._place(rng, r, placed); z = top
            if p is None:
                return {"error": "could not place target", **out}
            target.pos = [float(p[0]), float(p[1]), float(z)]
            placed.append((p, r)); out["objects"].append(target.to_dict())
            to = var.get("to")
            if to == "handover_spot" and hs is not None:
                goal = {"type": "place", "xy": hs.tolist(), "z_base": top}
            elif to == "under_spout":
                goal = {"type": "place", "xy": spout.tolist(), "z_base": spout_z}
            elif to == "tray":
                gp = tn + rng.uniform(-0.06, 0.06, 2) * np.array([1, 0.5]); goal = {"type": "place", "xy": gp.tolist(), "z_base": top + TRAY_BASE_M}
            elif to == "mat" and "mat" in out["fixtures"]:
                goal = {"type": "place", "xy": out["fixtures"]["mat"]["pos"][:2], "z_base": top + 0.004}
            elif to == "counter_spot":
                sp = self._place(rng, r + 0.02, placed)
                if sp is None: return {"error": "no counter spot", **out}
                out["fixtures"]["spot"] = {"pos": [float(sp[0]), float(sp[1]), top], "radius": 0.05}
                goal = {"type": "place", "xy": sp.tolist(), "z_base": top}
            elif to == "beside_machine":
                # next to the machine on the table-centre side, level with or just in front of its front face
                m = geo["machine"]; yaw = math.radians(m["facing"])
                rt = np.array([math.cos(yaw - math.pi / 2), math.sin(yaw - math.pi / 2)]); fwd = np.array([math.cos(yaw), math.sin(yaw)])
                side = 1 if abs((np.array(m["pos"]) + rt * 0.3)[0]) < abs((np.array(m["pos"]) - rt * 0.3)[0]) else -1   # towards x = 0
                gp = np.array(m["pos"]) + rt * side * (m["dims"][0] / 2 + r + 0.05) + fwd * (m["dims"][1] / 2 + rng.uniform(-0.12, 0.04))
                if any(np.linalg.norm(gp - np.asarray(q[:2])) < r + rq + 0.02 for q, rq in placed):
                    return {"error": "beside_machine goal occupied", **out}
                goal = {"type": "place", "xy": gp.tolist(), "z_base": top, "side": int(side)}
        if job.task == "press_button":
            goal = {"type": "press", "button": job.variant, "pos": feats["buttons"][job.variant], "expect": var.get("expect", {}),
                    "machine_state": var.get("machine_state", {})}
        if goal is None:
            return {"error": f"no goal for {job.task}/{job.variant}", **out}
        goal["bimanual"] = var.get("bimanual")
        if var.get("chain"):
            goal["chain"] = list(var["chain"]); goal["spout"] = {"xy": spout.tolist(), "z_base": spout_z}
            goal["button"] = {"name": "one_cup", "pos": feats["buttons"]["one_cup"]}
        role = var.get("arm", task.get("arm", "auto"))
        a_arm = self.arm_a()
        goal["arm_role"] = role
        goal["arm"] = a_arm if role == "A" else ({"left": "right", "right": "left"}[a_arm] if role == "B" else None)
        out["goal"] = goal
        # distractors -------------------------------------------------------------------------------
        nd = int(rng.integers(R["distractors"][0], R["distractors"][1] + 1))
        dfams = [f for f in O.FAMILIES if (test or f not in held_fam) and f not in O.ASSET_FAMILIES]
        gxy = np.array(goal.get("xy", goal.get("pos", [9, 9])[:2]))
        for k in range(nd):
            d = O.sample_instance(rng, str(rng.choice(dfams)), f"distractor_{k}", allow_colors=colors_ok, scale=R["object_scale"])
            p = self._place(rng, d.footprint_radius(), placed, extra=[(gxy, 0.07)])
            if p is None: continue
            d.pos = [float(p[0]), float(p[1]), top]; d.yaw_deg = float(rng.uniform(-180, 180)); d.role = "distractor"
            placed.append((p, d.footprint_radius())); out["objects"].append(d.to_dict())
        # lid (2026-11-12 user: cups are filled WITHOUT a lid; the lid is a separate object staged on the table, closed by the
        # other arm after brewing). Own rng stream so adding it does not change any other draw of the scene.
        if var.get("lid") == "staged" and out["objects"] and (out["objects"][0].get("asset") or {}).get("part") == "cup":
            lrng = np.random.default_rng(job.seed + 7919)
            lid = O.sample_instance(lrng, "d00864_lid", "lid"); lid.role = "lid"
            hs = (out.get("fixtures") or {}).get("handover_spot")
            p = None
            if hs:      # round 4: close to where the lid is closed (short carry), on arm B's side, off the cup's path
                c0 = np.asarray(hs["pos"][:2], float)
                for _ in range(400):
                    r_ = float(lrng.uniform(*LID_NEAR["r"])); a_ = math.radians(float(lrng.uniform(*LID_NEAR["ang_deg"])))
                    q = c0 + r_ * np.array([math.cos(a_), math.sin(a_)])
                    if self._free(q, lid.footprint_radius(), placed):
                        p = q; break
            if p is None:
                p = self._place(lrng, lid.footprint_radius(), placed, region=LID_STAGING)
            if p is None:
                return {"error": "could not stage the lid", **out}
            lid.pos = [float(p[0]), float(p[1]), top]; lid.yaw_deg = float(lrng.uniform(-180, 180))
            placed.append((p, lid.footprint_radius())); out["objects"].append(lid.to_dict())
            out["lid"] = {"object_id": "lid", "initial_state": "staged_on_table", "closing_arm_role": "B"}
        # appearance ----------------------------------------------------------------------------------
        out["lighting"] = {"scale": float(rng.uniform(*R["light_intensity_scale"])), "yaw_deg": float(rng.uniform(*R["light_yaw_deg"])),
                           "temp_k": float(rng.uniform(*R["light_color_temp_k"]))}
        out["table_texture"] = str(rng.choice(R["table_texture"]))
        cj = R["camera_jitter"]
        out["camera_jitter"] = {c: {"pos": (rng.normal(0, 1, 3) * cj[("bird" if c == "bird_eye" else "wrist") + "_pos_m"] / math.sqrt(3)).tolist(),
                                    "rot_deg": (rng.normal(0, 1, 3) * cj[("bird" if c == "bird_eye" else "wrist") + "_rot_deg"] / math.sqrt(3)).tolist()}
                                for c in ("left_wrist", "right_wrist", "bird_eye")}
        # instruction ---------------------------------------------------------------------------------
        tmpl = list(task["instructions"][job.variant])
        if test:
            text = tmpl[-1]
        else:
            text = tmpl[int(rng.integers(0, max(1, len(tmpl) - 1)))] if len(tmpl) > 1 else tmpl[0]
        fam = O.FAMILIES.get(out["objects"][0]["family"]) if out["objects"] else None
        word = str(rng.choice(fam.words)) if fam else "cup"
        col = out["objects"][0]["color"] if out["objects"] else ""
        out["instruction"] = text.format(object=word, color=col, mat_color=out["fixtures"].get("mat", {}).get("color", ""))
        out["instruction_template"] = text
        out["fixtures"]["tray"]["footprint_conflicts"] = tray_footprint_conflicts(out)
        return out
