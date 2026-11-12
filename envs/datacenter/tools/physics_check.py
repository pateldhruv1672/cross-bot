"""Physics check of the datacenter pack's articulated parts with SCRIPTED forces (no robots, no policies).

  <isaac>/python.sh envs/datacenter/tools/physics_check.py [--headless] [--out runs/datacenter_physics]

Builds a small stage with the same builders as build_scene.py (one 1U server on its rails in a rack frame, one
DIMM socket with two latches and a module) and measures:
  rails   hold (no force), 5 N and 20 N pulls along the rail axis: travel vs time, stop at rail_travel_m
  dimm    lift force on the module with both latches closed, one open, both open (35 deg): module rise
Writes <out>/report.json. Pass/fail thresholds are in the report so a reader can judge them.
"""
import argparse, json, math, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--headless", action="store_true")
ap.add_argument("--out", default=None)
ap.add_argument("--dt", type=float, default=1.0 / 960)
a = ap.parse_args()

from isaacsim import SimulationApp                     # noqa: E402
app = SimulationApp({"headless": a.headless})
import carb, numpy as np, omni.usd, omni.timeline     # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, PhysicsSchemaTools   # noqa: E402
from omni.physx import get_physx_interface, get_physx_simulation_interface   # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_scene as B                                # noqa: E402
import yaml                                            # noqa: E402

L = yaml.safe_load(open(HERE.parent / "layout.yaml"))
OUT = Path(a.out or HERE.parent / "runs" / ("physics_" + time.strftime("%Y%m%d_%H%M%S")))
OUT.mkdir(parents=True, exist_ok=True)

ctx = omni.usd.get_context()
ctx.new_stage()
for _ in range(5):
    app.update()
stage = ctx.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0)
UsdGeom.Xform.Define(stage, "/World"); stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
sc = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
sc.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)); sc.CreateGravityMagnitudeAttr(9.81)
scp = sc.GetPrim()
scp.CreateAttribute("physxScene:timeStepsPerSecond", Sdf.ValueTypeNames.UInt).Set(int(round(1 / a.dt)))
scp.CreateAttribute("physxScene:solverType", Sdf.ValueTypeNames.Token).Set("TGS")
M = B.materials(stage)
B.box(stage, "/World/ground", (0, 0, -0.05), (6, 6, 0.1), M["floor"])
# rack frame (static) + one server at 0.97 m (U20), front facing +y
x0, fy, z = 0.0, 0.6, 0.10 + 19 * 0.04445 + 0.0216
B.box(stage, "/World/rack/side_e", (0.29, 0.0, 1.13), (0.02, 1.2, 2.265), M["rack"])
B.box(stage, "/World/rack/side_w", (-0.29, 0.0, 1.13), (0.02, 1.2, 2.265), M["rack"])
srv = B.server(stage, "/World/rack/srv", (x0, fy - 0.02, z), 1, L, M)
# DIMM socket on a static bench, module along x
sock = B.dimm_socket(stage, "/World/bench/socket", (2.0, 0.0, 0.9), L, M, L["dimm"]["latch_open_deg"], "module")
B.box(stage, "/World/bench/top", (2.0, 0.0, 0.88), (0.4, 0.3, 0.04), M["bench"])
stage.GetRootLayer().Export(str(OUT / "physics_check_stage.usda"))
sid = ctx.get_stage_id()
px, ps = get_physx_interface(), get_physx_simulation_interface()
for _ in range(10):
    app.update()
tl = omni.timeline.get_timeline_interface()
tl.stop()
px.start_simulation()
T = {"t": 0.0}


def pos(path):
    return np.array(px.get_rigidbody_transformation(path)["position"], dtype=float)


def rot_angle_y(path):
    q = px.get_rigidbody_transformation(path)["rotation"]          # x, y, z, w
    x, y, zq, w = q
    return math.degrees(math.atan2(2 * (w * y - zq * x), 1 - 2 * (y * y + x * x)))


def step(n=1, forces=()):
    for _ in range(n):
        for path, f, at in forces:
            ps.apply_force_at_pos(sid, PhysicsSchemaTools.sdfPathToInt(path), carb.Float3(*map(float, f)), carb.Float3(*map(float, at)), "Force")
        px.update_simulation(a.dt, T["t"]); px.update_transformations(False, True, True, False)
        T["t"] += a.dt


def set_latch(target_deg):
    for la in sock["latches"]:
        stage.GetPrimAtPath(la["joint"]).GetAttribute("drive:angular:physics:targetPosition").Set(float(la["open_sign"] * target_deg))


R = {"dt": a.dt, "solver": "TGS", "layout": "envs/datacenter/layout.yaml", "server_mass_kg": L["server"]["mass_kg"],
     "rail_travel_m": L["server"]["rail_travel_m"], "rail_model": "linear joint drive, stiffness 0, damping 40 N s/m (viscous; no Coulomb breakaway)",
     "dimm": L["dimm"], "tests": {}}
try:
    step(int(0.5 / a.dt))                                   # settle
    p0 = pos(srv["path"])
    step(int(1.0 / a.dt))
    R["tests"]["rails_hold_no_force"] = {"travel_m": round(float(pos(srv["path"])[1] - p0[1]), 5), "pass_if": "|travel| < 0.001"}
    for F in (5.0, 20.0):
        start = pos(srv["path"]); trace = []
        for k in range(int(3.0 / a.dt)):
            c = pos(srv["path"])
            handle = (c[0], c[1] + 0.27, c[2])
            step(1, [(srv["path"], (0, F, 0), handle)])
            if k % 96 == 0:
                trace.append([round(k * a.dt, 3), round(float(pos(srv["path"])[1] - start[1]), 4)])
        trav = float(pos(srv["path"])[1] - start[1])
        R["tests"][f"rails_pull_{int(F)}N"] = {"force_n": F, "travel_m": round(trav, 4), "trace_t_travel": trace,
                                              "pass_if": "travel reaches the stop (0.45 m +- 0.01) without overshoot > 0.01"}
        # push back home for the next case
        for _ in range(int(3.0 / a.dt)):
            c = pos(srv["path"]); step(1, [(srv["path"], (0, -30.0, 0), (c[0], c[1] + 0.27, c[2]))])
    R["tests"]["rails_returned_home_m"] = round(float(pos(srv["path"])[1] - p0[1]), 4)
    # DIMM socket
    mod = sock["module"]
    set_latch(0.0); step(int(0.5 / a.dt))
    z0 = pos(mod)[2]
    def lift(F, secs=0.5):
        """Pull up with F until the module has risen 30 mm (cleared) or secs elapse; return the rise."""
        zs = pos(mod)[2]
        for _ in range(int(secs / a.dt)):
            c = pos(mod)
            if c[2] - zs > 0.03:
                break
            step(1, [(mod, (0, 0, F), tuple(c))])
        return float(pos(mod)[2] - zs)
    R["tests"]["dimm_closed_lift_3N"] = {"rise_m": round(lift(3.0), 5), "latch_deg": [round(rot_angle_y(l["path"]), 2) for l in sock["latches"]],
                                          "pass_if": "rise <= 0.0025 (designed hook clearance 1.0 mm + contact offset 0.5 mm + 1 mm tolerance; module retained)"}
    # holding limit: ramp the lift force on the latched module (0 -> 40 N over 2 s) and record where it escapes
    zs = pos(mod)[2]; esc = None
    for k in range(int(2.0 / a.dt)):
        F = 40.0 * k * a.dt / 2.0
        c = pos(mod)
        if c[2] - zs > 0.003:
            esc = F; break
        step(1, [(mod, (0, 0, F), tuple(c))])
    R["tests"]["dimm_closed_force_ramp"] = {"escape_force_n": esc, "max_tested_n": 40.0, "rise_m": round(float(pos(mod)[2] - zs), 5),
                                            "latch_deg": [round(rot_angle_y(l["path"]), 2) for l in sock["latches"]],
                                            "note": "escape = module rose > 3 mm; None = held up to 40 N"}
    px.reset_simulation(); px.start_simulation(); T["t"] = 0.0; step(int(0.5 / a.dt))
    # one latch open
    stage.GetPrimAtPath(sock["latches"][0]["joint"]).GetAttribute("drive:angular:physics:targetPosition").Set(float(sock["latches"][0]["open_sign"] * L["dimm"]["latch_open_deg"]))
    step(int(0.6 / a.dt))
    R["tests"]["dimm_one_latch_open_lift_3N"] = {"rise_m": round(lift(3.0), 5), "latch_deg": [round(rot_angle_y(l["path"]), 2) for l in sock["latches"]],
                                                 "note": "observed only (a pure vertical pull with one hook engaged)"}
    # reset: put the module back in the socket (teleport, scripted) and close both latches
    set_latch(0.0); step(int(0.3 / a.dt))
    px.reset_simulation(); px.start_simulation(); T["t"] = 0.0; step(int(0.5 / a.dt))
    R["tests"]["dimm_reset_z_m"] = round(float(pos(mod)[2]), 5)
    set_latch(L["dimm"]["latch_open_deg"]); step(int(0.6 / a.dt))
    lat = [round(rot_angle_y(l["path"]), 2) for l in sock["latches"]]
    rise = lift(3.0)
    R["tests"]["dimm_both_open_lift_3N"] = {"rise_m": round(rise, 4), "latch_deg": lat, "pass_if": "rise > 0.025 (module clears the socket)"}
    R["module_z_settled_m"] = round(float(z0), 5)
except Exception as e:                                     # keep partial results
    import traceback
    R["error"] = traceback.format_exc()
t = R["tests"]
R["verdict"] = {
    "rails_hold": abs(t.get("rails_hold_no_force", {}).get("travel_m", 9)) < 0.001,
    "rails_reach_stop_20N": abs(t.get("rails_pull_20N", {}).get("travel_m", 0) - L["server"]["rail_travel_m"]) < 0.01,
    "dimm_retained_when_latched": t.get("dimm_closed_lift_3N", {}).get("rise_m", 9) <= 0.0025 and t.get("dimm_closed_force_ramp", {}).get("escape_force_n", 0) is None,
    "dimm_removable_when_both_open": t.get("dimm_both_open_lift_3N", {}).get("rise_m", 0) > 0.025}
(OUT / "report.json").write_text(json.dumps(R, indent=1))
print(json.dumps({"out": str(OUT), "verdict": R["verdict"], "error": R.get("error", "")[-800:]}, indent=1), flush=True)
app.close()
