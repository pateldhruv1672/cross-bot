"""Stance acceptance band for the G1 station pick (coordinator 12:2x, stationLowered/stanceDriftRule/stanceAcceptance, option D).

The G1 picks from where it settles if the robot-sensed stance lies inside the band where the raise and the hosted walk-in keep
>= 3 cm between the Revo2 hand meshes and the station top, the tray parts (bottom and four 35 mm walls), the cup and the other
mugs. Offline geometry (URDF FK + hand meshes, raise to the tucked pre-grasp with --raise-up-extra 0.07, the hosted approach law
of tray_sim.py integrated kinematically, pelvis upright at 0.75 m): every pose with pelvis-to-edge distance 0.50-0.65 m,
lateral offset from the tray centre within +-0.30 m and heading within +-8 deg of facing the station kept >= 4.6 cm; at 0.45 m
some headings drop to 2.1 cm and closer stances hit the top. Limits: pelvis assumed still during the raise, policy tracking of
the approach command assumed exact, joints of the raised pose from IK (hand pose exact, elbow swivel may differ).

The stop transient (g1walkin_r1 and g1walkin2_r1, 3 settling stops, truth): after the zero command the walking policy steps
20-29 cm to its left (mean 25 cm), -10.5..+9.1 cm forward, -0.6..+6.3 deg, for 2.0-3.7 s; one stop (right foot in swing)
never settled. The stop target is therefore aimed 0.25 m to the robot's right of the tray centre.
"""
import math


def decide(edge_m, lateral_m, dyaw_deg, edge_band=(0.50, 0.65), lat_max=0.30, yaw_max=8.0):
    """Robot-sensed stance -> (ok, reasons). edge_m: pelvis-to-station-edge from the head depth; lateral_m: pelvis offset from
    the tray centre along the edge (+ = robot right when facing the station), from the absolute lidar fix; dyaw_deg: heading error."""
    why = []
    if edge_m is None:
        why.append("station edge not measured in the head depth")
    elif not (edge_band[0] <= edge_m <= edge_band[1]):
        why.append(f"edge distance {edge_m:.3f} m outside {edge_band[0]:.2f}-{edge_band[1]:.2f} m")
    if lateral_m is not None and abs(lateral_m) > lat_max:
        why.append(f"lateral offset {lateral_m * 100:.1f} cm outside +-{lat_max * 100:.0f} cm")
    if dyaw_deg is not None and abs(dyaw_deg) > yaw_max:
        why.append(f"heading off by {dyaw_deg:.1f} deg (> {yaw_max:.0f})")
    return (not why), why


def reapproach_target(est_xy, edge_m, tray_x, edge_band=(0.50, 0.65), aim_right=0.25):
    """Walk target in the estimated frame for a station facing +y: forward/back by the edge-distance error (so the estimate's
    absolute error cancels), and the lateral aim so the predicted settle lands on the tray centre."""
    e_goal = 0.5 * (edge_band[0] + edge_band[1])
    y_t = est_xy[1] + ((edge_m - e_goal) if edge_m is not None else 0.0)
    return [tray_x + aim_right, y_t]


def stop_disk(B_xy, keep, noise_2sigma_of, radius=0.5):
    """Live stop-disk check at the stance (coordinator 12:4x, clearanceDecision/stanceNearOtherFurniture): distance from the
    robot centre to the nearest sensed point that is not the target surface and not the robot itself must be >= radius + the
    2-sigma noise of that point's sensor at its range. B_xy: body-frame points (x forward, y left); keep: bool mask;
    noise_2sigma_of(j) -> noise of point j. Returns dict with ok, distance, need, nearest point and the move-away direction."""
    import numpy as np
    idx = np.flatnonzero(keep)
    if len(idx) == 0:
        return {"ok": True, "distance_m": None, "need_m": radius, "noise_m": 0.0, "n": 0}
    r = np.linalg.norm(B_xy[idx], axis=1); j = int(idx[int(np.argmin(r))]); rmin = float(r.min())
    nz = float(noise_2sigma_of(j)); need = radius + nz
    away = -B_xy[j] / max(rmin, 1e-6)
    return {"ok": rmin >= need, "distance_m": round(rmin, 4), "need_m": round(need, 4), "noise_m": round(nz, 4), "n": int(len(idx)),
            "nearest_body_xy": [round(float(v), 3) for v in B_xy[j]], "away_body_xy": [round(float(v), 3) for v in away],
            "deficit_m": round(max(0.0, need - rmin), 4)}
