
"""Offline unload analysis on recorded dev26 states (evaluation only; no Isaac).
Part 1: state reconstruction for all seeds, contact-point Jacobians, wrist compliance fit, validation against dev26."""
import json, sys, glob, numpy as np
sys.path.insert(0, ".")
from crossbot.robots.g1 import release_plan as RP
from crossbot.robots.g1.model import default_model, ARM_JOINTS, BODY_JOINTS
from crossbot.robots.g1.ik import ArmIK, quat_xyzw_to_matrix
from crossbot.robots.g1.tray import FLAT_TRAY
RUN = "runs/g1_tray/servo_squat_dev26"
m = default_model(); IK = {s: ArmIK(s) for s in ("left", "right")}
KP = np.array([100, 100, 40, 40, 20, 20, 20.0])          # wbc.G1 ARM_KP (real-robot MOTOR_KP), used by the sim PD
ARM_SL = {"left": slice(15, 22), "right": slice(22, 29)}
FLOOR = [b for b in RP.tray_boxes(FLAT_TRAY) if b.name == "tray_floor"][0]
TRAY_BOXES = RP.tray_boxes(FLAT_TRAY)
ep = glob.glob(RUN + "/episodes/*")[0]
meta = json.load(open(ep + "/meta.json")); rows = [json.loads(l) for l in open(ep + "/steps.jsonl")]
TR = json.load(open(RUN + "/trace.json")); SUM = json.load(open(RUN + "/summary.json"))
bn = meta["body_joint_names"]; hn = meta["hand_joint_names"]
HAND0 = {n: 0.0 for n in hn}                              # measured finger joints were 0 throughout the unload


def T_torso_tray_from(q_body, wl, wr, up_world_in_pelvis=np.array([0, 0, 1.0])):
    """Tray pose in torso_link from measured arm FK + recorded wrist positions in the tray frame (two points) and the
    tray normal = world up (tray_up within 1e-6 of vertical), with the pelvis assumed level (pelvis_up >= 0.9999)."""
    q = dict(zip(BODY_JOINTS, q_body))
    R_pt = m.transform("pelvis", "torso_link", q)[:3, :3]
    z = R_pt.T @ up_world_in_pelvis; z /= np.linalg.norm(z)
    Wl = IK["left"].fk(np.array(q_body[ARM_SL["left"]])); Wr = IK["right"].fk(np.array(q_body[ARM_SL["right"]]))
    bt = Wl[:3, 3] - Wr[:3, 3]; bt -= z * (bt @ z)
    bk = np.array(wl) - np.array(wr); bk[2] = 0.0
    ang = np.arctan2(bk[1], bk[0])                       # baseline angle in the tray frame
    # tray x,y axes in torso coords: rotate the torso-frame baseline by -ang about z
    e1 = bt / np.linalg.norm(bt); e2 = np.cross(z, e1)
    x = np.cos(-ang) * e1 + np.sin(-ang) * e2; y = np.cross(z, x)
    R = np.c_[x, y, z]
    p = 0.5 * ((Wl[:3, 3] - R @ np.array(wl)) + (Wr[:3, 3] - R @ np.array(wr)))
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p
    err = max(float(np.linalg.norm((np.linalg.inv(T) @ Wl)[:3, 3] - wl)), float(np.linalg.norm((np.linalg.inv(T) @ Wr)[:3, 3] - wr)))
    return T, err


def points(side, q_arm, T_tt):
    return RP.collision_points(side, q_arm, HAND0, np.linalg.inv(T_tt))


def floor_pen(side, q_arm, T_tt):
    """Deepest penetration (m, >0 inside) of the hand/forearm points into the tray floor box, and that point's index."""
    P = points(side, q_arm, T_tt); d = RP.box_signed_distance(P, FLOOR)
    i = int(np.argmin(d)); return -float(d[i]), i, P


def grad_z(side, q_arm, T_tt, i, eps=1e-5):
    """d(z_tray of point i)/dq (7): the generalized direction of a vertical force at that point."""
    q0 = np.array(q_arm, float); z0 = points(side, q0, T_tt)[i, 2]; g = np.zeros(7)
    for j in range(7):
        q1 = q0.copy(); q1[j] += eps; g[j] = (points(side, q1, T_tt)[i, 2] - z0) / eps
    return g


def contact_force(rec, side):
    return float(np.linalg.norm(rec["tray_contact_N"][side])) if rec.get("tray_contact_N") else None


S_COMPLIANCE = 1.04          # fitted scale on the PD compliance (wrist joints, 3 seeds); band below


def q_cmd_from_actual(rr, side, s=S_COMPLIANCE):
    """Commanded arm joints at a recorded tick: wrist joints = actual - recorded tracking error (exact, sim targets);
    shoulder/elbow = actual + PD-compliance model deflection under the measured contact force (model)."""
    Ttt, _ = T_torso_tray_from(rr["q_body"], rr["wrist_in_tray"]["left"], rr["wrist_in_tray"]["right"])
    qa = np.array(rr["q_body"][ARM_SL[side]], float); F = contact_force(rr, side)
    pen, i, P = floor_pen(side, qa, Ttt); g = grad_z(side, qa, Ttt, i)
    qc = qa - s * (-(1.0 / KP) * g * F)
    qc[4:7] = qa[4:7] - np.array(rr["wrist_err_mrad"][side]) / 1000.0
    return qc, Ttt


def under_floor_mask(P, margin=0.0):
    return (np.abs(P[:, 0]) <= FLAT_TRAY.depth_x / 2 + margin) & (np.abs(P[:, 1]) <= FLAT_TRAY.length_y / 2 + margin)


class ContactModel:
    """Quasi-static unilateral contact of one hand with the underside of the tray floor, calibrated at a recorded
    in-contact state (measured force F0). Only RELATIVE point heights are used, so a constant mesh/geometry offset cancels.
    u_i = c0*F0 - gap_i - D_i, F = max_i(u_i)/c0, with D_i the commanded descent of point i from the calibration state,
    gap_i the measured-state height of point i below the contact point, c0 = s * g^T K^-1 g (m/N) at the contact point."""

    def __init__(self, side, q_act0, q_cmd0, Ttt, F0, s=S_COMPLIANCE):
        self.side, self.Ttt, self.F0, self.s = side, Ttt, float(F0), float(s)
        Pa = points(side, q_act0, Ttt); self.mask = under_floor_mask(Pa, 0.005)
        z = Pa[:, 2].copy(); z[~self.mask] = -np.inf
        self.i0 = int(np.argmax(z)); self.gap = z[self.i0] - Pa[:, 2]
        g = grad_z(side, q_act0, Ttt, self.i0); self.c0 = self.s * float(g @ ((1.0 / KP) * g))
        self.Pc0 = points(side, q_cmd0, Ttt)

    def force(self, q_cmd, Ttt=None):
        Pc = points(self.side, q_cmd, self.Ttt if Ttt is None else Ttt)
        D = self.Pc0[:, 2] - Pc[:, 2]
        u = self.c0 * self.F0 - self.gap - D
        u[~self.mask] = -np.inf
        k = int(np.argmax(u)); return max(0.0, float(u[k]) / self.c0), k, float(u[k])
