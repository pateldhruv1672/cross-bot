
import json, sys, numpy as np
exec(open("tools/g1_release_state.py").read().split("out = {}")[0])
for i in [int(x) for x in sys.argv[3].split(",")]:
    s = rows[i]; Twt, q = world_torso(s); Tw_tray, err, tt = tray_world(s, Twt, q); Ti = np.linalg.inv(np.linalg.inv(Twt) @ Tw_tray)
    gt = Twt[:3, :3].T @ np.array([0, 0, -9.81])
    out = {"i": i, "phase": s["phase"], "t": s["t_sensor"]["sim_s"]}
    for sd, sl in (("left", slice(15, 22)), ("right", slice(22, 29))):
        qa = np.array(s["body_q"][sl]); qt = np.array(s["action"]["q_target"][sl]); ff = np.array(s["action"]["tau_ff"][sl])
        Wa = Ti @ iks[sd].fk(qa); Wt = Ti @ iks[sd].fk(qt)
        from crossbot.robots.g1.model import ARM_JOINTS
        qd = dict(zip(ARM_JOINTS[sd], qa))
        grav = m.gravity_torques("torso_link", ARM_JOINTS[sd], qd, gt)
        KP = np.array([100, 100, 40, 40, 20, 20, 20.])
        J = iks[sd].fk(qa, with_jacobian=True)[1]          # 6x7 in torso frame
        tau_pd = KP * (qt - qa)
        tau_meas = np.array(s["joint_tau_measured"][sl])
        # net joint torque beyond gravity (what pushes on the environment): ff + pd - gravity
        resid = ff + tau_pd - grav
        # estimate the wrist force from the residual torque (least squares, force only)
        Fz_torso = np.linalg.lstsq(J[:3].T, resid, rcond=None)[0]
        Ft = (Ti[:3, :3] @ np.linalg.inv(Twt[:3, :3]).T @ Fz_torso) if False else Fz_torso
        out[sd] = {"wrist_actual_z_tray_mm": round(1000 * Wa[2, 3], 1), "wrist_target_z_tray_mm": round(1000 * Wt[2, 3], 1),
                   "ff_minus_gravity_Nm": np.round(ff - grav, 2).tolist(), "pd_Nm": np.round(tau_pd, 2).tolist(),
                   "wrist_force_from_torques_torso_N": np.round(Fz_torso, 2).tolist()}
    print(json.dumps(out))
