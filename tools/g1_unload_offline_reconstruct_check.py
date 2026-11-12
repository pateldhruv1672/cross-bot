
exec(open("tools/g1_unload_offline_lib.py").read())
# validate reconstruction on seed 0 against the episode (IMU quaternion) reconstruction
src = open("tools/g1_release_state.py").read().split("out = {}")[0].replace("run = sys.argv[1]; robot = sys.argv[2]; idxs = [int(x) for x in sys.argv[3].split(\",\")]", "run = RUN; robot = 'after_s0_k0'")
ns = {'RUN': RUN}; exec(src, ns)
tr0 = TR["after_s0_k0"]
for i in (229, 237, 244):
    s = rows[i]; Twt, q = ns["world_torso"](s); Tw_tray, err, tt = ns["tray_world"](s, Twt, q); Ttt_ep = np.linalg.inv(Twt) @ Tw_tray
    rr = min(tr0, key=lambda r: abs(r["t"] - s["t_sensor"]["sim_s"]))
    Ttt, e2 = T_torso_tray_from(rr["q_body"], rr["wrist_in_tray"]["left"], rr["wrist_in_tray"]["right"])
    from crossbot.robots.g1.ik import rot_log
    print(i, "dpos mm", np.round(1000 * (Ttt[:3, 3] - Ttt_ep[:3, 3]), 1).tolist(), "drot deg", np.round(np.degrees(rot_log(Ttt[:3, :3] @ Ttt_ep[:3, :3].T)), 2).tolist(), "wrist fit mm", round(1000 * e2, 2))
