
exec(open("tools/g1_unload_offline_lib.py").read())
TR27 = json.load(open("/tmp/dev27_trace.json"))
S27 = json.load(open("runs/g1_tray/tilt_squat_dev27/summary.json"))
from crossbot.robots.g1.model import BODY_JOINTS
out = {}
for key, trk in TR27.items():
    un = [r for r in trk if r["phase"] == "p_unload" and "q_body" in r]
    rows_ = []
    for r in un[::2]:
        for sd in ("left",):
            q = np.array(r["q_body"][ARM_SL[sd]]); T_, J = IK[sd].fk(q, with_jacobian=True)
            sv = np.linalg.svd(J, compute_uv=False)
            rows_.append((r["t"], round(float(sv[-1]), 4), np.round(q, 3).tolist(), round(float(min(np.min(q - IK[sd].lo), np.min(IK[sd].hi - q))), 3), int(np.argmin(np.minimum(q - IK[sd].lo, IK[sd].hi - q)))))
    out[key] = rows_
    print(key, "n", len(rows_), "first", rows_[0][:2], rows_[0][3:], "last", rows_[-1][:2], rows_[-1][3:])
    print("   q first", rows_[0][2]); print("   q last ", rows_[-1][2])
print("limits lo", np.round(IK["left"].lo, 3).tolist()); print("limits hi", np.round(IK["left"].hi, 3).tolist())
