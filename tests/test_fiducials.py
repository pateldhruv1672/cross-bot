"""fiducials: synthetic pinhole render of the printed tag textures -> detect() -> fixture_poses() must recover the
scene-definition poses (frame conventions of the quad texture, marker corners, parent offsets, yaw averaging)."""
import math, sys
from pathlib import Path
import numpy as np
import pytest
cv2 = pytest.importorskip("cv2")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from crossbot.perception import fiducials as F

K = np.array([[600.0, 0, 424], [0, 600.0, 240], [0, 0, 1]])
W, H = 848, 480
GEO = {"top": 0.75, "machine": {"pos": [-0.70, -0.04], "facing": 37.0, "dims": [0.279, 0.389, 0.367]}}
SC = {"fixtures": {"handover_spot": {"pos": [-0.25, 0.18, 0.75], "radius": 0.055},
                   "tray": {"pos": [-0.30, -0.28, 0.75], "yaw_deg": -12.0, "size": [0.40, 0.30, 0.03]}}}


def look_at(eye, target):
    z = np.asarray(target, float) - eye; z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x); y = np.cross(z, x)
    M = np.eye(4); M[:3, :3] = np.c_[x, y, z]; M[:3, 3] = eye; return M      # world <- optical


def render(T_world_cam):
    img = np.full((H, W), 128, np.uint8)
    for t in F.TAGS:
        Tw = F.truth(GEO, SC)[t["id"]]
        tex = cv2.imread(str(ROOT / "assets/fiducials" / f"aruco_{F.DICT.lower()}_id{t['id']}.png"), cv2.IMREAD_GRAYSCALE)
        if tex is None:
            tex = cv2.imread(F.marker_png(t["id"], ROOT / "assets/fiducials"), cv2.IMREAD_GRAYSCALE)
        e = F.texture_side(t["size"]) / 2; n = tex.shape[0]
        # image corners (top-left, top-right, bottom-right, bottom-left) = quad (-e,+e),(e,e),(e,-e),(-e,-e)
        q = np.array([[-e, e, 0, 1], [e, e, 0, 1], [e, -e, 0, 1], [-e, -e, 0, 1]]).T
        pc = (np.linalg.inv(T_world_cam) @ Tw @ q)[:3]
        uv = (K @ pc)[:2] / pc[2]
        Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [n, 0], [n, n], [0, n]]), np.float32(uv.T))
        warped = cv2.warpPerspective(tex, Hm, (W, H), flags=cv2.INTER_AREA, borderValue=0)
        mask = cv2.warpPerspective(np.full_like(tex, 255), Hm, (W, H), borderValue=0) > 0
        img[mask] = warped[mask]
    return img


def test_recovers_fixture_poses():
    cam = look_at(np.array([-0.20, 0.05, 1.85]), np.array([-0.45, -0.02, 0.80]))
    dets = F.detect(render(cam), K, cam)
    assert {d["id"] for d in dets} == {0, 1, 2, 3}
    tr = F.truth(GEO, SC)
    for d in dets:
        assert np.linalg.norm(d["T_world_tag"][:3, 3] - tr[d["id"]][:3, 3]) < 0.006     # raw single tag, mostly depth
    fp = F.fixture_poses(dets, GEO, SC)
    m = fp["machine"]
    assert np.hypot(m["xyz"][0] - GEO["machine"]["pos"][0], m["xyz"][1] - GEO["machine"]["pos"][1]) < 0.004
    assert abs((m["yaw_deg"] - GEO["machine"]["facing"] + 180) % 360 - 180) < 1.0 and m["n_tags"] == 2
    assert np.linalg.norm(np.array(fp["handover"]["xyz"][:2]) - SC["fixtures"]["handover_spot"]["pos"][:2]) < 0.006   # one tag, 105 mm lever arm
    assert abs((fp["tray"]["yaw_deg"] + 12.0 + 180) % 360 - 180) < 1.5
    for p in ("machine", "handover", "tray"):
        assert abs(fp[p]["xyz"][2] - 0.75) < 0.006, (p, fp[p]["xyz"])         # parents sit on the table top


def test_tags_sit_on_their_surfaces():
    tr = F.truth(GEO, SC)
    assert abs(tr[0][2, 3] - (0.75 + 0.367 + F.LIFT_M)) < 1e-9 and abs(tr[2][2, 3] - (0.75 + F.LIFT_M)) < 1e-9
    for i in (0, 1, 2, 3):
        assert np.allclose(tr[i][:3, 2], [0, 0, 1])          # all face up


def test_plane_solve_recovers_tags():
    """Corners intersected with the known support plane: sub-5 mm per tag, no range bias."""
    cam = look_at(np.array([-0.20, 0.05, 1.85]), np.array([-0.45, -0.02, 0.80]))
    dets = F.plane_detect(render(cam), K, cam, GEO, SC)
    tr = F.truth(GEO, SC)
    assert {d["id"] for d in dets} == {0, 1, 2, 3}
    for d in dets:
        assert np.linalg.norm(d["T_world_tag"][:3, 3] - tr[d["id"]][:3, 3]) < 0.005, (d["id"], d["T_world_tag"][:3, 3], tr[d["id"]][:3, 3])
    fp = F.fixture_poses(dets, GEO, SC)
    assert np.hypot(fp["machine"]["xyz"][0] - GEO["machine"]["pos"][0], fp["machine"]["xyz"][1] - GEO["machine"]["pos"][1]) < 0.004
