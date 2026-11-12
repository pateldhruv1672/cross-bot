import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "perception"))
import gpu_guard as G   # noqa: E402


def test_parse_and_decide():
    gpu = G.parse_gpu_query("14, 15989, 16303\n")
    apps = G.parse_apps("33384, C:\\\\Program Files\\\\WindowsApps\\\\ChatGPT.exe, [N/A]\n")
    d = G.prelaunch_decision(gpu, apps, [])
    assert d["launch"] and d["apps_unknown_vram"] == ["ChatGPT.exe"]
    assert not G.prelaunch_decision(gpu, apps, [10928])["launch"]
    low = G.parse_gpu_query("12082, 3900, 16303")
    assert any(r.startswith("free_vram_") for r in G.prelaunch_decision(low, [], [])["reasons"])
    heavy = G.parse_apps("1, game.exe, 2048")
    assert any(r.startswith("other_gpu_apps:") for r in G.prelaunch_decision(gpu, heavy, [])["reasons"])


def test_outlet_visibility_tip_surface_states():
    import numpy as np
    from types import SimpleNamespace
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "perception"))
    import outlet_visibility as OV
    K = SimpleNamespace(fx=400.0, fy=400.0, cx=424.0, cy=240.0, width=848, height=480)
    T = np.eye(4); T[:3, :3] = np.array([[0, 0, 1.0], [-1.0, 0, 0], [0, -1.0, 0]])   # optical z = world +x
    outlet = np.array([0.30, 0.0, 0.0])
    tips = {"a": np.array([[0.30, 0.009, 0.003], [0.30, 0.008, 0.004], [0.30, 0.010, 0.002]]),
            "b": np.array([[0.30, -0.009, 0.003], [0.30, -0.008, 0.004], [0.30, -0.010, 0.002]])}
    dm = SimpleNamespace(min_m=0.195)
    def frame(depth):
        return SimpleNamespace(depth_m=depth, intrinsics=K, T_map_optical=T, depth_model=dm)
    full = np.full((480, 848), 0.30, np.float32)
    assert OV.visibility_tip_surface(frame(full), outlet, tips)["state"] == "visible"
    near = np.full((480, 848), 0.20, np.float32)                                        # occluder in front of both tips
    assert OV.visibility_tip_surface(frame(near), outlet, tips)["state"] == "occluded"
    half = full.copy(); half[:, 424:] = 0.20                                            # one tip hidden (image right = world -y)
    assert OV.visibility_tip_surface(frame(half), outlet, tips)["state"] == "partial"
    inval = np.zeros((480, 848), np.float32)
    assert OV.visibility_tip_surface(frame(inval), outlet, tips)["state"] == "occluded_near"
    behind = {k: v * np.array([-1, 1, 1]) for k, v in tips.items()}
    assert OV.visibility_tip_surface(frame(full), -outlet, behind)["state"] == "out_of_view"


def test_tip_world_mapping_follows_station_convention():
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "perception"))
    import outlet_visibility as OV
    geom = {"tips": {"a": {"points": [[0.009, 0.0, 0.003]]}}}
    w = OV.tip_samples_world([0, 0, 1.0], 0.0, geom)["a"][0]                 # facing +x: f=+x, r=-y; local +x right -> world +y
    assert np.allclose(w, [0.0, 0.009, 1.003])
    g = OV.load_geometry(); a = np.asarray(g["tips"]["a"]["centroid"]); b = np.asarray(g["tips"]["b"]["centroid"])
    assert abs(np.linalg.norm(a - b) - 0.018) < 0.002 and g["eval_only"] is True
