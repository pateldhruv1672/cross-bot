"""Issue #68 VRAM guard: pure tests, no GPU (nvidia-smi / tasklist are faked)."""
import ast, csv, json, os, sys, time
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from crossbot.sim import vram_guard as VG  # noqa: E402

POL = VG.load_policy()
GPU_OK = "NVIDIA GeForce RTX 5080 Laptop GPU, 14, 15989, 16303, 0\n"
GPU_LOW = "NVIDIA GeForce RTX 5080 Laptop GPU, 12082, 3900, 16303, 98\n"
GPU_GB10 = "NVIDIA GB10, [N/A], [N/A], [N/A], 3\n"


def fake(gpu=GPU_OK, apps="", tasks="", ps=""):
    def run(cmd):
        c = " ".join(cmd)
        if "--query-gpu" in c:
            return gpu
        if "--query-compute-apps" in c:
            return apps
        if cmd[0] == "tasklist":
            return tasks
        if cmd[0] == "ps":
            return ps
        return ""
    return run


def test_parse_gpu_and_unified_memory():
    g = VG.parse_gpu_query(GPU_OK)
    assert g == {"name": "NVIDIA GeForce RTX 5080 Laptop GPU", "used_mb": 14, "free_mb": 15989, "total_mb": 16303, "util_pct": 0, "available": True}
    u = VG.parse_gpu_query(GPU_GB10)
    assert u["free_mb"] is None and u["available"] and VG.parse_gpu_query("")["available"] is False


def test_apps_and_kit_pids():
    apps = VG.parse_apps("33384, C:\\Program Files\\WindowsApps\\ChatGPT.exe, [N/A]\n10928, C:\\Isaac-Sim\\kit\\python\\kit.exe, 9000\n")
    assert apps[0]["used_mb"] is None and apps[1]["used_mb"] == 9000
    assert VG.parse_kit_pids('"kit.exe","10928","Console","1","5,000 K"\n', windows=True) == [10928]
    assert VG.parse_kit_pids("INFO: No tasks are running which match the specified criteria.\n", windows=True) == []
    assert VG.parse_kit_pids("  123 kit\n  456 python3\n", windows=False) == [123]


def test_profile_thresholds():
    assert VG.profile_for("NVIDIA GeForce RTX 5080 Laptop GPU", POL)["min_free_mb"] == 14000
    assert VG.profile_for("NVIDIA GB10", POL)["id"] == "gb10_unified"
    assert VG.profile_for("Some Other GPU", POL)["id"] == "default_discrete"


def test_launch_allowed_on_idle_laptop():
    d = VG.prelaunch("test", run=fake(apps="33384, C:\\x\\ChatGPT.exe, [N/A]\n"), policy=POL, windows=True, env={})
    assert d["launch"] and d["status"] == "ok" and d["apps_unknown_vram"] == ["ChatGPT.exe"] and d["min_free_mb"] == 14000


def test_refused_below_threshold_other_isaac_and_heavy_app():
    d = VG.prelaunch("t", run=fake(gpu=GPU_LOW), policy=POL, windows=True, env={})
    assert not d["launch"] and any(r.startswith("free_vram_3900mb_below_14000") for r in d["reasons"])
    d = VG.prelaunch("t", run=fake(tasks='"kit.exe","10928","Console","1","5 K"\n'), policy=POL, windows=True, env={})
    assert not d["launch"] and any(r.startswith("other_isaac_running") for r in d["reasons"])
    d = VG.prelaunch("t", run=fake(apps="1, C:\\games\\game.exe, 2048\n"), policy=POL, windows=True, env={})
    assert not d["launch"] and "other_gpu_apps:game.exe=2048MB" in d["reasons"]


def test_bypass_is_recorded_not_silent():
    d = VG.prelaunch("t", run=fake(gpu=GPU_LOW), policy=POL, windows=True, env={"CROSSBOT_VRAM_GUARD": "off"})
    assert d["launch"] and d.get("bypass") and d["status"] == "bypassed" and d["reasons"]


def test_unified_memory_allowed_and_labelled():
    d = VG.prelaunch("t", run=fake(gpu=GPU_GB10, ps="11 kit\n"), policy=POL, windows=False, env={})
    assert d["launch"] and d["status"] == "vram_unsupported"     # GB10 profile is not exclusive


def test_enforce_writes_precheck_and_exits_3(tmp_path):
    with pytest.raises(SystemExit) as e:
        VG.enforce("t", out_dir=str(tmp_path), run=fake(gpu=GPU_LOW), policy=POL, windows=True, env={}, sample=False)
    assert e.value.code == 3 and json.loads((tmp_path / "vram_precheck.json").read_text())["status"] == "refused"
    d = VG.enforce("t", out_dir=str(tmp_path / "ok"), run=fake(), policy=POL, windows=True, env={}, sample=True, period_s=0.05)
    time.sleep(0.3)
    rows = list(csv.reader(open(tmp_path / "ok" / "vram.csv")))
    assert d["launch"] and rows[0] == VG.VramSampler.HEADER and len(rows) >= 3 and rows[1][1] == "14"


def test_sampler_stops_when_child_exits(tmp_path):
    alive = {"n": 0}
    def is_alive():
        alive["n"] += 1; return alive["n"] <= 3
    s = VG.VramSampler(tmp_path / "v.csv", 0.01, run=fake(gpu=GPU_GB10), alive=is_alive).start()
    s._t.join(2)
    rows = list(csv.reader(open(tmp_path / "v.csv")))
    assert s.rows == 3 and rows[1][1] == "" and not s._t.is_alive()   # unified memory -> empty fields, never crashes


def _samples(vals, dt=5.0, t0=1_800_000_000.0):
    return [{"t": t0 + i * dt, "used_mb": v} for i, v in enumerate(vals)]


CRIT = json.loads((ROOT / "docs/evidence/issue68_render_oom/analysis_criteria.json").read_text())


def test_screen_log_bursts():
    lines = ["2026-11-12T16:55:32Z [1ms] [Error] [omni.rtx] Out of GPU memory allocating resource 'LdrColor'",
             "2026-11-12T16:55:40Z [1ms] [Error] [carb.scenerenderer-rtx.plugin] Failed to allocate 848x480 LdrColor",
             "2026-11-12T16:58:00Z [1ms] [Error] [omni.rtx] Out of GPU memory allocating resource 'DLSS-D Positional'",
             "2026-11-12T16:58:01Z [1ms] [Warning] unrelated"]
    s = VG.screen_log(lines)
    assert s["n_errors"] == 3 and [b["n"] for b in s["bursts"]] == [2, 1]


def test_analyze_spikes_refute_growth():
    vals = [14] * 3 + [3000] * 40 + [15900] * 3 + [3100] * 30 + [15800] * 2 + [3200] * 30
    s = _samples(vals); t0 = s[0]["t"]
    scr = {"bursts": [{"start": t0 + 44 * 5, "end": t0 + 45 * 5, "n": 50}, {"start": t0 + 77 * 5, "end": t0 + 77 * 5, "n": 9}]}
    a = VG.analyze(s, scr, CRIT)
    assert a["verdict"] == "growth_refuted_spikes" and a["n_spikes"] == 2 and a["n_spikes_returned"] == 2
    assert a["burst_in_spike_frac"] == 1.0 and a["burst_interarrival_s"] == [165.0]


def test_analyze_growth_confirmed():
    vals = [3000 + 120 * i for i in range(110)]          # baseline climbs ~13 GB to ~16 GB
    s = _samples(vals); t0 = s[0]["t"]
    a = VG.analyze(s, {"bursts": [{"start": t0 + 540, "end": t0 + 545, "n": 30}]}, CRIT)
    assert a["verdict"] == "growth_confirmed" and a["baseline_growth_mb"] >= 2000


def test_analyze_flat_no_oom():
    assert VG.analyze(_samples([3000] * 60), {"bursts": []}, CRIT)["verdict"] == "growth_refuted_no_oom"


def test_guarded_launch_refuses_without_starting_child(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "tools" / "gpu"))
    import guarded_launch as GLM
    started = []
    def popen(*a, **k):
        started.append(a); raise AssertionError("child must not start")
    rc = GLM.main(["--launcher", "t", "--out", str(tmp_path), "--", sys.executable, "-c", "print(1)"], run=fake(gpu=GPU_LOW), popen=popen)
    assert rc == 3 and not started and json.loads((tmp_path / "guarded_launch.json").read_text())["launch"] is False


def test_guarded_launch_runs_child_and_screens(tmp_path):
    sys.path.insert(0, str(ROOT / "tools" / "gpu"))
    import guarded_launch as GLM
    code = ("import sys,time;print('VIEWPOINT x',flush=True);"
            "sys.stderr.write('2026-11-12T16:55:32Z [1ms] [Error] [omni.rtx] Out of GPU memory allocating resource X\\n');time.sleep(0.3)")
    rc = GLM.main(["--launcher", "t", "--out", str(tmp_path), "--period", "0.05", "--", sys.executable, "-c", code], run=fake())
    s = json.loads((tmp_path / "guarded_launch.json").read_text())
    assert rc == 0 and s["oom_errors"] == 1 and s["sampler_rows"] >= 1
    assert "\tVIEWPOINT x" in (tmp_path / "stdout.log").read_text()


def test_guarded_launch_max_wall_stops_child(tmp_path):
    sys.path.insert(0, str(ROOT / "tools" / "gpu"))
    import guarded_launch as GLM
    rc = GLM.main(["--launcher", "t", "--out", str(tmp_path), "--max-wall", "1", "--period", "0.2", "--", sys.executable, "-c", "import time;time.sleep(60)"], run=fake())
    s = json.loads((tmp_path / "guarded_launch.json").read_text())
    assert rc == 124 and s["stopped_at_max_wall"] and s["wall_s"] < 30


@pytest.mark.parametrize("path,launcher", [("tools/pilot/coffee_pilot.py", "pilot"), ("sim_node.py", "datagen_sim_node"),
                                           ("camera_stream.py", "perception_camera_stream")])
def test_launchers_enforce_guard_before_simulation_app(path, launcher):
    src = (ROOT / path).read_text()
    tree = ast.parse(src)
    calls = [(n.lineno, ast.unparse(n.func)) for n in ast.walk(tree) if isinstance(n, ast.Call)]
    guard = [l for l, f in calls if f == "vram_guard.enforce"]
    app = [l for l, f in calls if f == "SimulationApp"]
    assert guard and app and min(guard) < min(app)
    assert f"enforce('{launcher}'" in src or f'enforce("{launcher}"' in src
