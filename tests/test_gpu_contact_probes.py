"""Opt-in GPU regression (review 8b3ec64 F3): real cuRobo replays of the contact probes. Skipped unless
CROSSBOT_GPU_PROBES=1 and the recorded states exist (serve_v1, lid_v16). Run on the Spark in a bounded scope:
  CROSSBOT_GPU_PROBES=1 CROSSBOT_GPU_PROBE_EPISODES=/tmp systemd-run --user --scope -p MemoryMax=14G -p MemorySwapMax=0 \
      python -m pytest -q tests/test_gpu_contact_probes.py
Positive controls must plan; negatives (cup 10 mm into the tray, wand as support, lid seat 15 mm off-centre, lid 10 mm
too deep) must be refused."""
import json, os, subprocess, sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
EP = Path(os.environ.get("CROSSBOT_GPU_PROBE_EPISODES", "/tmp"))
PY = os.environ.get("CROSSBOT_CUROBO_PYTHON", str(Path.home() / "Dhruv/envs/curobo/bin/python"))
pytestmark = pytest.mark.skipif(os.environ.get("CROSSBOT_GPU_PROBES") != "1" or not (EP / "serve_v1/meta.json").exists() or not (EP / "lid_v16/meta.json").exists(),
                                reason="opt-in GPU probes (CROSSBOT_GPU_PROBES=1 + recorded serve_v1/lid_v16)")


def _run(tool, *args, out):
    env = dict(os.environ, PYTHONPATH=f"{ROOT}:{ROOT / 'tools/envs'}")
    subprocess.run([PY, "-u", str(ROOT / "tools/datagen" / tool), *args, "--out", str(out)], cwd=ROOT, env=env, check=True, timeout=1500,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return json.loads(Path(out).read_text())


def test_spout_contact_probes(tmp_path):
    d = _run("offline_spout_solve.py", "--episode", str(EP / "serve_v1"), "--probe", out=tmp_path / "spout.json")
    p = d["results"][0]["probes"]
    assert p["lower_nominal"]["success"] and p["lower_nominal"]["contact"]["violations"] == 0
    assert not p["lower_10mm_into_tray"]["success"]
    assert not p["slide_wand_as_support"]["success"] and "invalid_support" in p["slide_wand_as_support"]["status"]


def test_lid_contact_probes(tmp_path):
    d = _run("offline_lid_check.py", "--episode", str(EP / "lid_v16"), out=tmp_path / "lid.json")["segments"]
    for k in ("lift", "carry", "align", "seat"):
        assert all(r["success"] for r in d[k]["runs"]), k
    for k in ("NEG_seat_offcentre_15mm", "NEG_seat_10mm_too_deep"):
        assert not any(r["success"] for r in d[k]["runs"]), k
