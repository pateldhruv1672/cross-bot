"""Unit tests for tools/perception/eval_validation_v3.py scoring logic (no SAM 3, no capture needed)."""
import importlib.util, math
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("ev3", Path(__file__).resolve().parents[1] / "tools/perception/eval_validation_v3.py")
E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)


def _rows(groups, scale, k=3, n=6, seed=0):
    rng = np.random.default_rng(seed); out = []
    for g in groups:
        bias = rng.normal(0, scale, k)                   # per-viewpoint bias shared by its burst frames
        for _ in range(n):
            e = bias + rng.normal(0, 0.1, k)
            out.append({"group": g, "rbin": g.split("#")[0], "nsig": list(np.abs(e)), "maha2": float(e @ e)})
    return out


def test_coverage_is_averaged_per_viewpoint_group_not_per_frame():
    rows = [{"group": "a", "nsig": [0.5], "maha2": 0.25}] * 99 + [{"group": "b", "nsig": [5.0], "maha2": 25.0}]
    c = E.coverage(rows)
    assert c["n_groups"] == 2 and abs(c["joint"] - 0.5) < 1e-9        # 99 burst frames do not outvote one viewpoint


def test_held_out_alpha_never_sees_its_own_viewpoint():
    rows = _rows(["v#0", "v#1", "v#2", "v#3"], 1.0) + _rows(["w#9"], 20.0, seed=3)
    cal = E.calibration(rows)
    a = cal["leave_one_viewpoint_out"]["alpha_per_fold"]
    assert a["w#9"] < a["v#0"]                 # the outlier viewpoint inflates the others' training alpha, not its own
    assert cal["raw"]["n_groups"] == 5


def test_single_viewpoint_reports_insufficient():
    cal = E.calibration(_rows(["bird_eye#0"], 1.0))
    assert "insufficient" in cal["held_out"]


def test_fit_alpha_inflates_undercovering_covariance():
    rows = _rows(["a#0", "b#0", "c#0", "d#0", "e#0"], 4.0)
    a = E.fit_alpha(rows)
    assert a > 1.0 and E.coverage(rows, a)["joint"] >= E.coverage(rows)["joint"]



def test_calibration_strength_is_labelled_by_viewpoint_count_not_frames():
    few = E.calibration(_rows(["a#0", "b#0", "c#0", "d#0"], 1.0, n=500))      # 2000 frames, 4 viewpoints
    assert few["strength"] == "weak" and few["raw"]["n_frames"] == 2000
    assert E.calibration(_rows(["only#0"], 1.0))["strength"] == "insufficient"
    many = E.calibration(_rows([f"g#{k}" for k in range(12)], 1.0, n=2))
    assert many["strength"] == "moderate"


def test_alpha_one_means_held_out_equals_raw():
    """Documents the v3 finding: when every training fold fits alpha = 1, 'held-out' coverage is just raw coverage."""
    rows = _rows(["a#0", "b#0", "c#0", "d#0"], 0.2)
    cal = E.calibration(rows)
    assert set(cal["leave_one_viewpoint_out"]["alpha_per_fold"].values()) == {1.0}
    assert cal["leave_one_viewpoint_out"]["coverage"]["joint"] == cal["raw"]["joint"]
