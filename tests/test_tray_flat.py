"""Flat tray + FK thumb lock (URDF kinematics only: no contact, friction or physics success)."""
import pytest

from crossbot.robots.g1 import tray as TR


@pytest.mark.parametrize("side", ["left", "right"])
def test_flat_tray_thumb_locks_over_rim(side):
    s = TR.FLAT_TRAY
    r = TR.TrayCarry.thumb_lock(s, side)
    assert r is not None
    sy = 1.0 if side == "left" else -1.0
    yo, yi = s.length_y / 2, s.length_y / 2 - s.wall
    sw, lk = r["tip_swing"], r["tip_lock"]
    assert sy * sw[1] > yo + 0.003 and sw[2] > s.height + 0.010      # swing clears the rim outside and above
    assert yi + 0.004 < sy * lk[1] < yo - 0.004                      # lock tip over the lip, >= 4 mm from both faces
    assert abs(lk[2] - (s.height - 0.002)) < 0.0016                  # pressing ~2 mm into the rim top
    assert r["margin_m"] > 0.004


def test_flat_tray_keeps_d00951_footprint():
    d = TR.TraySpec()
    assert (TR.FLAT_TRAY.length_y, TR.FLAT_TRAY.depth_x) == (d.length_y, d.depth_x)
    assert TR.FLAT_TRAY.height <= 0.045 < d.height


def test_both_hands_get_same_commands():
    l, r = (TR.TrayCarry.thumb_lock(TR.FLAT_TRAY, s) for s in ("left", "right"))
    assert l["lock"] == r["lock"] and l["swing"] == r["swing"]
