"""Attached-object sphere cap (crossbot.datagen.curobo_service.attach_capped): no cuRobo/GPU needed."""
import pytest
from crossbot.datagen.curobo_service import attach_capped, attach_sphere_budgets


class _Idx:
    def __init__(self, n): self.shape = (n,)


class _Params:
    def __init__(self, n): self.n = n
    def get_sphere_index_from_link_name(self, name): return _Idx(self.n)


class _Fit:
    def __init__(self, n): self.num_spheres = n


class FakeManager:
    """Mimics cuRobo 0.9 AttachmentManager: auto fit (None) overflows; a fit returns `overshoot` extra spheres."""
    def __init__(self, slots=16, overshoot=0, auto=53):
        self.kinematics_params = _Params(slots); self.slots = slots; self.overshoot = overshoot; self.auto = auto
        self.calls = []; self.disabled = []; self._last_fit_result = None
    def attach_from_scene(self, js, names, link_name="attached_object", num_spheres=None, world_objects_pose_offset="MISSING"):
        self.offsets = getattr(self, "offsets", []) + [world_objects_pose_offset]
        n = self.auto if num_spheres is None else num_spheres + self.overshoot
        self.calls.append(num_spheres)
        if n > self.slots:
            raise ValueError(f"Fitted {n} spheres but link only has {self.slots} sphere slots")
        self._last_fit_result = _Fit(n); self.disabled = list(names)


def test_budgets_never_exceed_slots_and_are_decreasing():
    for s in (1, 4, 8, 16, 32):
        b = attach_sphere_budgets(s)
        assert b and b[0] == s and all(1 <= n <= s for n in b) and b == sorted(b, reverse=True) and len(set(b)) == len(b)


def test_cap_requests_slots_never_auto():
    m = FakeManager(16)
    r = attach_capped(m, None, "carried")
    assert m.calls == [16] and None not in m.calls
    assert r == {"slots": 16, "requested": 16, "fitted": 16, "retries": 0} and m.disabled == ["carried"]


def test_overflowing_fit_retries_smaller_budget():
    m = FakeManager(16, overshoot=2)          # fitter returns n+2
    r = attach_capped(m, None, "carried")
    assert m.calls == [16, 12] and r["requested"] == 12 and r["fitted"] == 14 and r["retries"] == 1


def test_fails_closed_when_nothing_fits():
    m = FakeManager(4, overshoot=10)
    with pytest.raises(RuntimeError, match="no sphere fit within 4 slots"):
        attach_capped(m, None, "carried")
    assert m.disabled == []                      # obstacle never disabled


def test_frame_pose_is_passed_as_world_objects_pose_offset():
    m = FakeManager(16); marker = object()
    attach_capped(m, None, "carried", frame_pose=marker)
    assert m.offsets == [marker]
    m2 = FakeManager(16); attach_capped(m2, None, "carried")
    assert m2.offsets == ["MISSING"]                      # legacy call path unchanged when no frame is given


def test_box_sdf_and_held_clearance():
    import numpy as np
    from crossbot.datagen.curobo_service import box_sdf, held_clearance, PAD
    b = {"name": "wall", "pos": [0.0, 0.0, 0.0], "dims": [0.2, 0.1, 0.1], "quat": [0.7071068, 0, 0, 0.7071068]}   # yawed 90 deg
    assert abs(box_sdf([0.0, 0.15, 0.0], b) - 0.05) < 1e-6 and abs(box_sdf([0.08, 0.0, 0.0], b) - 0.03) < 1e-6
    assert abs(box_sdf([0.0, 0.0, 0.0], b) + 0.05) < 1e-6
    T0 = np.eye(4); T1 = np.eye(4); T1[:3, 3] = [-0.06, 0, 0]
    c = held_clearance([[0.2, 0.0, 0.0, 0.01]], [T0, T1], [b, {"name": "carried", "pos": [0.2, 0, 0], "dims": [1, 1, 1]}])
    assert c["obstacle"] == "wall" and c["index"] == 1 and abs(c["min_m"] - (0.14 - 0.05 - PAD - 0.01)) < 1e-6
    c2 = held_clearance([[0.2, 0.0, 0.0, 0.01]], [T0, np.eye(4) @ np.array([[1, 0, 0, -0.17], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])], [b])
    assert c2["min_m"] < 0                                                    # moved into the padded wall
