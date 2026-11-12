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
