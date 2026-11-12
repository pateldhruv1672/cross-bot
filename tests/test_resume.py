"""Robot resumes: schema validation, clear errors, manifests generated from resumes keep the old API and numbers."""
import copy
import pytest
import yaml

from crossbot.core.resume import RESUME_DIR, ResumeError, load_resume, load_resumes, parse_resume
from crossbot.robots.manifests import MANIFESTS, manifest_from_resume
from crossbot.skills import load_catalog


def raw(name):
    return yaml.safe_load(open(RESUME_DIR / f"{name}.yaml"))


def test_all_resumes_validate():
    rs = load_resumes()
    assert {"go2", "g1", "xarm7_bimanual", "h1", "ur5e_cell"} <= set(rs)
    g1 = rs["g1"]
    assert g1.mobile and len(g1.hands()) == 2 and g1.payload(2) == 4.0
    assert "/livox/lidar" in [t.name for s in g1.sensors for t in s.topics]          # expanded from configs/robots/g1_sensors.yaml
    assert rs["go2"].payload(1) == 0 and "lidar" in rs["go2"].sensor_kinds()
    assert not rs["xarm7_bimanual"].mobile and rs["xarm7_bimanual"].manipulation.fine_manipulation


def test_manifests_generated_from_resumes_keep_legacy_values():
    m = MANIFESTS
    assert (m["xarm7_bimanual"].payload_kg, m["xarm7_bimanual"].reach_m, m["xarm7_bimanual"].max_pull_force_n) == (3.5, 0.70, 30.0)
    assert (m["g1"].payload_kg, m["g1"].max_push_force_n, m["g1"].max_pull_force_n, m["g1"].footprint_m) == (2.0, 60.0, 40.0, [0.45, 0.30])
    assert m["go2"].arms == 0 and "NO arm" in m["go2"].limits_text()
    for legacy in ("move_to", "explore_frontier", "request_help"):
        assert legacy in m["go2"].primitives
    assert m["g1"].canonical("carry_tray") == "pick" and "open_door" in m["g1"].primitives
    assert "but NO hand" in m["h1"].limits_text()


@pytest.mark.parametrize("mutate, expect", [
    (lambda d: d.update(schema="crossbot.robot_resume/v0"), "schema: expected"),
    (lambda d: d.pop("safety"), "safety: Field required"),
    (lambda d: d["identity"].update(id="Go2!"), "identity.id"),
    (lambda d: d["skills"].append({"name": "teleport", "policy": "x/y"}), "skills.teleport: unknown skill"),
    (lambda d: d["skills"].append({"name": "pick", "policy": "go2/pick"}), "needs >= 1 arm(s)"),
    (lambda d: d["skills"].append({"name": "move_to", "policy": "go2/navigate"}), "canonical name 'navigate_to'"),
    (lambda d: d["base"].update(type="fixed"), "fixed base must not declare locomotion"),
    (lambda d: d.pop("locomotion"), "needs a locomotion section"),
    (lambda d: d["locomotion"].update(nav_speed_mps=-1), "locomotion.nav_speed_mps"),
    (lambda d: d.update(sensors=[]), "at least one sensor"),
])
def test_invalid_resumes_are_rejected_with_clear_errors(mutate, expect):
    d = copy.deepcopy(raw("go2"))
    mutate(d)
    with pytest.raises(ResumeError) as e:
        parse_resume(d, "test")
    assert expect in str(e.value), str(e.value)


def test_insufficient_arm_resume_and_bad_payload():
    d = copy.deepcopy(raw("ur5e_cell"))
    d["manipulation"]["arms"][0]["payload_kg"] = -3
    with pytest.raises(ResumeError) as e:
        parse_resume(d, "test")
    assert "payload_kg" in str(e.value)
    d = copy.deepcopy(raw("ur5e_cell"))
    d["manipulation"]["fine_manipulation"] = False
    d["skills"].append({"name": "remove_module", "policy": "ur5e_cell/remove_module"})
    with pytest.raises(ResumeError) as e:
        parse_resume(d, "test")
    assert "fine manipulation" in str(e.value)


def test_file_name_must_match_id(tmp_path):
    d = raw("h1"); p = tmp_path / "h1_copy.yaml"; p.write_text(yaml.safe_dump(d))
    with pytest.raises(ResumeError) as e:
        load_resume(str(p))
    assert "must match the file name" in str(e.value)
