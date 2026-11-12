import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "perception"))
import eval_outlet_candidates as E   # noqa: E402


def cell(nv, tp, wl=0, fp=0, vps=3):
    return {"n_visible": nv, "tp_within_10mm": tp, "rate": round(tp / nv, 3) if nv else None, "wrong_location": wl,
            "negatives_accepted": fp, "visible_viewpoints": vps}


def test_selection_reads_train_only_and_requires_zero_false_accepts():
    order = ["C0|frozen", "C1|frozen", "C2|frozen", "C3|frozen"]
    table = {"C0|frozen": {"train": cell(10, 0), "heldout": cell(10, 10)},          # perfect held-out is irrelevant
             "C1|frozen": {"train": cell(10, 9, fp=1), "heldout": cell(10, 0)},     # a train negative accepted
             "C2|frozen": {"train": cell(10, 6), "heldout": cell(10, 2)},
             "C3|frozen": {"train": cell(10, 6, wl=1), "heldout": cell(10, 9)}}     # wrong location on train
    assert E.select_on_train(table, order) == "C2|frozen"
    table["C2|frozen"]["train"] = cell(10, 0)
    assert E.select_on_train(table, order) is None


def test_ties_go_to_the_simpler_earlier_config():
    order = ["C0|frozen", "C0|ext60", "C2|frozen"]
    table = {k: {"train": cell(8, 6), "heldout": cell(8, 0)} for k in order}
    assert E.select_on_train(table, order) == "C0|frozen"


BAR = {"min_visible_accept_rate": 0.8, "min_independent_visible_groups": 10}


def test_verdict_coverage_is_not_substitutable_by_rate():
    assert E.verdict("C2|frozen", cell(60, 60), 9, BAR) == "inconclusive_insufficient_viewpoint_coverage"   # 100 % but 9 groups
    assert E.verdict("C2|frozen", cell(60, 48), 10, BAR).startswith("meets_bar")
    assert E.verdict("C2|frozen", cell(60, 47), 10, BAR) == "not_ready_rate_below_bar"
    assert E.verdict("C2|frozen", cell(60, 60, fp=1), 12, BAR) == "not_ready_false_accepts_on_heldout"
    assert E.verdict("C2|frozen", cell(60, 60, wl=1), 3, BAR) == "not_ready_false_accepts_on_heldout"
    assert E.verdict(None, None, 20, BAR) == "not_ready_no_candidate_selected_on_train"


def test_selection_is_invariant_to_heldout_values():
    order = ["C0|frozen", "C2|frozen"]
    a = {"C0|frozen": {"train": cell(10, 3)}, "C2|frozen": {"train": cell(10, 5)}}
    b = {k: dict(v, heldout=cell(10, 10 if k == "C0|frozen" else 0)) for k, v in a.items()}
    assert E.select_on_train(a, order) == E.select_on_train(b, order) == "C2|frozen"


def _T(p, az_deg):
    import numpy as np
    a = np.radians(az_deg); z = np.array([-np.cos(a), -np.sin(a), 0.0]); x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
    M = np.eye(4); M[:3, :3] = np.c_[x, np.cross(z, x), z]; M[:3, 3] = p; return M


def test_independent_groups_merge_near_duplicates_and_exclude_train_neighbours():
    held = {"h1": _T([0, 0, 1], 30), "h2": _T([0.01, 0, 1], 31), "h3": _T([0.2, 0, 1], 30), "h4": _T([0, 0, 1], 45)}
    g = E.independent_groups(held, 0.03, 5.0)
    assert sorted(map(tuple, g)) == [("h1", "h2"), ("h3",), ("h4",)]
    groups, leak = E.heldout_groups({"t1": _T([0.205, 0, 1], 32)}, held, 0.03, 5.0)
    assert leak == ["h3"] and len(groups) == 2


def test_cache_roundtrip_and_crop_mapping(tmp_path):
    import numpy as np
    from types import SimpleNamespace
    from crossbot.perception import outlet as O
    full = np.zeros((480, 848), bool); full[200:230, 400:440] = True
    pk = lambda m: np.packbits(m.ravel())
    E._save(tmp_path / "000000_left_wrist_whole.npz",
            [{"concept": "portafilter", "score": 0.8, "mask_bits": pk(full), "shape": [480, 848]},
             {"concept": "coffee outlet", "score": 0.6, "mask_bits": pk(full), "shape": [480, 848]}], [480, 848], {"latency_s": 0.1})
    box = O.roi_crop_box(full); rgb = np.zeros((480, 848, 3), np.uint8); crop, s = O.crop_upscale(rgb, box)
    cm = np.zeros(crop.shape[:2], bool); cm[: crop.shape[0] // 2] = True              # top half of the crop
    E._save(tmp_path / "000000_left_wrist_crop.npz", [{"concept": "nozzle", "score": 0.5, "mask_bits": pk(cm)}],
            list(crop.shape[:2]), {"box": list(box), "scale": s})
    fr = SimpleNamespace(depth_m=np.zeros((480, 848), np.float32), T_map_optical=np.eye(4),
                         intrinsics=SimpleNamespace(fx=400.0, fy=400.0, cx=424.0, cy=240.0))
    c = E.frame_candidates(tmp_path, 0, "left_wrist", fr)
    assert [d["concept"] for d in c["C0_base"]] == ["coffee outlet"] and c["C1_prompts"] == [] and c["C3_roi_tip"] == []   # no valid depth -> no tip
    m2 = c["C2_roi_crop"][0]["mask"]
    ys, xs = np.nonzero(m2)
    assert m2.shape == (480, 848) and xs.min() == box[0] and xs.max() == box[2] - 1 and ys.min() == box[1]
    assert abs(ys.max() - (box[1] + (box[3] - box[1]) / 2)) <= 1


def test_calibrate_uses_train_alpha_and_requires_heldout_groups():
    tr = [{"group": f"t{k}", "nsig": [0.5, 0.5, 0.5], "maha2": 0.75, "rbin": "0.25-0.30"} for k in range(12)]
    he = [{"group": f"h{k}", "nsig": [0.5, 0.5, 3.0], "maha2": 9.5, "rbin": "0.25-0.30"} for k in range(12)]
    spec = {"min_heldout_groups": 10, "min_joint_coverage": 0.9}
    c = E.calibrate(tr, he, spec)
    assert c["alpha_train"] == 1.0 and c["status"] == "not_calibrated" and c["heldout_at_alpha_train"]["joint"] == 0.0
    good = [dict(r, nsig=[0.5, 0.5, 0.5], maha2=0.75) for r in he]
    assert E.calibrate(tr, good, spec)["status"] == "calibrated"
    assert E.calibrate(tr, good[:5], spec)["status"] == "insufficient_heldout_groups"
