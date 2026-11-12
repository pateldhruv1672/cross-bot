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


def test_bar():
    bar = {"min_visible_accept_rate": 0.8, "min_visible_viewpoints": 3}
    assert E.meets_bar(cell(10, 8), bar)
    assert not E.meets_bar(cell(10, 7), bar)
    assert not E.meets_bar(cell(10, 9, fp=1), bar)
    assert not E.meets_bar(cell(10, 9, wl=1), bar)
    assert not E.meets_bar(cell(10, 9, vps=2), bar)
    assert not E.meets_bar(None, bar) and not E.meets_bar(cell(0, 0), bar)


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
