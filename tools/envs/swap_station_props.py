"""Re-author selected props in an EXISTING built coffee_lab.usda from the current layout.yaml, without Isaac (pxr only).

Used when one station object changes and a full rebuild (Isaac python: xArm station layer, people, robots) is not
possible or not wanted: the listed /World/Props/<id> prims are removed and rebuilt with build_coffee_lab.place_prop,
exactly as a full build places them; everything else in the file is kept byte-for-byte at the layer level.

    python tools/envs/swap_station_props.py --in envs/coffee_lab/usd/coffee_lab.usda --out <new.usda> --ids mug_1,tray
"""
import argparse, json, shutil, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import coffee_layout as cl  # noqa: E402
import build_coffee_lab as B  # noqa: E402
from pxr import Usd  # noqa: E402


def swap(src, dst, ids, layout=None):
    lay = cl.load(layout or cl.LAYOUT)
    src, dst = Path(src), Path(dst)
    if src.resolve() != dst.resolve():
        shutil.copyfile(src, dst)
    stage = Usd.Stage.Open(str(dst))
    props = {p["id"]: p for p in cl.all_props(lay)}
    mats = {"proxy": None}
    done = []
    for pid in ids:
        if pid not in props:
            raise KeyError(f"{pid} not in layout props/station items")
        path = f"/World/Props/{pid}"
        if stage.GetPrimAtPath(path):
            stage.RemovePrim(path)
        B.place_prop(stage, lay, props[pid], dst.parent, False, mats)
        done.append({"id": pid, "asset": props[pid]["asset"], "pos": props[pid]["pos"], "asset_yaw": props[pid]["asset_yaw"]})
    cld = dict(stage.GetRootLayer().customLayerData)
    cld["crossbot:swapped_props"] = json.dumps(done)
    stage.GetRootLayer().customLayerData = cld
    stage.GetRootLayer().Save()
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ids", required=True); ap.add_argument("--layout", default=None)
    a = ap.parse_args()
    print(json.dumps(swap(a.src, a.out, [i for i in a.ids.split(",") if i], a.layout), indent=1))
