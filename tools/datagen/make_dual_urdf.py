import os
"""Build the dual xArm-7 + xArm-gripper URDF used by cuRobo, with arm bases where the twin puts them.

Source: xarm_ros2 (jazzy, xArm-Developer, BSD-3) xarm_description, expanded once with xacro
(dof:=7 robot_type:=xarm add_gripper:=true) into configs/curobo/xarm7_gripper_single.urdf. This script prefixes every
link/joint with left_/right_ and fixes both arms to one `world` link at the base poses from setup.json (or a calibration
file through scene-compatible fields). Mesh paths stay package://xarm_description/..., so cuRobo's --asset-path is the
directory that CONTAINS xarm_description (third_party/xarm_ros2).

    python tools/datagen/make_dual_urdf.py            -> configs/curobo/dual_xarm7.urdf
"""
import argparse, copy, json, math
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def arm_bases(setup):
    top = float(setup["table"]["top_height"])
    out = {}
    for side, a in setup["arms"].items():
        bx, by = a["base_xy"]
        out[side] = {"xyz": [float(bx), float(by), top + float(a.get("pedestal_height", 0.0))], "rpy": [0.0, 0.0, math.radians(float(a["yaw_deg"]))]}
    return out


def build(single_urdf: Path, setup: dict) -> ET.ElementTree:
    src = ET.parse(single_urdf).getroot()
    robot = ET.Element("robot", {"name": "dual_xarm7"})
    ET.SubElement(robot, "link", {"name": "world"})
    for side, base in arm_bases(setup).items():
        p = side + "_"
        for el in src:
            if el.tag not in ("link", "joint"):
                continue
            name = el.get("name", "")
            if name == "world" or name == "world_joint" or "${" in name:
                continue
            e = copy.deepcopy(el)
            e.set("name", p + name)
            if e.tag == "joint":
                for tag in ("parent", "child"):
                    t = e.find(tag)
                    t.set("link", p + t.get("link"))
                m = e.find("mimic")
                if m is not None:
                    m.set("joint", p + m.get("joint"))
            robot.append(e)
        j = ET.SubElement(robot, "joint", {"name": p + "base_joint", "type": "fixed"})
        ET.SubElement(j, "parent", {"link": "world"}); ET.SubElement(j, "child", {"link": p + "link_base"})
        ET.SubElement(j, "origin", {"xyz": " ".join(f"{v:.6f}" for v in base["xyz"]), "rpy": " ".join(f"{v:.9f}" for v in base["rpy"])})
    return ET.ElementTree(robot)


def build_single(single_urdf: Path) -> ET.ElementTree:
    """One arm, root link_base (no world link), unexpanded xacro leftovers removed. Used by the per-arm cuRobo planners."""
    src = ET.parse(single_urdf).getroot()
    robot = ET.Element("robot", {"name": "xarm7_gripper"})
    for el in src:
        if el.tag not in ("link", "joint"):
            continue
        name = el.get("name", "")
        if name in ("world", "world_joint") or "${" in name:
            continue
        robot.append(copy.deepcopy(el))
    return ET.ElementTree(robot)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", default=str(ROOT / "configs/curobo/xarm7_gripper_single.urdf"))
    ap.add_argument("--setup", default=os.environ.get("CROSSBOT_SETUP") or str(ROOT / "setup.json"))
    ap.add_argument("--out", default=str(ROOT / "configs/curobo/dual_xarm7.urdf"))
    ap.add_argument("--single-out", default=str(ROOT / "configs/curobo/xarm7_gripper.urdf"))
    a = ap.parse_args()
    ts = build_single(Path(a.single)); ET.indent(ts, space=" "); ts.write(a.single_out, xml_declaration=True, encoding="utf-8")
    print("wrote", a.single_out)
    setup = json.loads(Path(a.setup).read_text())
    t = build(Path(a.single), setup)
    ET.indent(t, space=" ")
    t.write(a.out, xml_declaration=True, encoding="utf-8")
    print("wrote", a.out, json.dumps(arm_bases(setup)))
