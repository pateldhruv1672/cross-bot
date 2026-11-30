"""Write configs/curobo/xarm7_gripper_planning.urdf: configs/curobo/xarm7_gripper.urdf with the planner operating windows
of configs/curobo/joint_windows.json as the joint limits of joint1..joint7 (everything else identical apart from trailing whitespace).

    python tools/curobo/make_planning_urdf.py        (stdlib only)
"""
import json, math, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "configs/curobo/xarm7_gripper.urdf"
OUT = ROOT / "configs/curobo/xarm7_gripper_planning.urdf"
WIN = ROOT / "configs/curobo/joint_windows.json"


def build(src_text, windows_deg, hardware_deg):
    out = src_text
    for j, (lo, hi) in windows_deg.items():
        hlo, hhi = hardware_deg[j]
        assert hlo <= lo < hi <= hhi, (j, lo, hi, hlo, hhi)
        pat = re.compile(r'(<joint name="%s" type="revolute">.*?<limit [^>]*?)lower="[^"]*" upper="[^"]*"' % re.escape(j), re.S)
        out, n = pat.subn(lambda m: m.group(1) + 'lower="%.9f" upper="%.9f"' % (math.radians(lo), math.radians(hi)), out, count=1)
        assert n == 1, j
    return out


if __name__ == "__main__":
    w = json.loads(WIN.read_text())
    txt = build(SRC.read_text(), w["deg"], w["hardware_deg"])
    OUT.write_text("\n".join(l.rstrip() for l in txt.splitlines()) + "\n")
    print("wrote", OUT)
