"""Capability manifests. They are written into MessyNav/MessyMem prompts (robot limits as plain text) and used by
the shared canvas to decide whether another robot's body-conditioned outcome transfers to the reader.
Numbers are datasheet values or estimates: VERIFY on the real hardware before relying on them.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional


@dataclass
class Manifest:
    robot: str
    description: str
    mobile: bool
    arms: int
    end_effector: str
    payload_kg: float                 # per arm / gripper (0 = cannot carry in a hand)
    gripper_max_open_m: float
    reach_m: float
    footprint_m: Optional[List[float]]
    can_open_doors: Dict[str, bool]   # {"push": bool, "pull": bool}
    max_push_force_n: float
    max_pull_force_n: float
    primitives: Dict[str, str]        # name -> description (written into planner prompts)
    sensors: List[str]
    notes: str = ""
    verified: bool = False

    def limits_text(self) -> str:
        """Robot limits as plain text, the way MessyNav puts them in its prompts (App. B.2/B.3)."""
        lines = [f"- The robot is {self.description}."]
        if self.arms == 0:
            lines += ["- It has NO arm or gripper: it cannot pick up, swipe, push open or carry objects in a hand.",
                      "- It can only move its body, observe, and ask another robot for help."]
        else:
            lines += [f"- It has {self.arms} arm(s) with {self.end_effector}.",
                      f"- It can only carry about {self.payload_kg:g} kg per {('hand' if 'hand' in self.end_effector else 'gripper')} at a time.",
                      f"- The gripper/hand can open up to {self.gripper_max_open_m * 100:.1f} cm wide.",
                      f"- Arm reach is about {self.reach_m:.2f} m from the base."]
        lines.append("- It is mobile." if self.mobile else "- Its base is FIXED: it cannot move to objects; objects must be within reach.")
        if self.footprint_m:
            lines.append(f"- The footprint is about {self.footprint_m[0]:.2f} m x {self.footprint_m[1]:.2f} m.")
        return "\n".join(lines)

    def to_dict(self):
        return asdict(self)


MANIFESTS: Dict[str, Manifest] = {
    "xarm7_bimanual": Manifest(
        robot="xarm7_bimanual", description="a fixed bimanual station with two UFactory xArm-7 arms on a table",
        mobile=False, arms=2, end_effector="parallel grippers (UFactory xArm Gripper)", payload_kg=3.5,
        gripper_max_open_m=0.086, reach_m=0.70, footprint_m=None, can_open_doors={"push": False, "pull": False},
        max_push_force_n=30.0, max_pull_force_n=30.0,
        primitives={"move_arm_to": "move one arm's gripper to [x, y, z] (collision-free motion)",
                    "pick": "grasp an object with one arm and lift it", "place": "place the held object at a target",
                    "press": "press a button or switch", "handover": "pass an object from one arm to the other",
                    "inspect": "look at a region with a wrist camera"},
        sensors=["D435i left wrist", "D435i right wrist", "D435i bird's-eye"],
        notes="xArm-7 payload 3.5 kg and 700 mm reach are datasheet values; gripper opening per UFactory gripper spec."),
    "g1": Manifest(
        robot="g1", description="a Unitree G1 humanoid with two BrainCo Revo2 five-finger hands",
        mobile=True, arms=2, end_effector="five-finger hands (Revo2)", payload_kg=2.0, gripper_max_open_m=0.10,
        reach_m=0.55, footprint_m=[0.45, 0.30], can_open_doors={"push": True, "pull": True},
        max_push_force_n=60.0, max_pull_force_n=40.0,
        primitives={"move_to": "walk to [x, y] or to an object/place with an offset", "pick": "grasp and lift an object",
                    "place": "put the held object down at a target", "carry_tray": "hold a tray level with both hands while walking",
                    "open_door": "open a door (push or pull)", "inspect": "look at a region"},
        sensors=["D435i head", "Livox Mid-360 LiDAR"],
        notes="Arm payload, hand opening and door forces are ESTIMATES; verify on hardware."),
    "go2": Manifest(
        robot="go2", description="a Unitree Go2 quadruped", mobile=True, arms=0, end_effector="none",
        payload_kg=0.0, gripper_max_open_m=0.0, reach_m=0.0, footprint_m=[0.70, 0.31],
        can_open_doors={"push": False, "pull": False}, max_push_force_n=0.0, max_pull_force_n=0.0,
        primitives={"move_to": "walk to [x, y] or to an object/place with an offset (Nav2)",
                    "explore_frontier": "go to the most informative unexplored frontier",
                    "inspect": "turn to look at a region", "request_help": "ask another robot to move an obstacle or open a door"},
        sensors=["front camera", "D435i front", "Unitree L1 LiDAR"],
        notes="No manipulator in this setup."),
}
