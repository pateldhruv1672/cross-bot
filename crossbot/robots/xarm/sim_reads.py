"""What the xArm station primitives may read from the simulator, for core's zero-rule gate (crossbot.agents.team.core.zero_rule).

Import-light (no Isaac). report(xarm_kwargs) answers from the run's binding kwargs (xarm_kwargs.json) whether the labelled
baseline that reads simulator state is on. Default (no kwarg): strict, F11 inactive.

Strict primitives (tools/datagen/collect.py run_station_primitives, CROSSBOT_SIM_READS_BASELINE unset):
  * cup pose for every skill: perceived (bird-eye/wrist RGB-D + Cosmos + SAM 3) or proprioceptive (joint FK x in-hand offset);
    a read with no estimate raises SimReadRefused instead of reading the simulated cup.
  * held-cup tilt and acceleration: joint FK x in-hand offset; the tilt-abort limit assumes a full cup (no simulated liquid read).
  * grasp verification (F8): finger encoders after the lift (+ grip effort when exposed, + camera when the cup is visible).
  * place verification: re-perception at the release spot, or under the brew head the proprioceptive release estimate (F9);
    no target stand-in. The simulator's place check is recorded under evaluation_only.
  * press: fingertip travel from kinematics + push force from joint efforts; the machine's simulated panel is evaluation only.
  * other objects on the table: bird-eye depth columns at each station inspect (not the scene's distractor list).
Strict also refuses to grasp on the catalogue cup size (XS1) and to accept a press without a joint-effort reading (XP1).
The full item list is crossbot.robots.xarm.cafe_station.zero_rule_items (core's zero-rule gate calls it).
Liquid: not simulated as particles; profile sim-fill-unverified reports fill only when the camera measures it.
"""
from __future__ import annotations

from typing import Dict, Optional

FLAG_ENV = "CROSSBOT_SIM_READS_BASELINE"
KWARG = "sim_reads_baseline"


def report(xarm_kwargs: Optional[Dict] = None) -> Dict:
    """F11 item plus every other xArm zero-rule item (crossbot.robots.xarm.cafe_station.zero_rule_items is the source)."""
    from crossbot.robots.xarm.cafe_station import zero_rule_items
    items = zero_rule_items(dict(xarm_kwargs or {}))
    f11 = next(i for i in items if i["id"] == "F11")
    return dict(f11, switch="xarm_kwargs.json %s (default false); env %s=1 inside the station" % (KWARG, FLAG_ENV), items=items)
