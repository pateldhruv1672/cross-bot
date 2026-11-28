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
Not simulator reads, listed in each result when they fire: XS1 (cup size prior until a depth measurement succeeds),
XP1 (press contact from encoders only when the articulation exposes no joint efforts).
Liquid: not simulated as particles; profile sim-fill-unverified reports fill only when the camera measures it.
"""
from __future__ import annotations

from typing import Dict, Optional

FLAG_ENV = "CROSSBOT_SIM_READS_BASELINE"
KWARG = "sim_reads_baseline"


def report(xarm_kwargs: Optional[Dict] = None) -> Dict:
    kw = dict(xarm_kwargs or {})
    base = bool(kw.get(KWARG, False))
    return {"id": "F11", "name": "xarm_simulator_read", "active": base,
            "switch": "xarm_kwargs.json %s (default false); env %s=1 inside the station" % (KWARG, FLAG_ENV),
            "detail": ("labelled baseline: primitives may read the simulated cup/liquid (each read listed as F11 in the result)" if base else
                       "strict: simulator cup/machine/liquid reads refuse (SimReadRefused); verification from RGB-D + Cosmos + SAM 3, "
                       "finger encoders/efforts and joint FK x in-hand offset; simulator checks recorded as evaluation_only"),
            "closed": ["F8 grasp verification (encoders/effort)", "F9 hidden-cup place (proprioceptive release estimate, no target stand-in)",
                       "F11 cup pose / tilt / acceleration / place check / distractor obstacles"],
            "non_simulator_gaps": ["XS1 cup size prior until measured", "XP1 press contact from encoders when no effort API"],
            "profile_note": "sim-fill-unverified concerns liquid volume only (no particle liquid in the simulator)"}
