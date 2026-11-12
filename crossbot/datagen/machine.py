"""De'Longhi Magnifica (ESAM3300) control logic for the simulated stand-in.

Button set and behaviour from the ESAM3300 manual ("Description of control panel"): on/off, one cup, two cups,
hot water, rinse/descale, ground coffee. The geometry is the coffee_env agent's procedural stand-in
(tools/envs/coffee_station.MAGNIFICA); this module adds what the data pipeline needs: which button is which, press
detection with hysteresis from the simulated button joint travel, and the machine state machine that the success
checker reads. Pure Python, no Isaac.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional

# Labels, stroke and press threshold come from the coffee_env agent's articulated stand-in
# (tools/envs/coffee_station.MAGNIFICA["buttons"]): prismatic joint, 0 = rest, -travel_m = fully pressed,
# pressed when the cap is below pressed_below_m. Kept as literals here so this module imports without the repo's
# tools/ on the path; tests/test_datagen.py checks they still match coffee_station.
BUTTONS = ("power", "one_cup", "two_cups", "hot_water_steam", "rinse", "ground_coffee")
TRAVEL_M = 0.004            # button stroke (prismatic joint limit)
PRESS_M = 0.003             # travel that counts as a press (= -pressed_below_m)
RELEASE_M = 0.0010          # travel below which a pressed button counts as released (hysteresis)
BREW_S = {"one_cup": 20.0, "two_cups": 35.0}


@dataclass
class MachineState:
    power: bool = False
    brewing: Optional[str] = None
    hot_water: bool = False
    rinsing: bool = False
    ground_coffee: bool = False
    t_busy_until: float = 0.0
    log: List[dict] = field(default_factory=list)

    def snapshot(self) -> Dict:
        return {"power": self.power, "brewing": self.brewing, "hot_water": self.hot_water, "rinsing": self.rinsing,
                "ground_coffee": self.ground_coffee}


class ButtonPanel:
    """Turns per-step button travels into discrete press events and machine state changes."""

    def __init__(self, state: Optional[MachineState] = None):
        self.state = state or MachineState()
        self.down = {b: False for b in BUTTONS}
        self.max_travel = {b: 0.0 for b in BUTTONS}
        self.presses: List[dict] = []

    def update(self, t: float, travel: Dict[str, float]) -> List[dict]:
        events = []
        for b in BUTTONS:
            x = float(travel.get(b, 0.0))
            self.max_travel[b] = max(self.max_travel[b], x)
            if not self.down[b] and x >= PRESS_M:
                self.down[b] = True
                events.append({"t": t, "button": b, "event": "press"})
                self._on_press(t, b)
            elif self.down[b] and x <= RELEASE_M:
                self.down[b] = False
                events.append({"t": t, "button": b, "event": "release"})
        s = self.state
        if s.brewing and t >= s.t_busy_until:
            s.brewing = None
        self.presses.extend(events)
        return events

    def _on_press(self, t: float, b: str):
        s = self.state
        if b == "power":
            s.power = not s.power
            if not s.power:
                s.brewing, s.hot_water, s.rinsing = None, False, False
        elif not s.power:
            pass                                        # other buttons do nothing while off
        elif b in ("one_cup", "two_cups") and s.brewing is None:
            s.brewing, s.t_busy_until = b, t + BREW_S[b]
        elif b == "hot_water_steam":
            s.hot_water = not s.hot_water
        elif b == "rinse":
            s.rinsing = True
        elif b == "ground_coffee":
            s.ground_coffee = not s.ground_coffee
        s.log.append({"t": t, "button": b, "state": s.snapshot()})
