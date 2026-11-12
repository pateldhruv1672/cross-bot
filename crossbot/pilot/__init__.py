"""Cross-Bot integration pilot: one visible coffee_lab simulation with the G1 (+ Revo2) whole-body controller and the
Go2 velocity policy, safety gates, recording and hooks for the sensor / Nav2 / agent workstreams.

Pure-Python parts (no Isaac): ``safety`` (root-release readiness gate, fall monitors, stop requests), ``schedule``
(phase schedules), ``preflight`` (Nav2-map path checks), ``recorder`` (episode writer + video preview), ``metrics``
(commanded vs measured motion), ``hooks`` (external command inbox, live state, workstream availability).
The Isaac launcher is ``tools/pilot/coffee_pilot.py``. See docs/PILOT_INTEGRATION.md.
"""
