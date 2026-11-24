# S7 / E4 pre-registration: cross-robot continuation under shared memory none / objects / objects + task ledger

Committed BEFORE any held-out run. Code under test: the commit that adds this file (branch `integration/strategy-share`,
base main `57ae463`). Harness: `crossbot/experiments/share/e4_continuation.py`; policies:
`crossbot/runtime/continuation.py`; runtime hook: `RobotRuntime(continuation=...)` (default `restart` = main).

## Evidence class
Symbolic world, in process, `privileged_evaluation` (SymbolicWorld coffee_lab, real RobotRuntime/RobotAgent/ActuatorGate,
in-process EventLog and SharedCanvas backends). Not physics, not hardware, no real perception. Labelled in every table.

## Conditions (6)
`none_restart`, `none_state` (paper: none), `objects_restart`, `objects_state` (paper: objects), `ledger_main`
(paper: objects + task ledger; main's current takeover rule), `ledger_continue` (paper: objects + task ledger; ledger
continuation). Definitions: `docs/strategies/S7.md`.

## Scenarios (25) and seeds
`scenarios()` in the harness: serve_coffee control / after_accept / after_step1-6 / mid_action0-6 (xArm stops, G1 can
continue); locate_person control / after_accept / mid_action0 (Go2 stops); deliver_tray control / after_accept /
after_step1-2 / mid_action0-2 (G1 stops; no other capable robot). Seeds only shuffle the robots' tick order.
- Development (used while building; may be inspected and re-run): seeds 0, 1.
- Held-out (run once, after this commit, no code change in between): seeds 10, 11, 12, 13, 14 -> 6 x 25 x 5 = 750 runs.
Run parameters fixed: max_rounds 900, quiet_rounds 260, grace_rounds 40, simulated clock +1 s per round plus each world
action's symbolic duration; lease_s / defer_s from the coffee_lab pack unchanged.

## Metrics (per condition; stop scenarios and controls reported separately)
Primary: completion rate on stop scenarios (`completed` = world success atoms hold AND some ledger shows the task
completed), and repeated non-idempotent executions (total and runs with >0). Secondary: stranded rate, escalation rate
(reject + operator alert), explicit fail, double-press runs, failed side-effecting attempts (conflicts), runs where a
takeover was refused by main's rule, multi-executor runs, end-to-end `delivered`. Per-scenario-family breakdown
(serve / locate / deliver) and per-stop-type (after_step vs mid_action).

## Expectations stated before the run (not gates)
- `ledger_main`: stop scenarios mostly stranded after the first side-effecting command (known defect), 0 repeats.
- `ledger_continue`: completions at clean boundaries and verified in-flight steps, 0 repeats, escalations where the
  stopped robot holds the object or the in-flight outcome is unobservable; deliver_tray stop scenarios stranded
  (no capable successor exists; nobody is left to escalate).
- no-ledger conditions: completions possible but with repeated side effects (double brew) and conflicts.

## Stop rules and integrity
- Every held-out run is reported, including failures; no retries, no reruns to improve numbers.
- If a HARNESS bug (not a policy outcome) is found in held-out output, the fix is committed separately, the full
  held-out set is rerun under a new results version, and both versions are reported with the reason.
- No parameter, scenario or policy change is made after looking at held-out results within this pre-registration.
