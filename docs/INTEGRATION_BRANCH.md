# Branches

`main` holds the consolidated thesis code. On 2026-12-03 it was fast-forwarded to the head of `integration/thesis-system`, the branch into which all thesis work had been merged since 2026-11-26, so `main` now contains every merged change with its full history. Nothing was force-pushed and no branch was deleted.

- **New work** branches from `main` and comes back through a pull request.
- **`integration/thesis-system`** points at the same commit and is kept because the lab machines' run worktrees and code-sync jobs follow it. Keep the two branches identical: land changes on `main` and fast-forward `integration/thesis-system` (or the reverse), never let them diverge.
- **Feature branches** (`agents/*`, `xarm-team/*`, `g1/*`, `perception/*`, ...) are kept on GitHub as history. Some carry one or two commits that were superseded or not merged; check `git log main..<branch>` before reviving one.

## How the integration branch was built (2026-11-26)

Consolidated on 2026-11-26 from `core/cafe-host` @ c510b56, which already contained `main` (e5004d4) and the previous
`integration/thesis-system` (bf9fe00). The branches below were merged on top with `--no-ff`; every merge was textually clean.
Other branches are kept unchanged on GitHub as history; nothing was deleted.

| Area | Branch | Head merged |
|---|---|---|
| Café scene: G1 demonstration tray, D00864 cup | env/cafe-flat-tray-d00864 | 79e533b |
| Café scene: machine-independent robot asset paths | env/cafe-g1-relpath | de5faa5 |
| Café G1 body binding | g1/cafe-controller | 9f5d58c |
| Café Go2 binding | go2/cafe-controller | 4bbf40d |
| xArm team (OpenRouter planner provider) | agents/xarm-team | 84b6d1b |
| G1 team | agents/g1-team | 8073e59 |
| Go2 team | agents/go2-team | ad5a34c |
| xArm primitives, ArUco + cuRobo, G1 tray in xArm scenes | perception/aruco-curobo | 361e4fe |
| Cosmos-Reason2 pointing study | vlm/cosmos-pointing | 3911c28 |
| Policy evaluation runner | crossbot/policy-eval | b915969 |
| North Star harness and report metrics | crossbot/northstar-harness | 33bee4a |
| LiLa-WAM | crossbot/wam | 8f8ab6a |
| pi0.5 training paths | crossbot/pi05 | 42cb4f2 |

Already included through core/cafe-host: agents/team-core (470c595), agents/langgraph-teams, crossbot/serve100-spark-eval.

Checks at consolidation (CPU only): all 116 changed Python files compile; pyflakes finds no new undefined names; the three
team packages export `build_team` and the café bindings import; focused tests (fiducials, tray, G1, Go2, multitable layout)
88 passed, 9 skipped for missing robot policy weights.

Not yet validated: the integrated three-robot café run in Isaac Sim. Treat this branch as the integration candidate until
that run passes.
