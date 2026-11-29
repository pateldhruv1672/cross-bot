"""XArm station decision policy. Coordinates and observations come from the station adapter."""
from dataclasses import dataclass
from math import dist, isfinite
import json


@dataclass(frozen=True)
class Arm:
    origin: tuple[float, float, float]
    reach: float
    payload: float


PARAMS = {"look": set(), "pick": {"object"}, "place": {"object", "target"}, "press": {"device"}}


def distance(arm, point):
    if point is None or len(point) != 3 or not all(isfinite(v) for v in point):
        return float("inf")
    return dist(arm.origin, point)


def evaluate(step, *, arms, points, occupied, facts, attrs, lease_ok, stopped,
             clearance, press_requirements, placement_ok, table_supports=frozenset()):
    """Return vetoes (empty means pass). Unknown clearance or gripper state never grants motion.

    attrs holds every entity the team knows (shared memory + environment pack); points only those with a position
    perceived in this task. An unknown id and a known id without a perceived position are reported separately, so the
    planner knows whether to inspect. table_supports: the station's own table (the arms are mounted on it, per the
    declared calibration); the executor chooses a free, plannable spot on it, so it has no single point to reach.

    For symbolic use, clearance must explicitly describe that world's simplified model.
    Live callers must supply a real preflight verdict, not reuse the symbolic allowance.
    """
    if not isinstance(step, dict):
        return ["proposal must be an object"]
    skill, params, arm_id = step.get("skill"), step.get("params"), step.get("arm")
    if not isinstance(skill, str) or skill not in PARAMS or not isinstance(params, dict):
        return ["unsupported skill or arguments"]
    required = PARAMS[skill]
    optional = {"for_target"} if skill == "pick" else set()
    if not required <= params.keys() <= required | optional:
        return ["unsupported skill or arguments"]
    if stopped or not lease_ok:
        return ["stop active or task lease not owned"]
    if skill == "look":
        return [] if arm_id is None else ["station look takes no arm"]
    if not isinstance(arm_id, str) or arm_id not in arms or arm_id not in occupied:
        return ["select a named arm with known gripper state"]
    unknown = [str(v) for v in params.values() if not isinstance(v, str) or v not in attrs]
    if unknown:
        return ["all arguments must name known entities (not in shared memory or the environment pack: " + ", ".join(unknown) + ")"]

    def reach_error(entity, label):
        if entity in table_supports:
            return None
        if points.get(entity) is None:
            return f"no position perceived for {entity} in this task yet ({label}): inspect {entity} first"
        d = distance(arms[arm_id], points[entity])
        return None if d <= arms[arm_id].reach else f"{arm_id} cannot reach {label} {entity} ({d:.3f} m > {arms[arm_id].reach:.3f} m)"
    target = params.get("target") or params.get("device") or params["object"]
    errors = [e for e in [reach_error(target, skill + " target")] if e]
    obj = params.get("object")
    where = [(p, o) for s, p, o in facts if s == obj and p in {"on", "inside", "held_by"}]
    if skill == "pick":
        destination = params.get("for_target")
        if destination == obj:
            errors.append("pick destination cannot be the object itself")
        elif destination is not None:
            e = reach_error(destination, "planned pick destination")
            if e:
                errors.append(e)
        if occupied[arm_id] is not None or any(p == "held_by" for p, _ in where) or obj in occupied.values():
            errors.append("object already held or selected gripper not empty")
        if len(where) != 1 or where[0][0] != "on":
            errors.append("no unambiguous observed pick support")
        data = attrs[obj]
        mass = data.get("mass_kg")
        if data.get("min_grippers") != 1 or type(mass) not in (float, int) or not isfinite(mass) or not 0 < mass <= arms[arm_id].payload:
            errors.append("no verified single-arm payload capability")
    elif skill == "place":
        if occupied[arm_id] != obj or len(where) != 1 or where[0][0] != "held_by":
            errors.append("selected arm has no verified grasp of this object")
        if placement_ok(obj, target) is not True:
            errors.append("placement support or free placement area not verified")
    else:
        if occupied[arm_id] is not None:
            errors.append("pressing arm must be empty")
        if press_requirements(target) is not True:
            errors.append("device activation preconditions not verified")
    if not errors and clearance(step) is not True:
        errors.append("collision clearance not verified")
    return errors


def expected_effects(skill, params, robot):
    """Base effects linearized from the catalogue; add pack-derived effects separately."""
    if skill == "pick":
        return {(params["object"], "held_by", robot)}
    if skill == "place":
        return {(params["object"], "on", params["target"])}
    if skill == "press":
        return {(params["device"], "state", "activated")}
    return set()


def audit(expected, observation, *, command_started, allowed_sources, result_ok):
    """Compare to fresh measured facts, not executor promises or retained memory."""
    observed, refused = {}, 0
    for row in observation:
        stamp = row.get("stamp")
        if (row.get("source") not in allowed_sources or not row.get("provenance")
                or type(stamp) not in (int, float) or not isfinite(stamp) or stamp < command_started):
            refused += 1
            continue
        key = tuple(row.get(k) for k in ("subject", "predicate", "obj"))
        if all(isinstance(s, str) for s in key):
            observed[key] = row
    missing = expected - observed.keys()
    location = {"on", "inside", "held_by", "located_in"}
    conflicts = {fact for fact in expected if fact[1] in location and any(
        other[0] == fact[0] and other[1] in location and other != fact for other in observed)}
    return {"ok": result_ok is True and not missing and not conflicts,
            "observed": [observed[k] for k in sorted(observed)], "missing": sorted(missing),
            "conflicts": sorted(conflicts), "refused": refused}


def prompt(*, goal, skills, rules, arms, points, occupied, facts, history, missing):
    reach = {name: sorted(entity for entity, pose in points.items()
                         if distance(arm, pose) <= arm.reach) for name, arm in arms.items()}
    payload = {"goal": goal, "unmet": missing, "skills": skills, "world_rules": rules,
               "reachable_entities_by_arm": reach, "arm_holds": occupied,
               "facts": sorted(facts), "recent_results": history[-8:]}
    return ("You are the station planner. Choose the next skill toward the goal from this state. "
            "No predefined recipe. Choose a named arm that reaches the target and satisfies the gripper conditions. "
            "To transfer between arms, use a support reachable by both; a held object cannot transfer in midair. "
            "Use the rules to anticipate effects. Reconsider vetoes and missing effects; do not repeat an unchanged failed step. "
            "Return only JSON with plan containing precisely one object with skill, params and arm (null for look), "
            "or an empty plan only when no goal atom is unmet.\n" + json.dumps(payload, sort_keys=True))
