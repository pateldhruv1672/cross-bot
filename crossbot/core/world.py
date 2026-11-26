"""Symbolic-kinematic task world: the environment-agnostic simulator behind the symbolic body backend.

It is built ONLY from an environment pack (priors + hidden scenario + observation model + rules), robot resumes
(kinematics, payload, sensors) and the skill catalog (preconditions/effects). It checks what a symbolic world can
check honestly: capability (hardware vs skill), payload vs object mass, arm reach from a fixed base, hand height range
for mobile bases, sensor range for inspection, closed doors on the path, free hands, and the catalog's preconditions;
and it applies effects plus the pack's rules. It does NOT simulate contact, grasp stability or locomotion dynamics:
those are Isaac Sim's job (envs/<pack>/ physics checks) and the trained policies'.
Facts use the memory vocabulary, so what a robot observes here is what it would push to the shared memory.
"""
from __future__ import annotations
import copy, math, re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .capability import param_gaps, skill_gaps
from .support import placement_verdict, support_verdict

LOCATION = {"on", "inside", "held_by"}
FUNCTIONAL = {"status", "state", "door_state", "contents", "near", "sitting_at", "fault_location", "health", "located_in", "at_position"}
_PAT = re.compile(r"^\s*(not\s+)?([a-z_][a-z0-9_]*)\(\s*([^,()]+?)\s*(?:,\s*([^,()]+?)\s*)?\)\s*$")


def parse_atom(text: str) -> Tuple[bool, str, str, Optional[str]]:
    m = _PAT.match(text)
    if not m:
        raise ValueError(f"cannot parse {text!r}")
    return bool(m.group(1)), m.group(2), m.group(3), m.group(4)


class FactStore:
    """Ground-truth facts with the memory graph's functional/exclusive semantics."""
    def __init__(self):
        self.f: Set[Tuple[str, str, Any]] = set()

    def add(self, s, p, o):
        o = tuple(o) if isinstance(o, list) else o
        if p in LOCATION:
            self.f -= {x for x in self.f if x[0] == s and x[1] in LOCATION}
        elif p in FUNCTIONAL:
            self.f -= {x for x in self.f if x[0] == s and x[1] == p}
        self.f.add((s, p, o))

    def remove(self, s, p, o="*"):
        self.f -= {x for x in self.f if x[0] == s and x[1] == p and (o == "*" or x[2] == o)}

    def holds(self, s, p, o="*") -> bool:
        return any(x[0] == s and x[1] == p and (o == "*" or x[2] == o) for x in self.f) if s != "*" else \
            any(x[1] == p and (o == "*" or x[2] == o) for x in self.f)

    def obj(self, s, p):
        return next((x[2] for x in self.f if x[0] == s and x[1] == p), None)

    def subjects(self, p, o="*") -> List[str]:
        return sorted(x[0] for x in self.f if x[1] == p and (o == "*" or x[2] == o))

    def about(self, s) -> List[Tuple[str, str, Any]]:
        return [x for x in self.f if x[0] == s]


def json_key(o):
    return tuple(o) if isinstance(o, list) else o


def _d2(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _d3(a, b) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


class SymbolicWorld:
    MOBILE_REACH_MARGIN = 0.25     # m a mobile manipulator may step in from its approach pose (symbolic only)
    NEAR_M = 1.0

    def __init__(self, pack, resumes: Dict[str, Any], catalog, registry, variant: Optional[str] = None,
                 overrides: Optional[Dict[str, Any]] = None, deployments: Optional[Dict[str, Any]] = None,
                 exclude: Iterable[str] = ()):
        self.pack, self.catalog, self.registry = pack, catalog, registry
        pri = pack.load_priors()
        self.regions = {k: v for k, v in pri.regions.items()}
        self.connections = list(pri.connections)
        self.E: Dict[str, Dict[str, Any]] = {}
        for e in pri.entities:
            self.E[e.id] = {"id": e.id, "type": e.type, "label": e.label or e.id.replace("_", " "), "pos": tuple(e.pos), "yaw": e.yaw_deg,
                            "approach": e.approach, "place_point": e.place_point, "parent": e.parent, "offset": e.offset,
                            "aliases": list(e.aliases), "attrs": dict(e.attrs)}
        self.facts = FactStore()
        for s, p, o in pri.facts:
            self.facts.add(s, p, o)
        sc = pack.scenario_facts(variant, overrides)
        self.variant = sc.get("variant")
        for s, p, o in sc["facts"]:
            self.facts.add(s, p, o)
        for k, a in sc["attrs"].items():
            if k in self.E:
                self.E[k]["attrs"].update(a)
        for k, e in self.E.items():          # resolved placement semantics travel with observations into memory (issue #12)
            e["attrs"]["support"] = support_verdict(e["type"], e["attrs"], e.get("place_point"), k).ok
        obs = pack.observation or {}
        self.ranges: Dict[str, float] = dict(obs.get("range_m", {}))
        self.enclosed_range = float(obs.get("enclosed_range_m", 1.5))
        self.rules = [(r.name, [parse_atom(c) for c in r.if_], [parse_atom(c) for c in r.then]) for r in pack.rules]
        # robots
        self.resumes = resumes
        dep = {k: v.model_dump() if hasattr(v, "model_dump") else dict(v) for k, v in pack.deployment.items()}
        for k, v in (deployments or {}).items():         # onboarded robots: {id: None} = pack default_spawn
            if v is None:
                dep[k] = {}
            else:
                dep[k] = v if isinstance(v, dict) else ({"mount": v} if isinstance(v, str) and not resumes[k].mobile else {"spawn": v})
        self.R: Dict[str, Dict[str, Any]] = {}
        self.undeployed: Dict[str, str] = {}
        for x in exclude:
            dep.pop(x, None)
        self.fleet = [rid for rid in resumes if rid in dep]
        for rid, r in resumes.items():
            if rid not in dep:
                continue                                   # not part of this run's fleet
            d = dep.get(rid) or {}
            if r.mobile:
                sp = d.get("spawn") or pack.default_spawn
                if sp is None:
                    self.undeployed[rid] = "no spawn in the pack deployment and no default_spawn"; continue
                pose = self._pose_of(sp)
                self.R[rid] = {"pose": pose, "mobile": True}
            else:
                m = d.get("mount")
                if not m or m not in self.E:
                    self.undeployed[rid] = f"fixed base needs deployment.mount (an entity id in the pack), got {m!r}"; continue
                me = self.E[m]; yaw = math.radians(me["yaw"]); top = me["attrs"].get("top_height", me["pos"][2])
                bases = []
                for a in r.arms:
                    x, y, z = a.mount_xyz
                    bases.append((a.id, (me["pos"][0] + x * math.cos(yaw) - y * math.sin(yaw), me["pos"][1] + x * math.sin(yaw) + y * math.cos(yaw), top + z), a))
                self.R[rid] = {"pose": (me["pos"][0], me["pos"][1], me["yaw"]), "mobile": False, "mount": m, "arm_bases": bases}
            self.E[rid] = {"id": rid, "type": "robot", "label": r.identity.name, "pos": None, "yaw": 0.0, "approach": None, "place_point": None,
                           "parent": None, "offset": None, "aliases": [], "attrs": {"embodiment": r.embodiment_class}}
        for rid in self.R:
            self.facts.add(rid, "located_in", self.region_of(self.pos(rid)) or "unknown")
        self.log: List[Dict[str, Any]] = []
        self.t = 0.0
        self._emitted: Dict[str, Set] = {}          # per robot: facts already reported (observation deltas only)

    # ---------------- geometry ----------------
    def _pose_of(self, ref) -> Tuple[float, float, float]:
        if isinstance(ref, (list, tuple)):
            return (float(ref[0]), float(ref[1]), float(ref[2]) if len(ref) > 2 else 0.0)
        e = self.E[ref]
        if e.get("approach"):
            return tuple(e["approach"])
        return (e["pos"][0], e["pos"][1], e.get("yaw", 0.0))

    def pos(self, eid: str, _depth: int = 0) -> Tuple[float, float, float]:
        if _depth > 12:
            raise RuntimeError(f"position cycle at {eid}")
        if eid in self.R:
            x, y, _ = self.R[eid]["pose"]
            return (x, y, 1.0)
        holder = self.facts.obj(eid, "held_by")
        if holder in self.R:
            st = self.R[holder]
            if st["mobile"]:
                x, y, yaw = st["pose"]; return (x + 0.3 * math.cos(math.radians(yaw)), y + 0.3 * math.sin(math.radians(yaw)), 1.0)
            b = st["arm_bases"][0][1]; return (b[0], b[1] - 0.25, b[2] + 0.25)
        sup = self.facts.obj(eid, "inside")
        if sup is not None and sup in self.E:
            return self.pos(sup, _depth + 1)
        sup = self.facts.obj(eid, "on")
        if sup is not None and sup in self.E and (self.E[sup]["type"] in ("object", "robot") or self.E[sup].get("parent")):
            return self.pos(sup, _depth + 1)               # resting on something movable: follows it
        # resting on a fixture: its own (prior or placement) position
        e = self.E[eid]
        if e.get("parent"):
            px, py, pz = self.pos(e["parent"], _depth + 1); ox, oy, oz = e.get("offset") or (0, 0, 0)
            return (px + ox, py + oy, pz + oz)
        return tuple(e["pos"])

    def region_of(self, p) -> Optional[str]:
        best = None
        for k, r in self.regions.items():
            x0, y0, x1, y1 = r.rect
            if x0 <= p[0] <= x1 and y0 <= p[1] <= y1:
                area = (x1 - x0) * (y1 - y0)
                if best is None or area < best[1]:
                    best = (k, area)
        return best[0] if best else None

    def _top_region(self, p) -> Optional[str]:
        """Region used for door connectivity: the one that appears in a connection (largest containing)."""
        conn = {c.a for c in self.connections} | {c.b for c in self.connections}
        hits = [k for k, r in self.regions.items() if k in conn and r.rect[0] <= p[0] <= r.rect[2] and r.rect[1] <= p[1] <= r.rect[3]]
        return hits[0] if hits else None

    def path(self, a, b) -> Tuple[List[str], float]:
        """(doors crossed, path length) between two points through the region graph (BFS)."""
        ra, rb = self._top_region(a), self._top_region(b)
        if ra is None or rb is None or ra == rb or not self.connections:
            return [], _d2(a, b) * 1.2
        prev = {ra: None}; q = [ra]
        while q:
            cur = q.pop(0)
            for c in self.connections:
                for x, y in ((c.a, c.b), (c.b, c.a)):
                    if x == cur and y not in prev:
                        prev[y] = (cur, c.via); q.append(y)
        if rb not in prev:
            return ["<unreachable>"], float("inf")
        doors, n = [], rb
        while prev[n] is not None:
            n, d = prev[n]; doors.append(d)
        doors.reverse()
        pts = [a] + [self.pos(d) for d in doors] + [b]
        return doors, sum(_d2(pts[i], pts[i + 1]) for i in range(len(pts) - 1)) * 1.2

    def blocked_doors(self, rid: str, target_xy) -> List[str]:
        doors, _ = self.path(self.pos(rid), target_xy)
        return [d for d in doors if d == "<unreachable>" or not self.facts.holds(d, "door_state", "open")]

    def approach_pose(self, rid: str, target: str) -> Tuple[float, float, float]:
        # PRIVILEGED, symbolic only: self.regions are AUTHORED layout regions. Entity ids take precedence; a region with
        # no waypoints uses its rect centre (not checked against furniture). Deployment navigation must take region goals
        # from memory / SLAM-map places and must never call SymbolicWorld.approach_pose.
        if target in self.regions and target not in self.E:
            reg = self.regions[target]
            wps = list(getattr(reg, "waypoints", None) or [])
            x, y = (wps[0][0], wps[0][1]) if wps else ((reg.rect[0] + reg.rect[2]) / 2, (reg.rect[1] + reg.rect[3]) / 2)
            rp = self.pos(rid)
            return (x, y, math.degrees(math.atan2(y - rp[1], x - rp[0])))
        e = self.E.get(target, {})
        if e.get("approach") and self.facts.obj(target, "held_by") is None:   # authored pose only while not carried
            return tuple(e["approach"])
        tp = self.pos(target); rp = self.pos(rid)
        d = _d2(tp, rp) or 1.0
        s = 0.6
        x, y = tp[0] + (rp[0] - tp[0]) * s / d, tp[1] + (rp[1] - tp[1]) * s / d
        return (x, y, math.degrees(math.atan2(tp[1] - y, tp[0] - x)))

    # ---------------- derived conditions ----------------
    def reach_point(self, x: str):
        e = self.E.get(x, {})
        return tuple(e["place_point"]) if e.get("place_point") and not e.get("parent") else self.pos(x)

    def reach(self, rid: str, x: str) -> Tuple[bool, str]:
        r, st, p = self.resumes[rid], self.R[rid], self.reach_point(x)
        if not r.hands():
            return False, f"{rid} has no hand/gripper"
        arm = getattr(self, "_arm", None)
        if not st["mobile"] and arm is not None:          # SELECTED arm (team mode, issue F3): only that arm's reach counts
            sel = [(aid, b, a) for aid, b, a in st["arm_bases"] if aid == arm]
            if not sel:
                return False, f"{rid} has no arm {arm!r} (arms: {[aid for aid, _, _ in st['arm_bases']]})"
            aid, b, a = sel[0]
            d = _d3(b, p)
            return (d - a.reach_m <= 0.03, f"{x} is {d:.2f} m from arm {aid}'s base, its reach is {a.reach_m:.2f} m")
        if not st["mobile"] and getattr(self, "arm_policy", "nearest") == "selected" and len(st["arm_bases"]) > 1:
            return False, (f"{rid} has {len(st['arm_bases'])} arms: the step must name the arm "
                           f"({[aid for aid, _, _ in st['arm_bases']]}); the symbolic world does not pick one in team mode")
        if not st["mobile"]:
            self._arm_fallback = "F3: no arm named; nearest arm reach used (baseline behaviour)"
            best = min((_d3(b, p) - a.reach_m, aid) for aid, b, a in st["arm_bases"])
            return (best[0] <= 0.03, f"{x} is {best[0] + [a.reach_m for aid, b, a in st['arm_bases'] if aid == best[1]][0]:.2f} m from the nearest arm base "
                    f"({best[1]}), reach {max(a.reach_m for _, _, a in st['arm_bases']):.2f} m")
        h = _d2(st["pose"], p); reach = max(a.reach_m for a in r.hands()) + self.MOBILE_REACH_MARGIN
        zr = [a.z_range_m for a in r.hands() if a.z_range_m]
        if zr and not any(lo <= p[2] <= hi for lo, hi in zr):          # height first: moving the base cannot fix it
            return False, f"{x} is at height {p[2]:.2f} m, outside {rid}'s hand height range {zr[0][0]:.2f}-{zr[0][1]:.2f} m"
        if h > reach:
            return False, f"{x} is {h:.2f} m away horizontally, mobile reach {reach:.2f} m (navigate first)"
        return True, ""

    def sees(self, rid: str, x: str, rng: Optional[float] = None) -> bool:
        r = self.resumes[rid]
        rng = rng if rng is not None else r.perception_range()
        if rng <= 0:
            return False
        p = self.pos(x)
        if self.R[rid]["mobile"]:
            d = _d2(self.R[rid]["pose"], p)
            if self.connections and self._top_region(self.R[rid]["pose"]) != self._top_region(p) and self._top_region(p) is not None:
                return False                                   # walls between regions
        else:
            d = min(_d3(b, p) for _, b, _ in self.R[rid]["arm_bases"])
        return d <= rng

    def hands_used(self, rid: str) -> int:
        return sum(int(self.E[o]["attrs"].get("min_grippers", 1)) for o in self.facts.subjects("held_by", rid))

    def free_hand(self, rid: str, obj: Optional[str] = None) -> bool:
        need = int(self.E[obj]["attrs"].get("min_grippers", 1)) if obj in self.E else 1
        return len(self.resumes[rid].hands()) - self.hands_used(rid) >= need

    def empty(self, slot: str) -> bool:
        return not self.facts.subjects("inside", slot)

    def loose(self, obj: str) -> bool:
        sup = self.facts.obj(obj, "inside")
        return not (sup and self.E.get(sup, {}).get("type") == "slot")

    def near(self, rid: str, x: str) -> bool:
        if self.facts.holds(rid, "near", x):
            return True
        if rid in self.R and not self.R[rid]["mobile"]:
            return self.reach(rid, x)[0]
        return _d2(self.pos(rid), self.pos(x)) <= self.NEAR_M

    def supports(self, target: str, obj: Optional[str] = None):
        """Placement-surface verdict (crossbot.core.support) from the pack's semantics and the current world state."""
        def entity(x):
            e = self.E.get(x)
            if e is None:
                return None
            return {"type": e["type"], "attrs": e["attrs"], "place_point": e.get("place_point")}
        def resting_on(x):
            return self.facts.obj(x, "on") or self.facts.obj(x, "inside") or self.facts.obj(x, "held_by")
        return placement_verdict(obj, target, entity, resting_on, self.attrs_of(obj).get("mass_kg") if obj else None)

    def check(self, rid: str, cond, params: Dict[str, Any]) -> Tuple[bool, str]:
        pred, a, b = cond.bind(params, rid)
        tgt = b if a == rid else a                      # reach(self, x) / sees(self, x)
        if pred == "reach":
            ok, why = self.reach(rid, tgt); res = (ok, why)
        elif pred == "sees":
            ok = self.sees(rid, tgt); res = (ok, f"{tgt} not within {rid}'s camera range ({self.resumes[rid].perception_range():.1f} m)")
        elif pred == "free_hand":
            obj = next((params[k] for k in ("object",) if k in params), None)
            ok = self.free_hand(rid, obj); res = (ok, f"{rid} has no free hand(s) for {obj} (holding {self.facts.subjects('held_by', rid)})")
        elif pred == "empty":
            ok = self.empty(a); res = (ok, f"{a} is occupied by {self.facts.subjects('inside', a)}")
        elif pred == "loose":
            ok = self.loose(a); res = (ok, f"{a} is installed in {self.facts.obj(a, 'inside')}; use the extraction skill")
        elif pred == "near":
            ok = self.near(a, b) if a in self.R else _d2(self.pos(a), self.pos(b)) <= self.NEAR_M
            res = (ok, f"{a} is not near {b}")
        elif pred == "supports":                       # supports(target, object): a placement surface for object
            v = self.supports(a, b)
            res = (v.ok, v.reason)
        else:
            vals = a if isinstance(a, (list, tuple)) else [a]
            ok = all(self.facts.holds(v, pred, b if b is not None else "*") for v in vals)
            res = (ok, f"{pred}({a}, {b}) does not hold")
        ok = res[0] != cond.negated
        return ok, ("" if ok else ("not " if cond.negated else "") + res[1])

    # ---------------- observation ----------------
    def _enclosed_hidden(self, eid: str) -> bool:
        """Enclosed parts (attr enclosed) are invisible while their top-level unit is installed in a slot."""
        cur, seen = eid, 0
        enclosed = False
        while cur and seen < 10:
            e = self.E.get(cur, {})
            enclosed = enclosed or bool(e.get("attrs", {}).get("enclosed"))
            sup = self.facts.obj(cur, "inside") or self.facts.obj(cur, "on")
            if enclosed and e.get("parent") is None and sup and self.E.get(sup, {}).get("type") == "slot" and cur != eid:
                return True
            if enclosed and e.get("parent") is None and self.facts.obj(cur, "inside") and self.E.get(self.facts.obj(cur, "inside"), {}).get("type") == "slot" and self.E[cur]["type"] != "slot" and not e["attrs"].get("enclosed"):
                return True
            cur = e.get("parent") or (sup if enclosed else None)
            seen += 1
        return False

    def visible(self, rid: str, eid: str) -> bool:
        e = self.E[eid]
        if e["attrs"].get("enclosed"):
            if self._installed_root(eid):
                return False
            return self.sees(rid, eid, min(self.resumes[rid].perception_range() or 0, self.enclosed_range))
        return self.sees(rid, eid)

    def _installed_root(self, eid: str) -> bool:
        """True if eid is part of / inside a unit that is itself installed in a slot of a non-enclosed parent."""
        cur, n = eid, 0
        while cur and n < 12:
            e = self.E.get(cur, {})
            nxt = e.get("parent")
            if nxt is None:
                sup = self.facts.obj(cur, "inside")
                if sup is None:
                    return False
                if not self.E.get(sup, {}).get("attrs", {}).get("enclosed") and self.E.get(sup, {}).get("type") == "slot" and cur != eid:
                    return True
                nxt = sup
            cur, n = nxt, n + 1
        return False

    def observe(self, rid: str, delta: bool = True) -> Dict[str, Any]:
        """What rid's sensors report now. delta=True: only facts this robot has not reported before (the memory keeps
        history and functional predicates supersede), which keeps re-observation from flooding the memory."""
        vis = [k for k in self.E if k not in self.R and self.visible(rid, k)]
        ents = [dict(id=k, type=self.E[k]["type"], label=self.E[k]["label"], aliases=self.E[k]["aliases"],
                     attrs={kk: vv for kk, vv in self.E[k]["attrs"].items() if not isinstance(vv, (dict, list))}) for k in vis]
        ents += [dict(id=r, type="robot", label=r) for r in self.R]
        ents += [dict(id=k, type="place", label=v.label or k) for k, v in self.regions.items()]
        facts = []
        vs = set(vis)
        for s, p, o in self.facts.f:
            if s in vs:
                rng = self.ranges.get(p)
                if rng is not None and not self.sees(rid, s, min(rng, self.resumes[rid].perception_range())):
                    continue
                facts.append(dict(subject=s, predicate=p, obj=list(o) if isinstance(o, tuple) else o))
        x, y, yaw = self.R[rid]["pose"]
        facts.append(dict(subject=rid, predicate="located_in", obj=self.region_of((x, y)) or "unknown"))
        facts.append(dict(subject=rid, predicate="at_position", obj=[round(x, 3), round(y, 3), round(yaw, 1)]))
        for o in self.facts.subjects("held_by", rid):
            facts.append(dict(subject=o, predicate="held_by", obj=rid))
        n = self.facts.obj(rid, "near")
        if n:
            facts.append(dict(subject=rid, predicate="near", obj=n))
        if delta:
            seen = self._emitted.setdefault(rid, set())
            key = lambda f: (f["subject"], f["predicate"], json_key(f["obj"]))
            new = [f for f in facts if key(f) not in seen]
            seen.update(key(f) for f in new)
            facts = new
        return {"entities": ents, "facts": facts, "robot": rid, "t": self.t}

    # ---------------- rules ----------------
    def _match(self, conds, env, i=0):
        if i == len(conds):
            yield dict(env); return
        neg, p, a, b = conds[i]
        def val(x):
            return env.get(x, x) if x and x.startswith("?") else x
        A, B = val(a), val(b) if b is not None else "*"
        if neg:
            if not any(f[1] == p and (A.startswith("?") or f[0] == A) and (B == "*" or B.startswith("?") or f[2] == B) for f in self.facts.f):
                yield from self._match(conds, env, i + 1)
            return
        for s, pp, o in list(self.facts.f):
            if pp != p or (not A.startswith("?") and s != A) or (B != "*" and not str(B).startswith("?") and o != B):
                continue
            e2 = dict(env)
            if A.startswith("?"):
                e2[A] = s
            if isinstance(B, str) and B.startswith("?"):
                e2[B] = o
            yield from self._match(conds, e2, i + 1)

    def apply_rules(self) -> List[str]:
        fired = []
        for _ in range(10):
            changed = False
            for name, ifs, thens in self.rules:
                for env in list(self._match(ifs, {})):
                    for neg, p, a, b in thens:
                        A = env.get(a, a); B = env.get(b, b) if b is not None else "true"
                        if neg:
                            if self.facts.holds(A, p, B if b is not None else "*"):
                                self.facts.remove(A, p, B if b is not None else "*"); changed = True
                        elif not self.facts.holds(A, p, B):
                            self.facts.add(A, p, B); changed = True; fired.append(f"{name}: {p}({A}, {B})")
            if not changed:
                break
        return fired

    # ---------------- execution ----------------
    def attrs_of(self, eid):
        return self.E.get(eid, {}).get("attrs", {})

    def params_from_step(self, step: Dict[str, Any]) -> Tuple[Optional[str], Dict[str, Any]]:
        spec_name = self.catalog.canonical(step.get("action"))
        if spec_name is None:
            return None, {}
        spec = self.catalog.skills[spec_name]
        params = dict(step.get("args") or {})
        fp, tgt = spec.first_param(), step.get("target")
        if fp and tgt is not None and fp not in params:
            params[fp] = tgt
        elif tgt is not None and tgt not in params.values():
            # planner form: the step target names a later parameter, e.g. place target=<surface>, args={object: ...}
            missing = [k for k in spec.params if k not in params]
            if missing:
                params[missing[0]] = tgt
        return spec_name, params

    def _nearest_arm(self, rid: str, x: str) -> Optional[str]:
        st = self.R.get(rid) or {}
        if st.get("mobile", True) or not st.get("arm_bases") or x not in self.E:
            return None
        p = self.reach_point(x)
        return min((_d3(b, p) - a.reach_m, aid) for aid, b, a in st["arm_bases"])[1]

    def execute(self, rid: str, step: Dict[str, Any]) -> Dict[str, Any]:
        """Arm-aware wrapper (issue F3). step['arm'] (optional) names the arm of a fixed multi-arm robot: reach is checked
        from THAT arm's base, the arm that picked an object is the one holding it, and a place by another arm is refused
        (no passing in the air). arm_policy='nearest' (default, baseline runtime) keeps the old nearest-arm check for steps
        without an arm and labels it; arm_policy='selected' (team mode) refuses such steps."""
        arm = step.get("arm")
        arm = None if arm in (None, "", "null", "none", "None") else str(arm)
        st = self.R.get(rid) or {}
        fixed_multi = bool(st) and not st.get("mobile", True) and len(st.get("arm_bases") or []) > 1
        skill0, params0 = self.params_from_step(dict(step))
        obj = params0.get("object") if isinstance(params0.get("object"), str) else None
        holding = st.setdefault("held_arm", {}) if fixed_multi else {}
        if fixed_multi and skill0 == "place" and obj in holding and arm is not None and holding[obj] != arm:
            return {"success": False, "failure_reason": f"{obj} is held by arm {holding[obj]}; arm {arm} cannot place it (no passing in the air)",
                    "facts": [], "entities": [], "evidence": [], "skill": skill0, "params": params0, "arm": arm}
        self._arm, self._arm_fallback = (arm if fixed_multi else None), None
        try:
            out = self._execute(rid, step)
        finally:
            self._arm = None
        if fixed_multi:
            used = arm
            if used is None and skill0 in ("pick", "place", "press"):
                tgt = obj if skill0 == "pick" else (params0.get("target") or params0.get("device"))
                used = holding.get(obj) if (skill0 == "place" and obj in holding) else self._nearest_arm(rid, tgt)
            out["arm"] = used
            if out.get("success") and skill0 == "pick" and obj:
                holding[obj] = used
            if out.get("success") and skill0 == "place" and obj:
                holding.pop(obj, None)
            if self._arm_fallback:
                out.setdefault("fallbacks", []).append({"id": "F3", "where": "SymbolicWorld.reach", "why": self._arm_fallback})
        self._arm_fallback = None
        return out

    def _execute(self, rid: str, step: Dict[str, Any]) -> Dict[str, Any]:
        skill, params = self.params_from_step(step)
        out = {"success": False, "failure_reason": None, "facts": [], "entities": [], "evidence": [], "skill": skill, "params": params}
        if rid not in self.R:
            out["failure_reason"] = f"{rid} is not deployed in this environment ({self.undeployed.get(rid, 'unknown robot')})"; return out
        if skill is None:
            out["failure_reason"] = f"unknown skill {step.get('action')!r}"; return out
        spec = self.catalog.skills[skill]
        extra = sorted(k for k in params if k not in spec.params)
        if extra:                                     # e.g. an LLM adds "reason": ignored, reported, never a crash
            out["ignored_args"] = {k: params.pop(k) for k in extra}
            out["params"] = params
        missing = [k for k, t in spec.params.items() if k not in params]
        if missing:
            out["failure_reason"] = f"missing parameters {missing} for {spec.signature()}"; return out
        unknown = [v for k, v in params.items() if spec.params[k] in ("entity", "object", "door", "slot", "device", "robot") and v not in self.E
                   and not (skill == "navigate_to" and v in self.regions)]       # navigation executes region waypoints
        unknown += [v for k, v in params.items() if spec.params[k] == "entity_list" for v in (v if isinstance(v, list) else [v]) if v not in self.E and v not in self.regions]
        if unknown:
            out["failure_reason"] = f"unknown entities {unknown}"; return out
        r = self.resumes[rid]
        gaps = skill_gaps(r, skill, self.catalog, self.registry, params, self.attrs_of)
        key, impl, src = self.registry.resolve(r, skill)
        out["policy"] = {"key": key, "source": src, "backend": impl.backend if impl else None, "kind": impl.kind if impl else None,
                         "status": impl.status if impl else None}
        if gaps:
            out["failure_reason"] = "capability: " + "; ".join(gaps); return out
        for c in spec.pre:
            ok, why = self.check(rid, c, params)
            if not ok:
                out["failure_reason"] = f"precondition {c}: {why}"; return out
        t0 = self.t
        # motion skills
        if skill in ("navigate_to", "carry"):
            dest = params.get("target") or params.get("dest")
            pose = self.approach_pose(rid, dest)
            blocked = self.blocked_doors(rid, pose)
            if blocked:
                out["failure_reason"] = f"path to {dest} blocked by closed door(s) {blocked}"; return out
            _, dist = self.path(self.pos(rid), pose)
            self.R[rid]["pose"] = pose; self.t += dist / r.locomotion.nav_speed_mps
            self.facts.add(rid, "near", dest); self.facts.add(rid, "located_in", self.region_of(pose) or "unknown")
            out["distance_m"] = round(dist, 2)
        elif skill == "survey":
            targets = params["targets"] if isinstance(params["targets"], list) else [params["targets"]]
            seen, dist = set(), 0.0
            for tg in targets:
                wps = self.regions[tg].waypoints if tg in self.regions else [self.approach_pose(rid, tg)[:2]]
                for wp in wps:
                    pose = (wp[0], wp[1], self.R[rid]["pose"][2])
                    blocked = self.blocked_doors(rid, pose)
                    if blocked:
                        out["failure_reason"] = f"survey waypoint in {tg} blocked by closed door(s) {blocked}"; return out
                    dist += self.path(self.pos(rid), pose)[1]
                    self.R[rid]["pose"] = pose
                    for k in self.E:
                        if k not in self.R and self.visible(rid, k):
                            seen.add(k)
                self.facts.add(tg, "inspected_by", rid)
            for k in seen:
                self.facts.add(k, "inspected_by", rid)
            self.t += dist / r.locomotion.nav_speed_mps + 2.0 * len(seen) / 10
            self.facts.add(rid, "located_in", self.region_of(self.R[rid]["pose"]) or "unknown")
            out["distance_m"] = round(dist, 2); out["inspected"] = sorted(seen)
        # generic effects
        for c in spec.effects:
            if skill in ("navigate_to", "carry", "survey") and c.pred in ("near", "inspected_by", "held_by"):
                continue
            pred, a, b = c.bind(params, rid)
            if c.derived:
                continue
            vals = a if isinstance(a, list) else [a]
            for v in vals:
                if c.negated:
                    self.facts.remove(v, pred, b if b is not None else "*")
                else:
                    if pred == "on" and b in self.E and v in self.E:
                        self.E[v]["pos"] = self.reach_point(b)            # where it was put down
                        self.E[v]["parent"] = None
                        self.E[v]["approach"] = None                       # its authored approach pose no longer applies
                    self.facts.add(v, pred, b if b is not None else "true")
        fired = self.apply_rules()
        self.t += spec.nominal_s if skill not in ("navigate_to", "carry", "survey") else 0.0
        ob = self.observe(rid)
        eff = []
        for c in spec.effects:
            pred, a, b = c.bind(params, rid)
            if c.derived or c.negated:
                continue
            for v in (a if isinstance(a, list) else [a]):
                if self.facts.holds(v, pred, b if b is not None else "true"):
                    eff.append(dict(subject=v, predicate=pred, obj=b if b is not None else "true"))
        ob["facts"] = eff + [f for f in ob["facts"] if (f["subject"], f["predicate"], json_key(f["obj"])) not in {(e["subject"], e["predicate"], json_key(e["obj"])) for e in eff}]
        out.update(success=True, facts=ob["facts"], entities=ob["entities"], rules_fired=fired, sim_time_s=round(self.t - t0, 1),
                   evidence=[f"symbolic:{rid}:{skill}:{len(self.log)}"])
        self.log.append({"robot": rid, "skill": skill, "params": params, "t_start": round(t0, 1), "t_end": round(self.t, 1),
                         "policy": out["policy"], "distance_m": out.get("distance_m"), "rules_fired": fired})
        return out


class WorldBackend:
    """AgentCanvas/RobotAgent body backend over a SymbolicWorld (observe(robot) / execute(robot, step))."""
    def __init__(self, world: SymbolicWorld):
        self.world = world

    def observe(self, robot: str) -> Dict[str, Any]:
        return self.world.observe(robot)

    def execute(self, robot: str, step: Dict[str, Any]) -> Dict[str, Any]:
        return self.world.execute(robot, step)
