"""Environment packs: everything that changes when Cross-Bot moves to a new site (schema crossbot.env_pack/v1).

envs/<pack>/pack.yaml (or configs/envpacks/<pack>.yaml) declares
  scene        USD + build script (Isaac Sim), status
  maps         Nav2 occupancy map (map_server YAML) + semantic map
  priors       authored layout -> entities, positions, approach poses, regions, door connections. Always
               source='layout': priors are never written to memory as observations (perception-memory contract).
  scenario     hidden ground truth of a run (which unit is faulty, where people sit); only observation reveals it
  observation  which predicates sensors can read and from how far
  rules        declarative world rules (e.g. a unit's status becomes ok when a healthy part is installed)
  concepts     open-vocabulary concept list for SAM 3 perception
  registry     policy registry for this environment (configs/skills/registries/<pack>.yaml)
  deployment   where each robot starts (mobile) or is mounted (fixed); default_spawn for newly onboarded robots
  tasks        task library: goal templates -> parameterised skill steps, bindings resolved from memory, success
  handovers    kinds of work robots offer each other (crossbot.handover/v1): params schema, required skills,
               preconditions + freshness the recipient re-verifies, success atoms, default local recipe, follow-ons
  duties       standing self-initiated work (e.g. continuous exploration) taken up by capable robots
The core never branches on the pack name; two packs differ only in these files.
"""
from __future__ import annotations
import copy, json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

REPO = Path(__file__).resolve().parents[2]


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------- priors (crossbot.priors/v1) ----------------
class PriorEntity(_M):
    id: str
    type: str
    label: str = ""
    pos: Tuple[float, float, float]
    yaw_deg: float = 0.0
    approach: Optional[Tuple[float, float, float]] = None      # x, y, yaw_deg where a mobile robot stands to act on it
    place_point: Optional[Tuple[float, float, float]] = None   # where objects placed on it end up
    parent: Optional[str] = None                               # part_of: position follows the parent
    offset: Optional[Tuple[float, float, float]] = None        # position relative to the parent (when parent is set)
    region: Optional[str] = None
    aliases: List[str] = Field(default_factory=list)
    attrs: Dict[str, Any] = Field(default_factory=dict)


class Region(_M):
    rect: Tuple[float, float, float, float]                    # xmin, ymin, xmax, ymax (map frame)
    waypoints: List[Tuple[float, float]] = Field(default_factory=list)
    label: str = ""


class Connection(_M):
    a: str
    b: str
    via: str                                                   # door entity id


class Priors(_M):
    schema_: Literal["crossbot.priors/v1"] = Field(alias="schema")
    frame: str
    source: Literal["layout"] = "layout"
    entities: List[PriorEntity]
    facts: List[Tuple[str, str, Any]] = Field(default_factory=list)
    regions: Dict[str, Region] = Field(default_factory=dict)
    connections: List[Connection] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ids(self):
        ids = [e.id for e in self.entities]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise ValueError(f"duplicate prior entity ids {dup[:10]}")
        known = set(ids) | set(self.regions)
        bad = [e.parent for e in self.entities if e.parent and e.parent not in known]
        bad += [c.via for c in self.connections if c.via not in known] + [x for c in self.connections for x in (c.a, c.b) if x not in self.regions]
        if bad:
            raise ValueError(f"priors reference unknown ids {sorted(set(bad))[:10]}")
        return self

    def by_id(self) -> Dict[str, PriorEntity]:
        return {e.id: e for e in self.entities}


# ---------------- task library ----------------
class StepTemplate(_M):
    id: str
    skill: str
    params: Dict[str, Any] = Field(default_factory=dict)
    after: List[str] = Field(default_factory=list)
    prefer: List[str] = Field(default_factory=list)   # soft role hint: embodiment classes or robot ids (allocation bonus)


class Binding(_M):
    query: str                      # pred(?x, $param) or pred($param, ?x): resolved from SHARED MEMORY, not ground truth
    after: str                      # step after which memory must contain the answer


class TaskTemplate(_M):
    description: str
    params: Dict[str, Dict[str, Any]] = Field(default_factory=dict)   # name -> {type, default?, description?}
    bindings: Dict[str, Binding] = Field(default_factory=dict)
    steps: List[StepTemplate]
    success: List[str] = Field(default_factory=list)
    examples: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _graph(self):
        ids = [s.id for s in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate step ids")
        for s in self.steps:
            for a in s.after:
                if a not in ids:
                    raise ValueError(f"step {s.id} depends on unknown step {a}")
        for k, b in self.bindings.items():
            if b.after not in ids:
                raise ValueError(f"binding {k} waits for unknown step {b.after}")
        return self


class Rule(_M):
    name: str
    if_: List[str] = Field(alias="if")
    then: List[str]
    # optional: `trigger` = one of the `if` atoms that must become true IN THE SAME STEP for the rule to fire (an event, e.g. a
    # button press), so conditions made true later do not fire it; `note` = plain-language timing/meaning shown to planners.
    trigger: Optional[str] = None
    note: Optional[str] = None


class Deployment(_M):
    spawn: Optional[Union[str, Tuple[float, float, float]]] = None   # entity id or [x, y, yaw_deg] (mobile robots)
    mount: Optional[str] = None                                       # entity id whose pose carries the fixed base


# ---------------- task handover kinds (crossbot.handover/v1) ----------------
class HandoverParam(_M):
    type: Literal["entity", "string", "number", "list"] = "entity"
    default: Any = None
    description: str = ""
    # "accept": the robot that accepts the task binds this parameter from its own measurements (e.g. the station picks the cup
    # it measured); an offer need not name it and team-mode offers never fill the default. "offer" (default): the offerer names it.
    bound_at: Literal["offer", "accept"] = "offer"


class RecipeStep(_M):
    skill: str
    params: Dict[str, Any] = Field(default_factory=dict)


class Emit(_M):
    kind: str                                         # handover kind to offer (offer=True) or event kind to publish
    when: List[str] = Field(default_factory=list)     # atoms the PRODUCER verifies in shared memory before emitting
    params: Dict[str, Any] = Field(default_factory=dict)
    offer: bool = True                                # False: notification event only, nothing to claim


class HandoverKind(_M):
    """One kind of work a robot can offer to others. The recipient's runtime uses this to decide whether it can take
    the work (required_skills vs its resume), what it must re-verify before accepting (preconditions, freshness_s),
    what proves completion (success) and, optionally, a default local plan (recipe) its own agent may replace."""
    description: str
    params: Dict[str, HandoverParam] = Field(default_factory=dict)
    required_skills: List[str]
    preconditions: List[str] = Field(default_factory=list)
    success: List[str] = Field(default_factory=list)
    freshness_s: Dict[str, float] = Field(default_factory=dict)   # predicate -> max age of the supporting memory fact
    lease_s: float = 60.0
    recipe: List[RecipeStep] = Field(default_factory=list)
    emits: List[Emit] = Field(default_factory=list)
    on_stale: List[Emit] = Field(default_factory=list)           # recipient asks for fresh evidence instead of acting
    external: bool = False                                        # may be posted by a person/operator (a request)
    prefer: List[str] = Field(default_factory=list)              # role hint: preferred robots claim at once ...
    defer_s: float = 5.0                                          # ... others wait this long before claiming (each robot applies it itself)
    # formation kinds: a walk to `destination` needs the robot that claimed `partner_kind` (leader = me) near `at` (safety rule F1)
    departure_requires_partner: Optional[Dict[str, str]] = None


class Duty(_M):
    """Standing, self-initiated work a robot takes up when capable (e.g. continuous exploration). Not dispatched."""
    skill: str
    params: Dict[str, Any] = Field(default_factory=dict)
    every_s: float = 10.0
    prefer: List[str] = Field(default_factory=list)              # embodiment classes or robot ids


class EnvPack(_M):
    schema_: Literal["crossbot.env_pack/v1"] = Field(alias="schema")
    name: str
    version: str
    description: str
    scene: Dict[str, Any] = Field(default_factory=dict)
    maps: Dict[str, Any] = Field(default_factory=dict)
    priors: Dict[str, Any]
    scenario: Dict[str, Any] = Field(default_factory=dict)
    observation: Dict[str, Any] = Field(default_factory=dict)
    rules: List[Rule] = Field(default_factory=list)
    concepts: List[str] = Field(default_factory=list)
    registry: str
    deployment: Dict[str, Deployment] = Field(default_factory=dict)
    default_spawn: Optional[Union[str, Tuple[float, float, float]]] = None
    tasks: Dict[str, TaskTemplate]
    handovers: Dict[str, HandoverKind] = Field(default_factory=dict)   # decentralized task handover kinds
    duties: List[Duty] = Field(default_factory=list)                  # standing self-initiated robot work
    profiles: Dict[str, Any] = Field(default_factory=dict)            # named trial profiles (overrides applied by the loader)
    profile: Optional[str] = None                                     # the active profile, None = the pack as written
    root: Optional[str] = None

    # -- paths --
    def path(self, rel: str) -> Path:
        p = Path(rel)
        if p.is_absolute():
            return p
        cand = Path(self.root) / p
        return cand if cand.exists() or not (REPO / p).exists() else REPO / p

    def load_priors(self) -> Priors:
        return _priors(self)

    def scenario_facts(self, variant: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Hidden ground truth for a run: {'facts': [[s,p,o]...], 'attrs': {entity: {k: v}}}."""
        return _scenario(self, variant, overrides)

    def concept_vocabulary(self) -> List[str]:
        return list(self.concepts)


# ---------------- adapters ----------------
def _get(d: Dict[str, Any], key: Optional[str]):
    if key is None:
        return None
    cur: Any = d
    for k in key.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _xyz(v, z_default=0.0):
    if v is None:
        return None
    v = list(v)
    return (float(v[0]), float(v[1]), float(v[2]) if len(v) > 2 else float(z_default))


def _collections_adapter(pack: EnvPack, spec: Dict[str, Any]) -> Dict[str, Any]:
    """Declarative mapping of a pack's own semantic JSON into crossbot.priors/v1 (no pack-specific code)."""
    src = json.load(open(pack.path(spec["file"])))
    ents, facts, hidden = [], [], []
    def make(item: Dict[str, Any], c: Dict[str, Any], eid: str):
        z = _get(item, c.get("z")) if isinstance(c.get("z"), str) else c.get("z", 0.0)
        raw = _get(item, c.get("pos", "pos"))
        pos = _xyz(list(raw)[:2] if (c.get("planar") and raw is not None) else raw, z or 0.0)
        ap = _get(item, c["approach"]) if c.get("approach") else None
        pp = _get(item, c["place_point"]) if c.get("place_point") else None
        e = {"id": eid, "type": c["type"], "label": str(item.get("label") or eid.replace("_", " ")), "pos": pos,
             "yaw_deg": float(_get(item, c["yaw"]) or 0.0) if c.get("yaw") else 0.0,
             "approach": _xyz(ap) if ap is not None else None, "place_point": _xyz(pp, pos[2] if pos else 0.0) if pp is not None else None,
             "attrs": {**(c.get("attrs") or {}), **{k: _get(item, v) for k, v in (c.get("copy_attrs") or {}).items()}}}
        if c.get("z_offset_from"):
            e["attrs"]["top_height"] = _get(item, c["z_offset_from"])
        if c.get("place_z") is not None and e["place_point"] is None and pos is not None:
            e["place_point"] = (pos[0], pos[1], float(_get(item, c["place_z"]) if isinstance(c["place_z"], str) else c["place_z"]))
        for f in c.get("facts", []):                      # [pred, "@id" | field | literal, "@id" | field | literal]
            vals = [eid if x == "@id" else (_get(item, x) if isinstance(x, str) and _get(item, x) is not None else x) for x in f[1:]]
            (hidden if c.get("hidden") else facts).append([vals[0], f[0], vals[1]])
        return e
    for c in spec.get("collections", []):
        for item in src.get(c["key"], []) or []:
            if c.get("skip_if") and _get(item, c["skip_if"]):
                continue
            e = make(item, c, str(item[c.get("id", "id")]))
            if not c.get("hidden"):
                ents.append(e)
            else:
                ents.append({**e, "attrs": {**e["attrs"], "hidden_position": True}})
    for c in spec.get("singletons", []):
        item = _get(src, c["key"])
        if item is not None:
            ents.append(make(item, c, c["id"]))
    regions = {}
    for k, rect in (_get(src, spec["regions"]) if spec.get("regions") else {}).items():
        regions[k] = {"rect": tuple(rect), "waypoints": [((rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2)], "label": k.replace("_", " ")}
    ents += spec.get("extra_entities", [])
    facts += spec.get("extra_facts", [])
    return {"priors": {"schema": "crossbot.priors/v1", "frame": src.get("frame", "map"), "entities": ents, "facts": facts,
                       "regions": regions, "connections": spec.get("connections", [])}, "hidden_facts": hidden}


@lru_cache(maxsize=16)
def _priors_cached(root: str, name: str, spec_json: str) -> Tuple[Priors, Tuple]:
    pack = load_envpack(name)
    spec = json.loads(spec_json)
    if spec.get("format") == "crossbot.priors/v1":
        d = json.load(open(pack.path(spec["file"])))
        return Priors.model_validate(d), ()
    if spec.get("format") == "semantic_collections":
        out = _collections_adapter(pack, spec)
        return Priors.model_validate(out["priors"]), tuple(tuple(f) for f in out["hidden_facts"])
    raise ValueError(f"pack {name}: unknown priors.format {spec.get('format')!r}")


def _priors(pack: EnvPack) -> Priors:
    return _priors_cached(pack.root, pack.name, json.dumps(pack.priors, sort_keys=True))[0]


def _scenario(pack: EnvPack, variant: Optional[str], overrides: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    hidden = list(_priors_cached(pack.root, pack.name, json.dumps(pack.priors, sort_keys=True))[1])
    sc: Dict[str, Any] = {"facts": [list(f) for f in hidden], "attrs": {}}
    spec = pack.scenario or {}
    data = {}
    if spec.get("file"):
        data = yaml.safe_load(open(pack.path(spec["file"]))) or {}
    v = variant or data.get("default")
    chosen = (data.get("variants") or {}).get(v, {}) if v else {}
    if v and v not in (data.get("variants") or {}):
        raise ValueError(f"pack {pack.name}: unknown scenario variant {v!r}; have {sorted(data.get('variants') or {})}")
    for part in (data.get("common") or {}, chosen, overrides or {}):
        sc["facts"] += [list(f) for f in part.get("facts", [])]
        for k, a in (part.get("attrs") or {}).items():
            sc["attrs"].setdefault(k, {}).update(a)
    sc["variant"] = v
    return sc


def _find_pack_file(name_or_path: str) -> Path:
    p = Path(name_or_path)
    if p.suffix in (".yaml", ".yml"):
        return p if p.is_absolute() else REPO / p
    for cand in (REPO / "envs" / name_or_path / "pack.yaml", REPO / "configs" / "envpacks" / f"{name_or_path}.yaml"):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"no environment pack {name_or_path!r} (looked in envs/<pack>/pack.yaml and configs/envpacks/<pack>.yaml)")


def apply_profile(raw: Dict[str, Any], profile: Optional[str]) -> Dict[str, Any]:
    """A trial profile is DATA in the pack (profiles.<name>): it may replace or remove declared rules by name, override
    fields of handover kinds (success, preconditions, ...) and remove handover kinds that are not active in that trial
    (remove_handovers: no robot can offer, list or claim them). Nothing else changes (strict live mode, skills, safety).
    An unknown profile, or a removal of an unknown kind, fails closed."""
    if not profile:
        return raw
    prof = (raw.get("profiles") or {}).get(profile)
    if prof is None:
        raise ValueError(f"environment pack {raw.get('name')!r} has no profile {profile!r} (profiles: {sorted(raw.get('profiles') or {})})")
    out = dict(raw)
    rules = [r for r in (raw.get("rules") or []) if r.get("name") not in set(prof.get("remove_rules") or [])]
    for r in prof.get("rules") or []:
        rules = [x for x in rules if x.get("name") != r.get("name")] + [r]
    out["rules"] = rules
    hk = {k: dict(v) for k, v in (raw.get("handovers") or {}).items()}
    for kind in prof.get("remove_handovers") or []:
        if kind not in hk:
            raise ValueError(f"profile {profile!r} removes unknown handover kind {kind!r}")
        if kind in (prof.get("handovers") or {}):
            raise ValueError(f"profile {profile!r} both overrides and removes handover kind {kind!r}")
        del hk[kind]
    for kind, over in (prof.get("handovers") or {}).items():
        if kind not in hk:
            raise ValueError(f"profile {profile!r} overrides unknown handover kind {kind!r}")
        hk[kind].update(over)
    out["handovers"] = hk
    out["profile"] = profile
    return out


@lru_cache(maxsize=16)
def _load(path: str, profile: Optional[str] = None) -> EnvPack:
    raw = yaml.safe_load(open(path))
    raw["root"] = raw.get("root") and str((Path(path).parent / raw["root"]).resolve()) or str(Path(path).parent)
    return EnvPack.model_validate(apply_profile(raw, profile))


def load_envpack(name_or_path: str, profile: Optional[str] = None) -> EnvPack:
    """profile: explicit name, else CROSSBOT_TRIAL_PROFILE (set by the team launcher for every robot process), else none."""
    import os
    prof = profile if profile is not None else (os.environ.get("CROSSBOT_TRIAL_PROFILE") or None)
    return _load(str(_find_pack_file(name_or_path)), prof)


def list_envpacks() -> List[str]:
    out = [p.parent.name for p in (REPO / "envs").glob("*/pack.yaml")]
    out += [p.stem for p in (REPO / "configs" / "envpacks").glob("*.yaml")] if (REPO / "configs" / "envpacks").exists() else []
    return sorted(set(out))
