"""Catalog-to-fallback parameter-contract matrix (review of #53, audit concern 3, 2026-11-12).

For every robot fallback API and every skill it advertises (program templates plus explicitly unsupported skills), and for
every recipe step of an env pack that the robot's runtime could hand to its fallback, report what the fallback does with
the runtime's CATALOG params before anything is generated, planned or actuated:
  supported  - params normalize onto the API's names; a measured verifier exists given the listed adapter capabilities;
  declined   - unsupported skill / no equivalent input / missing, malformed or conflicting value (reason given).
Pure: no body, planner, model or network. tools/fallback/param_contract_matrix.py writes the committed evidence file.
"""
from __future__ import annotations
from types import SimpleNamespace
from typing import Any, Dict, List

from .api import ParamContractError
from .robots.g1 import G1API
from .robots.go2 import Go2API
from .robots.xarm import XArmCellAPI

APIS = {"xarm7_bimanual": XArmCellAPI, "g1": G1API, "go2": Go2API}
PREFER = {"fixed_manipulator": "xarm7_bimanual", "humanoid": "g1", "quadruped": "go2"}


def _capable_ctx():
    """A context that HAS every optional adapter capability, so the matrix separates the parameter contract from
    capability gaps (each row also lists the capability the skill needs)."""
    f = lambda *a, **k: None
    return SimpleNamespace(perceive=f, check_effect=f, observe_full=f, now=lambda: 0.0, robot=None)


def _bare_ctx():
    return SimpleNamespace(perceive=None, check_effect=None, robot=None)


def _api(cls, ctx):
    api = object.__new__(cls)
    api.ctx = ctx
    return api


def classify(cls, skill: str, params: Any) -> Dict[str, Any]:
    api = _api(cls, _capable_ctx())
    row: Dict[str, Any] = {"api": cls.__name__, "skill": skill, "params": params}
    if skill in cls.unsupported:
        return dict(row, outcome="declined", reason=cls.unsupported[skill])
    if skill not in cls.skills:
        return dict(row, outcome="declined", reason="no program template")
    try:
        norm = api.normalize_params(skill, params)
        why = api.verification_problem(skill, norm)
        if why:
            return dict(row, outcome="declined", reason=why)
        text = api.instruction(skill, norm)
    except ParamContractError as e:
        return dict(row, outcome="declined", reason=str(e))
    bare = _api(cls, _bare_ctx()).verification_problem(skill, norm)
    return dict(row, outcome="supported", normalized=norm, instruction=text, declined_if_adapter_lacks=bare)


def catalog_params(catalog, skill: str) -> List[str]:
    n = catalog.canonical(skill)
    return list(catalog.skills[n].params) if n else []


def placeholder(ptype: str, name: str):
    return [f"<{name}_1>"] if ptype == "entity_list" else f"<{name}>"


def catalog_matrix(catalog=None, pack: str = "coffee_lab") -> Dict[str, Any]:
    from crossbot.skills.catalog import load_catalog
    from crossbot.core.envpack import load_envpack
    from crossbot.tasks import handover as H
    cat = catalog or load_catalog()
    rows = []
    for robot, cls in APIS.items():
        for skill in sorted(set(cls.skills) | set(cls.unsupported)):
            spec = cat.skills.get(cat.canonical(skill) or "")
            params = {k: placeholder(t, k) for k, t in (spec.params.items() if spec else [])}
            rows.append(dict(classify(cls, skill, params), robot=robot, source="catalog"))
    p = load_envpack(pack)
    env = {"cup": "mug_1", "person": "guest_1", "table": "table_3"}    # task/handover params ($table bound from memory)
    steps = []
    for kind, k in (p.handovers or {}).items():
        robots = [PREFER[x] for x in (k.prefer or []) if x in PREFER]
        for i, st in enumerate(k.recipe or []):
            for robot in robots:
                steps.append((f"handover:{kind}[{i}]", robot, st.skill, st.params))
    def robots_for(prefer, skill):
        rs = [PREFER[x] for x in (prefer or []) if x in PREFER]
        sk = cat.canonical(skill) or skill
        return rs or [r for r, c in APIS.items() if sk in c.skills or sk in c.unsupported]
    for i, d in enumerate(p.duties or []):
        for robot in robots_for(d.prefer, d.skill):
            steps.append((f"duty[{i}]", robot, d.skill, d.params))
    for name, t in (p.tasks or {}).items():
        for st in t.steps:
            for robot in robots_for(st.prefer, st.skill):
                steps.append((f"task:{name}.{st.id}", robot, st.skill, st.params))
    for src, robot, skill, params in steps:
        sk = cat.canonical(skill) or skill
        rows.append(dict(classify(APIS[robot], sk, H.subst(dict(params or {}), env)), robot=robot, source=src, recipe_skill=skill))
    return {"schema": "crossbot.fallback.param_contract_matrix/v1", "pack": pack, "env": env, "rows": rows}
