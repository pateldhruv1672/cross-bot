"""Read-only filtered views of a MemoryGraph for decisions that ALLOW an action (issue #11 consumer integration).

filtered_view(g, flt, now) returns an in-process MemoryGraph (no store) holding only what `flt` (a MemoryFilter)
admits as evidence:
  * facts that pass flt.accepts_evidence (source allow / deny lists, robots, time window), and - when `now` is given -
    that were asserted at or before now (a fact stamped in the future is not evidence yet);
  * fused poses whose provenance passes: a layout pose (status 'layout' or observer 'layout') counts as source
    'layout'; every other pose came through ingest_observation (perception) or a perception merge. With a robots
    filter a pose is kept only when one of its observers is in it;
  * all entities and region outlines (identity and map annotations, not evidence about object state).
Fact objects are shared, not copied: closing a fact in the source graph closes it in the view. The view is read-only
by convention (it has no store); write through the source graph.

Rule used by the runtime and the agent: decisions that ALLOW an action (positive preconditions, success / effect
verification, retrieval for planning) read the filtered view; decisions that BLOCK one (negated preconditions such as
"not held_by(tray, *)", placement refusals) read the UNFILTERED graph, because absence of trusted evidence is not
evidence of absence. Supersession is trust-monotone (graph.may_supersede, used by MemoryGraph and Neo4jStore): an
untrusted fact never closes, extends or truncates a trusted one, so untrusted writes can neither add evidence to this
view nor remove trusted evidence from the blocking graph.
"""
from __future__ import annotations
from typing import Optional

from .filters import MemoryFilter
from .graph import MemoryGraph


def pose_source(est) -> str:
    obs = [str(o) for o in (getattr(est, "observers", None) or [])]
    if getattr(est, "status", None) == "layout" or "layout" in obs:
        return "layout"
    if any("privileged" in o or o == "isaac" for o in obs):
        return "privileged_sim"
    return "perception"


def filtered_view(g: MemoryGraph, flt: Optional[MemoryFilter], now: Optional[float] = None) -> MemoryGraph:
    if flt is None:
        return g
    v = MemoryGraph(None, getattr(g, "ns", "view"))
    v.entities = g.entities                       # identities, shared (read-only use)
    v.regions = g.regions                         # authored region outlines are allowed (map annotations)
    obj_ent = {fid for ids in g.by_object.values() for fid in ids}
    for f in sorted(g.facts.values(), key=lambda f: f.valid_from):
        if not flt.accepts_evidence(f):
            continue
        if now is not None and f.valid_from > now:
            continue
        v._index(f, f.id in obj_ent)
    for eid, est in g.poses.items():
        src = pose_source(est)
        if flt.sources is not None and src not in flt.sources:
            continue
        if src in flt.exclude_sources:
            continue
        if flt.robots is not None and not set(getattr(est, "observers", []) or []) & set(flt.robots):
            continue
        v.poses[eid] = est
    v.view_of = g
    v.view_filter = flt
    return v
