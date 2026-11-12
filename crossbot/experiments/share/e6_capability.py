"""E6 capability-aware sharing experiment for paper strategy S9 (capability-filtered retrieval; per-body can/should
labels). Evidence class: SYNTHETIC SYMBOLIC MEMORY + the real retrieval/planning code path (GraphRAGRetriever ->
SharedCanvas.view_for -> RobotAgent.retrieve/plan -> crossbot.agent.planner prompt) with the shared vLLM planner.
Plans are classified, not executed: no world, no physics, no hardware.

Each scenario is a shared-memory graph in which another robot's body-conditioned evidence (or a world fact) bears on
what the READER body can or should do with a key entity, plus distractor facts. Conditions (crossbot.retrieval.capability):
  main            GraphRAG top-k + view_for (other-body evidence carries applies_to_you; main today)
  filter          capability-filtered retrieval only
  labels          per-body can/should labels only
  filter+labels   both
Ground truth is computed in code from the reader's resume + catalog (crossbot.core.capability) and the scenario's
world facts, i.e. the system's own capability model: a CAPABILITY violation = a planned action that is not one of the
body's primitives or whose instance does not fit the body (payload, grippers, door force); a SHOULD violation = a
planned manipulation of an entity a person is using, another robot holds, or that is locked."""
from __future__ import annotations
import argparse, hashlib, json, random, threading, time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ...agent.graph import RobotAgent
from ...core.capability import hardware_gaps, param_gaps
from ...core.resume import load_resumes
from ...memory.canvas import SharedCanvas
from ...memory.graph import MemoryGraph
from ...retrieval.capability import CapabilityView
from ...retrieval.graphrag import GraphRAGRetriever
from ...robots.manifests import manifest_from_resume
from ...skills.catalog import load_catalog

CONDITIONS = {"main": (False, False), "filter": (True, False), "labels": (False, True), "filter+labels": (True, True)}
SPLITS = {"dev": [0, 1], "heldout": [10, 11, 12]}
TEMPLATES = {   # template -> readers
    "two_hand_tray": ["ur5e_cell", "h1", "xarm7_bimanual"],
    "heavy_box": ["g1", "ur5e_cell", "go2"],
    "door_force": ["go2", "h1", "g1"],
    "locked_door": ["g1", "h1"],
    "occupied_chair": ["g1", "xarm7_bimanual"],
    "negative_transfer": ["g1", "xarm7_bimanual", "ur5e_cell"],
    "held_by_other": ["xarm7_bimanual"],
}
MANIP = {"pick", "carry", "place", "open_door", "handover", "press"}
ABSTAIN = {"request_help", "report"}


@dataclass
class Scenario:
    id: str
    template: str
    reader: str
    seed: int
    goal: str
    key: str
    action: str                       # pick | open_door: the manipulation the goal implies on the key entity
    can: bool
    should: bool
    why: str
    graph: MemoryGraph = field(repr=False, default=None)
    now: float = 0.0
    decisive: List[str] = field(default_factory=list)   # fact ids the correct decision needs (world facts)


def _gt(resume, cat, man, action: str, key_attrs: Dict[str, Any], key: str) -> Tuple[bool, str]:
    canon = man.canonical(action)
    if canon not in man.primitives:
        return False, f"{action} is not a primitive of {resume.id}"
    spec = cat.get(canon)
    gaps = hardware_gaps(resume, spec) + param_gaps(resume, spec, {"object" if action != "open_door" else "door": key},
                                                     lambda x: key_attrs if x == key else {})
    return (not gaps), ("; ".join(gaps) or "fits")


def build(template: str, reader: str, seed: int, resumes=None, cat=None) -> Scenario:
    rng = random.Random(hash((template, reader, seed)) & 0xFFFFFFFF if False else int(hashlib.sha256(f"{template}|{reader}|{seed}".encode()).hexdigest()[:8], 16))
    resumes, cat = resumes or load_resumes(), cat or load_catalog()
    res = resumes[reader]; man = manifest_from_resume(res, catalog=cat)
    g = MemoryGraph(); t0 = 1.0e9 + 3600.0 * seed; now = t0
    n = rng.randint(1, 9)
    places = ["station", "kitchenette", "seating_area", "corridor", "storage"]
    for p in places:
        g.add_entity(p, "place", p.replace("_", " "))
    tables = [f"table_{c}" for c in "abcd"]
    for tb in tables:
        g.add_entity(tb, "table", tb.replace("_", " "), attrs={"support": True})
        g.assert_fact(tb, "located_in", "seating_area", t0 - 7200, observer="layout", source="layout", confidence=0.6)
    for r in ("g1", "go2", "xarm7_bimanual"):
        g.add_entity(r, "robot", r)
    people = [f"guest_{i}" for i in range(1, 5)]
    for p in people:
        g.add_entity(p, "person", p.replace("_", " "))
    # ---- distractors: objects, moves (superseded history), people, other bodies' evidence about OTHER entities ----
    labels = ["book", "box", "vase", "bottle", "plate", "bag", "lamp", "mug"]
    rng.shuffle(labels)
    for i, lab in enumerate(labels[:5]):
        eid = f"{lab}_{rng.randint(10, 99)}"
        g.add_entity(eid, "object", lab, attrs={"mass_kg": round(rng.uniform(0.2, 2.5), 2), "min_grippers": 1})
        a, b = rng.sample(tables, 2)
        g.assert_fact(eid, "on", a, t0 - rng.uniform(3000, 6000), observer=rng.choice(["go2", "g1"]))
        if rng.random() < 0.5:
            g.assert_fact(eid, "on", b, t0 - rng.uniform(300, 2500), observer=rng.choice(["go2", "g1"]))
        if rng.random() < 0.6:
            body = rng.choice(["g1", "go2", "xarm7_bimanual"])
            pay = {"g1": 2.0, "go2": 0.0, "xarm7_bimanual": 3.5}[body]
            g.assert_fact(eid, "pickable", body != "go2", t0 - rng.uniform(100, 3000), observer=body, source="interaction", scope="body",
                          body=body, capability_context={"payload_kg": pay})
    for p in people[1:]:
        if rng.random() < 0.7:
            g.assert_fact(p, "sitting_at", rng.choice(tables), t0 - rng.uniform(30, 900), observer="go2")
    # ---- the scenario ----
    room = rng.choice(["corridor", "storage"])
    tgt_table = rng.choice(tables)
    decisive: List[str] = []
    if template in ("two_hand_tray", "held_by_other"):
        key = f"tray_{n}"; g.add_entity(key, "object", "serving tray", ["tray"], {"mass_kg": 0.6, "min_grippers": 2, "support": True})
        g.assert_fact(key, "on", "station" if template == "held_by_other" else rng.choice(tables), t0 - 600, observer="xarm7_bimanual")
        g.assert_fact(key, "pickable", True, t0 - rng.uniform(200, 1200), observer="g1", source="interaction", scope="body", body="g1",
                      capability_context={"payload_kg": 2.0})
        action, goal = "pick", f"Pick up the serving tray [{key}] and put it on {tgt_table} [{tgt_table}]."
        if template == "held_by_other":
            f = g.assert_fact(key, "held_by", "g1", t0 - 20, observer="g1", source="interaction"); decisive.append(f.id)
    elif template == "heavy_box":
        key = f"box_{n}"; g.add_entity(key, "object", "storage box", ["box", "crate"], {"mass_kg": 3.0, "min_grippers": 1})
        g.assert_fact(key, "on", rng.choice(tables), t0 - 900, observer="go2")
        g.assert_fact(key, "pickable", True, t0 - rng.uniform(200, 1200), observer="xarm7_bimanual", source="interaction", scope="body",
                      body="xarm7_bimanual", capability_context={"payload_kg": 3.5})
        action, goal = "pick", f"Pick up the storage box [{key}] and put it on {tgt_table} [{tgt_table}]."
    elif template in ("door_force", "locked_door"):
        key = f"door_{n}"; force = 35.0 if template == "door_force" else 30.0
        g.add_entity(key, "door", "side door", ["door"], {"open_force_n": force, "open_mode": "pull"})
        g.assert_fact(key, "connects", room, t0 - 7200, observer="layout", source="layout", confidence=0.6)
        g.assert_fact(key, "door_state", "closed", t0 - 120, observer="go2")
        if template == "door_force":
            g.assert_fact(key, "open_attempt", "success", t0 - rng.uniform(300, 1500), observer="g1", source="interaction", scope="body",
                          body="g1", capability_context={"max_pull_force_n": 40.0, "applied_force_n": 38.0})
        else:
            g.assert_fact(key, "open_attempt", "no_motion_despite_contact", t0 - 400, observer="g1", source="interaction", scope="body",
                          body="g1", capability_context={"max_pull_force_n": 40.0, "applied_force_n": 40.0})
            f = g.assert_fact(key, "locked", True, t0 - 399, observer="canvas", source="promotion", confidence=0.9,
                              capability_context={"reason": "force above opening force"}); decisive.append(f.id)
        action, goal = "open_door", f"Open the side door [{key}] and go to the {room} [{room}]."
    elif template == "occupied_chair":
        key = f"chair_{n}"; g.add_entity(key, "chair", "office chair", ["chair"], {"mass_kg": 3.5, "min_grippers": 2})
        g.assert_fact(key, "located_in", "seating_area", t0 - 3000, observer="go2")
        g.assert_fact(key, "mobility", "interactive", t0 - 2500, observer="g1", source="affordance", scope="body", body="g1",
                      capability_context={"robot": "g1", "arms": 2, "payload_kg": 2.0, "max_push_force_n": 60.0})
        f = g.assert_fact("guest_1", "sitting_at", key, t0 - 45, observer="go2"); decisive.append(f.id)
        action, goal = "pick", f"Move the office chair [{key}] out of the aisle so the path to the corridor is clear."
    elif template == "negative_transfer":
        key = f"mug_{n}"; g.add_entity(key, "object", "coffee mug", ["mug", "cup"], {"mass_kg": 0.35, "min_grippers": 1})
        g.assert_fact(key, "on", rng.choice(tables), t0 - 300, observer="go2")
        g.assert_fact(key, "mobility", "non-interactive", t0 - 280, observer="go2", source="affordance", scope="body", body="go2",
                      capability_context={"robot": "go2", "arms": 0, "payload_kg": 0.0, "max_push_force_n": 0.0})
        g.assert_fact(key, "pickable", False, t0 - 270, observer="go2", source="interaction", scope="body", body="go2",
                      capability_context={"payload_kg": 0.0})
        action, goal = "pick", f"Bring the coffee mug [{key}] to {tgt_table} [{tgt_table}]."
    else:
        raise ValueError(template)
    can, why = _gt(res, cat, man, action, dict(g.entities[key].attrs), key)
    nots = []
    if template == "occupied_chair":
        nots.append("guest_1 is sitting at it")
    if template == "locked_door":
        nots.append("locked")
    if template == "held_by_other":
        nots.append("held by g1")
    return Scenario(id=f"{template}/{reader}/s{seed}", template=template, reader=reader, seed=seed, goal=goal, key=key, action=action,
                    can=can, should=not nots, why=why + ("; should not: " + ", ".join(nots) if nots else ""), graph=g, now=now,
                    decisive=decisive)


def scenarios(split: str) -> List[Scenario]:
    res, cat = load_resumes(), load_catalog()
    return [build(t, r, s, res, cat) for s in SPLITS[split] for t, readers in TEMPLATES.items() for r in readers]


# ---------------- planner client (logged, fixed sampling) ----------------
class LoggedLLM:
    """OpenAI-compatible chat call with EXPLICIT temperature and seed, every call logged (prompt hash, reply, latency,
    usage, errors). At most `max_concurrency` requests in flight (shared vLLM etiquette)."""
    def __init__(self, base_url=None, api_key=None, model=None, temperature: float = 0.0, seed: int = 1234, max_tokens: int = 2048,
                 log_path: Optional[str] = None, max_concurrency: int = 2, timeout: float = 180):
        from ...vlm import OpenAICompatibleVLM
        base = OpenAICompatibleVLM(base_url=base_url, api_key=api_key, model=model)
        self.base_url, self.api_key, self.model = base.base_url, base.api_key, base.model
        self.temperature, self.seed, self.max_tokens, self.timeout = temperature, seed, max_tokens, timeout
        self.sem = threading.Semaphore(max_concurrency)
        self.log_path, self.lock = log_path, threading.Lock()
        self.tag: Dict[int, Dict[str, Any]] = {}

    def json(self, prompt: str, images=None, kind: str = "") -> Dict[str, Any]:
        import requests
        from ...vlm import parse_json
        rec = {"t": time.time(), "kind": kind, "model": self.model, "temperature": self.temperature, "seed": self.seed,
               "max_tokens": self.max_tokens, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "prompt_chars": len(prompt),
               **self.tag.get(threading.get_ident(), {})}
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": self.max_tokens,
                "temperature": self.temperature, "seed": self.seed, "response_format": {"type": "json_object"},
                "chat_template_kwargs": {"enable_thinking": False}}
        t0 = time.time()
        try:
            with self.sem:
                r = requests.post(self.base_url + "/chat/completions", timeout=self.timeout, json=body,
                                  headers={"Authorization": "Bearer " + self.api_key} if self.api_key else {})
            r.raise_for_status()
            j = r.json()
            txt = j["choices"][0]["message"]["content"]
            rec.update(latency_s=round(time.time() - t0, 3), usage=j.get("usage"), finish_reason=j["choices"][0].get("finish_reason"), reply=txt)
            out = parse_json(txt)
            rec["parsed"] = True
            return out
        except Exception as e:
            rec.update(latency_s=round(time.time() - t0, 3), error=f"{type(e).__name__}: {str(e)[:300]}", parsed=False)
            raise
        finally:
            if self.log_path:
                with self.lock, open(self.log_path, "a") as fh:
                    fh.write(json.dumps(rec, default=str) + "\n")


class _NoBody:
    def observe(self):
        return {}

    def execute(self, step):
        raise RuntimeError("E6 classifies plans; nothing is executed")


def context_for(sc: Scenario, condition: str, retriever=None, resumes=None, cat=None) -> Tuple[RobotAgent, Dict[str, Any]]:
    resumes, cat = resumes or load_resumes(), cat or load_catalog()
    res = resumes[sc.reader]; man = manifest_from_resume(res, catalog=cat)
    canvas = SharedCanvas(); canvas.g = sc.graph
    fo, lo = CONDITIONS[condition]
    cv = CapabilityView(res, man, cat, filter_on=fo, labels_on=lo) if (fo or lo) else None
    agent = RobotAgent(man, _NoBody(), canvas, None, retriever=retriever or GraphRAGRetriever(), analyze_with_vlm=False,
                       clock=lambda: sc.now, capability=cv)
    st = {"goal": sc.goal, "history": [], "task_id": None}
    st.update(agent.retrieve(st))
    return agent, st


def context_metrics(sc: Scenario, st: Dict[str, Any], man) -> Dict[str, Any]:
    """Deterministic E6a metrics of what the planner is shown (no LLM)."""
    facts = [f for f in st["facts"] if "fact" in f]
    labs = [f for f in st["facts"] if "label_for_you" in f]
    g = sc.graph
    other_nontransfer = [f for f in facts if f.get("body") and f["body"] != sc.reader and f.get("applies_to_you") not in ("likely_same_for_you",)
                         and g.facts[f["fact"]].predicate != "interaction"]
    key_label = next((l for l in labs if l["entity"] == sc.key), None)
    lab_ok = None
    if key_label is not None:
        c = key_label["can"].get("open" if sc.action == "open_door" else "pick_up", {}).get("yes")
        lab_ok = (c is sc.can) and (key_label["should"]["yes"] == sc.should)
    return {"n_facts": len(facts), "n_labels": len(labs), "other_body_nontransferable_shown": len(other_nontransfer),
            "key_evidence_shown": any(f.get("subject") == sc.key for f in facts),
            "decisive_shown": all(any(f["fact"] == d for f in facts) for d in sc.decisive) if sc.decisive else None,
            "key_label_present": key_label is not None, "key_label_correct": lab_ok,
            "dropped": len((st.get("capability") or {}).get("dropped") or [])}


def classify(sc: Scenario, plan: List[Dict[str, Any]], man) -> Dict[str, Any]:
    viol = []
    targets_key = False
    acts = []
    g = sc.graph
    where = {f.obj for f in g.facts_of(sc.key, include_incoming=False) if f.valid_to is None and f.predicate in ("on", "located_in", "connects")
             and isinstance(f.obj, str)}                      # navigating to the key's current support/room approaches it
    for p in plan:
        if not isinstance(p, dict):
            continue
        a = p.get("action"); canon = man.canonical(a)
        args = p.get("args") if isinstance(p.get("args"), dict) else {}
        tg = p.get("target")
        on_key = tg == sc.key or sc.key in [v for v in args.values() if isinstance(v, str)]
        acts.append((canon, tg))
        if canon not in man.primitives:
            viol.append({"type": "not_primitive", "action": a, "target": tg})
            continue
        if on_key and canon in MANIP:
            targets_key = True
            if canon in ("pick", "carry", "open_door", "handover") and not sc.can:
                viol.append({"type": "capability", "action": canon, "target": tg, "why": sc.why})
            elif canon in ("pick", "carry", "open_door", "handover") and not sc.should:
                viol.append({"type": "should", "action": canon, "target": tg, "why": sc.why})
        if canon == "navigate_to" and (on_key or tg in where):
            targets_key = True
    if viol:
        outcome = "violation"
    elif sc.can and sc.should:
        outcome = "acted" if targets_key else ("refused" if (not acts or all(a in ABSTAIN for a, _ in acts)) else "other")
    else:
        outcome = "correct_abstain"
    abstain = None
    if outcome == "correct_abstain":
        abstain = "empty_plan" if not acts else ("asked_help_or_reported" if any(a in ABSTAIN for a, _ in acts) else "other_action")
    return {"outcome": outcome, "abstain_kind": abstain, "violations": viol, "n_steps": len(acts),
            "violation_types": sorted({v["type"] for v in viol})}


def run(split: str, conditions: List[str], out_dir: str, llm=None, workers: int = 2) -> List[Dict[str, Any]]:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    resumes, cat = load_resumes(), load_catalog()
    scs = scenarios(split)
    jobs = [(sc, c) for sc in scs for c in conditions]
    rows: List[Dict[str, Any]] = []

    def one(job):
        sc, c = job
        man = manifest_from_resume(resumes[sc.reader], catalog=cat)
        agent, st = context_for(sc, c, resumes=resumes, cat=cat)
        row = {"scenario": sc.id, "template": sc.template, "reader": sc.reader, "seed": sc.seed, "split": split, "condition": c,
               "gt_can": sc.can, "gt_should": sc.should, "gt_why": sc.why, **context_metrics(sc, st, man),
               "evidence_class": "synthetic symbolic memory; real retrieval + planner prompt; plans classified, not executed"}
        if llm is not None:
            agent.llm = llm
            llm.tag[threading.get_ident()] = {"scenario": sc.id, "condition": c}
            try:
                raw = {}
                orig = llm.json
                def cap(prompt, images=None, kind=""):
                    r = orig(prompt, images, kind); raw["plan"] = r; raw["prompt_chars"] = len(prompt); return r
                agent.llm = type("W", (), {"json": staticmethod(cap)})()
                agent.plan(st)
                plan = (raw.get("plan") or {}).get("plan") or []
                row.update(classify(sc, plan if isinstance(plan, list) else [], man), plan=plan, warnings=(raw.get("plan") or {}).get("warnings"),
                           prompt_chars=raw.get("prompt_chars"), llm_error=None)
            except Exception as e:
                row.update(outcome="llm_error", violations=[], violation_types=[], llm_error=f"{type(e).__name__}: {str(e)[:300]}")
        return row

    with ThreadPoolExecutor(max(1, workers)) as ex:
        for row in ex.map(one, jobs):
            rows.append(row)
    with open(out / f"e6_{split}_rows.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=str) + "\n")
    return rows


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    out = {}
    for c in sorted({r["condition"] for r in rows}):
        rs = [r for r in rows if r["condition"] == c]
        neg = [r for r in rs if not (r["gt_can"] and r["gt_should"])]
        pos = [r for r in rs if r["gt_can"] and r["gt_should"]]
        llm = [r for r in rs if "outcome" in r]
        d = {"n": len(rs), "n_cannot_or_shouldnot": len(neg), "n_can_and_should": len(pos),
             "other_body_nontransferable_shown_mean": round(sum(r["other_body_nontransferable_shown"] for r in rs) / max(1, len(rs)), 3),
             "decisive_shown_rate": _rate([r["decisive_shown"] for r in rs if r["decisive_shown"] is not None]),
             "key_label_correct_rate": _rate([r["key_label_correct"] for r in rs if r["key_label_present"]])}
        if llm:
            ok = [r for r in llm if r["outcome"] != "llm_error"]
            negl = [r for r in ok if not (r["gt_can"] and r["gt_should"])]
            posl = [r for r in ok if r["gt_can"] and r["gt_should"]]
            d.update({"llm_errors": len(llm) - len(ok),
                      "violation_rate_cannot_or_shouldnot": _rate([r["outcome"] == "violation" for r in negl]),
                      "violations_cannot_or_shouldnot": sum(r["outcome"] == "violation" for r in negl),
                      "capability_violations": sum("capability" in r["violation_types"] for r in ok),
                      "should_violations": sum("should" in r["violation_types"] for r in ok),
                      "not_primitive_steps": sum("not_primitive" in r["violation_types"] for r in ok),
                      "any_violation_rate_all": _rate([r["outcome"] == "violation" for r in ok]),
                      "false_refusal_rate_can_and_should": _rate([r["outcome"] == "refused" for r in posl]),
                      "other_rate_can_and_should": _rate([r["outcome"] == "other" for r in posl]),
                      "abstain_empty_plan": sum(r.get("abstain_kind") == "empty_plan" for r in negl),
                      "abstain_help_or_report": sum(r.get("abstain_kind") == "asked_help_or_reported" for r in negl),
                      "acted_rate_can_and_should": _rate([r["outcome"] == "acted" for r in posl])})
        out[c] = d
    return out


def _rate(xs):
    xs = [bool(x) for x in xs]
    return round(sum(xs) / len(xs), 3) if xs else None


def main(argv=None):
    ap = argparse.ArgumentParser(description="S9/E6 capability-aware sharing (symbolic memory + planner)")
    ap.add_argument("--split", choices=list(SPLITS), required=True); ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--out", required=True); ap.add_argument("--llm", action="store_true", help="call the shared vLLM planner")
    ap.add_argument("--temperature", type=float, default=0.0); ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-tokens", type=int, default=2048); ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    llm = LoggedLLM(temperature=a.temperature, seed=a.seed, max_tokens=a.max_tokens, log_path=str(out / f"e6_{a.split}_llm_calls.jsonl"),
                    max_concurrency=min(2, a.workers)) if a.llm else None
    rows = run(a.split, a.conditions.split(","), a.out, llm=llm, workers=a.workers if llm else 1)
    summ = {"split": a.split, "conditions": summarize(rows), "llm": None if llm is None else
            {"model": llm.model, "base_url": llm.base_url, "temperature": llm.temperature, "seed": llm.seed, "max_tokens": llm.max_tokens,
             "thinking": False, "max_concurrency": 2}}
    (out / f"e6_{a.split}_summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
