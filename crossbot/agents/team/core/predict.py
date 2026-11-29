"""Post-proposal prediction check (Dhruv 2026-11-26 01:28: observe -> the planner DECIDES -> check the chosen step -> execute ->
re-observe and compare). It runs AFTER the planner has chosen one step and never ranks, enumerates or picks steps.

check_step: for the ONE chosen step, (a) preconditions that shared memory can decide (memory contradicts one -> fail with the
reason, the planner sees it next turn); (b) the predicted outcome = the skill's declared catalog effects plus the environment
pack's DECLARED world rules chained to a fixpoint (trigger-aware), and for rules the step touches but cannot complete, what is
still missing; (c) the planner's own `expect` atoms that the declared rules say will NOT happen -> fail with the reason.
Derived physics (reach, free_hand, supports, ...) and relations this robot never records (near for a station) are left to the
body and safety agents. compare: after execution and re-observation, which predicted atoms memory now holds / does not hold.
Later this check can be replaced by a light WAM or a simulator lookahead with the same interface."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

Atom = Tuple[str, str, Any]           # (predicate, subject, object or None)



def parse(text: str) -> Tuple[bool, str, str, Optional[str]]:
    from ....tasks.handover import parse_atom
    neg, p, a, b = parse_atom(text)
    return bool(neg), p, a, (None if b is None else b)


def current_atoms(g) -> Set[Atom]:
    out = set()
    for f in list(g.facts.values()):
        if f.valid_to is None and getattr(f, "scope", "world") == "world":
            o = f.obj
            o = tuple(o) if isinstance(o, list) else o
            try:
                hash(o)
            except TypeError:
                o = str(o)
            out.add((f.predicate, f.subject, o))
    return out


def holds(atoms: Set[Atom], p: str, a: Optional[str], b: Any) -> bool:
    for (q, s, o) in atoms:
        if q != p:
            continue
        if a not in (None, "*") and s != a:
            continue
        if b not in (None, "*") and str(o) != str(b):
            continue
        return True
    return False


def chain_rules(atoms: Set[Atom], rules, new: Optional[Set[Atom]] = None) -> List[Tuple[str, Atom]]:
    """Forward-chain the declared rules (if all conditions hold then add the results) to a fixpoint. ?vars bind by matching.
    A rule with a `trigger` fires only when its trigger atom is among the atoms made true in this step (`new`)."""
    fired: List[Tuple[str, Atom]] = []
    new = set(new or set())
    changed = True
    while changed:
        changed = False
        for r in rules or []:
            conds = [parse(c) for c in (getattr(r, "if_", None) or [])]
            thens = [parse(c) for c in (getattr(r, "then", None) or [])]
            trig = getattr(r, "trigger", None)
            tr = parse(trig) if trig else None
            for env in match_all(atoms, conds, {}):
                if tr is not None:
                    ta = (tr[1], env.get(tr[2], tr[2]), env.get(tr[3], tr[3]) if tr[3] is not None else None)
                    if not any(fmt(x) == fmt(ta) for x in new):
                        continue
                for neg, p, a, b in thens:
                    if neg:
                        continue
                    at = (p, env.get(a, a), env.get(b, b) if b is not None else None)
                    if at not in atoms:
                        atoms.add(at); new.add(at); fired.append((getattr(r, "name", None), at)); changed = True
    return fired


def match_all(atoms: Set[Atom], conds, env: Dict[str, Any]):
    if not conds:
        yield dict(env); return
    neg, p, a, b = conds[0]
    a_ = env.get(a, a); b_ = env.get(b, b) if b is not None else None
    if neg:
        if not holds(atoms, p, None if str(a_).startswith("?") else a_, None if (b_ is None or str(b_).startswith("?")) else b_):
            yield from match_all(atoms, conds[1:], env)
        return
    for (q, s, o) in list(atoms):
        if q != p:
            continue
        e2 = dict(env)
        if str(a_).startswith("?"):
            e2[a_] = s
        elif a_ not in ("*", s):
            continue
        if b_ is not None:
            if str(b_).startswith("?"):
                e2[b_] = o
            elif b_ != "*" and str(b_) != str(o):
                continue
        yield from match_all(atoms, conds[1:], e2)


def missing_for(atoms: Set[Atom], rule, touched: Atom) -> Optional[List[str]]:
    """If `touched` matches one of the rule's conditions, the rule's other conditions that do not hold (None if not related)."""
    conds = [parse(c) for c in (getattr(rule, "if_", None) or [])]
    for i, (neg, p, a, b) in enumerate(conds):
        if neg or p != touched[0]:
            continue
        env = {}
        if str(a).startswith("?"):
            env[a] = touched[1]
        elif a != touched[1]:
            continue
        if b is not None:
            if str(b).startswith("?"):
                env[b] = touched[2]
            elif str(b) != str(touched[2]):
                continue
        rest = conds[:i] + conds[i + 1:]
        miss = []
        for (n2, p2, a2, b2) in rest:
            a3, b3 = env.get(a2, a2), env.get(b2, b2) if b2 is not None else None
            ok = any(True for _ in match_all(atoms, [(n2, p2, a3, b3)], dict(env)))
            if not ok:
                miss.append(("not " if n2 else "") + f"{p2}({a3}" + (f", {b3})" if b3 is not None else ")"))
        return miss
    return None


def fmt(at: Atom) -> str:
    return f"{at[0]}({at[1]}" + (f", {at[2]})" if at[2] is not None else ")")




def _cond(c):
    from ....skills.catalog import Cond
    return c if isinstance(c, Cond) else Cond.parse(str(c))


def _recorded_preds(robot_caps, catalog, rules, atoms) -> Set[str]:
    out = {a[0] for a in atoms}
    for sk in robot_caps or []:
        try:
            out |= {_cond(c).pred for c in catalog.get(sk).effects}
        except Exception:
            pass
    for r in rules or []:
        out |= {parse(x)[1] for x in (getattr(r, "then", None) or [])}
    return out


def _expect_atoms(expect) -> List[str]:
    if not expect:
        return []
    xs = expect if isinstance(expect, list) else str(expect).replace("\n", ";").split(";")
    return [str(x).strip() for x in xs if str(x).strip() and "(" in str(x)]


def check_step(robot: str, caps, step: Dict[str, Any], catalog, g, rules) -> Dict[str, Any]:
    """Check ONE planner-chosen step against memory and the declared rules. Returns {ok, reasons, prediction}."""
    sk, params = step.get("skill"), dict(step.get("params") or {})
    try:
        spec = catalog.get(sk)
    except Exception:
        return {"ok": True, "reasons": [], "prediction": None, "note": f"no catalog entry for {sk!r}: not checked"}
    atoms = current_atoms(g)
    recorded = _recorded_preds(caps, catalog, rules, atoms)
    reasons, runtime = [], []
    for c in spec.pre:
        c = _cond(c)
        p, a, b = c.bind(params, robot)
        txt = ("not " if c.negated else "") + f"{p}({a}" + (f", {b})" if b else ")")
        if c.derived or (not c.negated and p not in recorded):
            runtime.append(txt); continue
        if holds(atoms, p, a, b) == c.negated:
            reasons.append(f"memory contradicts the precondition {txt} of {sk}")
    after, eff = set(atoms), []
    for c in spec.effects:
        c = _cond(c)
        p, a, b = c.bind(params, robot)
        if not c.negated:
            after.add((p, a, b)); eff.append((p, a, b))
    fired = chain_rules(after, rules, set(eff))
    not_fired = []
    for at in eff:
        for r in rules or []:
            if any(at == x for _, x in fired):
                continue
            miss = missing_for(after, r, at)
            if miss:
                not_fired.append({"rule": getattr(r, "name", None), "needs": miss, "note": getattr(r, "note", None)})
    producible = {e[0] for e in eff} | {parse(x)[1] for r in (rules or []) for x in (getattr(r, "then", None) or [])}
    exp_check = []
    for ea in _expect_atoms(step.get("expect")):
        try:
            neg, p, a, b = parse(ea)
        except Exception:
            exp_check.append({"expect": ea, "status": "unparsable"}); continue
        if neg:
            continue
        arms = {str(step.get("arm") or "")} | {"left", "right"} if step.get("arm") else set()
        a, b = (robot if x in arms and x else x for x in (a, b))     # 'held_by(mug_1, left)' -> the robot id the catalog records
        ok = holds(after, p, a, b)
        status = "predicted" if ok else ("contradicted" if p in producible else "not covered by declared effects/rules")
        exp_check.append({"expect": ea, "status": status})
        if status == "contradicted":
            why = next((f"rule {nf['rule']} does not fire (still needs {', '.join(nf['needs'])})" + (f"; {nf['note']}" if nf.get("note") else "")
                        for nf in not_fired), "the declared effects and rules do not produce it")
            reasons.append(f"you expect {ea} after {sk}, but {why}")
    pred = {"skill": sk, "params": params, "arm": step.get("arm"), "effects": [fmt(x) for x in eff],
            "rules_fired": [{"rule": n, "adds": fmt(a)} for n, a in fired], "rules_not_fired": not_fired,
            "predicted_atoms": [fmt(x) for x in eff] + [fmt(a) for _, a in fired], "runtime_checks": runtime, "expect_check": exp_check}
    return {"ok": not reasons, "reasons": reasons, "prediction": pred}


def compare(prediction: Dict[str, Any], g) -> Dict[str, Any]:
    """After execution + re-observation: which predicted atoms memory holds now."""
    atoms = current_atoms(g)
    held, missing = [], []
    for s in (prediction or {}).get("predicted_atoms") or []:
        neg, p, a, b = parse(s)
        (held if holds(atoms, p, a, b) else missing).append(s)
    return {"held": held, "not_observed": missing, "match": not missing}



# ---------------- recovery policy (Dhruv 2026-11-26 03:41): classify an executed step's outcome, observe before repeating ----------------
OBSERVATION_PREDS = {"inspected_by", "observed_at", "reported", "inspected"}


def _entities_in(params: Dict[str, Any], known: Set[str]) -> List[str]:
    out = []
    for v in (params or {}).values():
        for x in (v if isinstance(v, list) else [v]):
            if isinstance(x, str) and x in known and x not in out:
                out.append(x)
    return out


def side_effecting(catalog, skill: str) -> bool:
    """A skill changes the world (beyond looking or moving itself) when a declared effect is not an observation or 'near'."""
    try:
        spec = catalog.get(skill)
    except Exception:
        return False
    return any(_cond(c).pred not in OBSERVATION_PREDS | {"near"} for c in spec.effects if not _cond(c).negated)


def body_card(resume) -> Dict[str, Any]:
    """The robot's body from its resume, for the predictor prompt (e2ediag_8: the model said the bimanual station had no
    manipulator). Only what the resume declares: description, arms (reach, end effector, mount), mobility, cameras."""
    if resume is None:
        return {}
    out: Dict[str, Any] = {}
    try:
        desc = getattr(getattr(resume, "identity", None), "description", None)
        if desc:
            out["description"] = str(desc)[:300]
        man = getattr(resume, "manipulation", None)
        arms = list(getattr(man, "arms", None) or [])
        out["arms"] = [{"id": a.id, "dof": a.dof, "reach_m": a.reach_m, "end_effector": getattr(a.end_effector, "type", None),
                        "mount_xyz": list(a.mount_xyz)} for a in arms]
        out["has_manipulator"] = bool(arms)
        out["moves_its_base"] = getattr(resume, "locomotion", None) is not None
        out["cameras"] = [{"id": s.id, "model": s.model, "range_m": s.perception_range_m} for s in (getattr(resume, "sensors", None) or [])
                          if "camera" in str(getattr(s, "kind", "")).lower() or "rgbd" in str(getattr(s, "kind", "")).lower()][:4]
    except Exception as ex:
        out["body_card_error"] = f"{type(ex).__name__}: {str(ex)[:100]}"
    return out


def fresh_facts(g, entities: Iterable[str], since: float) -> List[str]:
    """Current facts about these entities (as subject or object) that entered memory after `since`, as text."""
    ents = set(entities)
    out = []
    for f in list(g.facts.values()):
        if f.valid_to is None and getattr(f, "scope", "world") == "world" and float(f.valid_from) > since \
                and (f.subject in ents or (isinstance(f.obj, str) and f.obj in ents)):
            out.append(f"{f.predicate}({f.subject}, {f.obj}) [{f.source}]")
    return out


def _gap(result: Dict[str, Any]) -> str:
    """The executor's own measurement gap: measured fields reported as null and its short notes."""
    m = (result or {}).get("measured") or {}
    if not isinstance(m, dict):
        return ""
    nulls = [k for k, v in m.items() if v is None and not str(k).startswith("truth_")][:4]
    notes = [f"{k}: {v}" for k, v in m.items() if isinstance(v, str) and len(v) <= 160 and not str(k).startswith("truth_")][:2]
    return "; ".join(([("not measured: " + ", ".join(nulls))] if nulls else []) + notes)


def classify(prediction: Dict[str, Any], executed_ok: bool, result: Dict[str, Any], g, since: float) -> Dict[str, Any]:
    """action_failed: the executor reported failure. contradicted: a fresh observation (after the step started) says otherwise.
    unverified: the step ran but no fresh observation shows the predicted effect (not observed / not observable from the views
    used). verified: every predicted atom holds in memory."""
    atoms = current_atoms(g)
    expected = list((prediction or {}).get("predicted_atoms") or [])
    missing, contradicted = [], []
    for s in expected:
        neg, p, a, b = parse(s)
        if holds(atoms, p, a, b):
            continue
        missing.append(s)
        clash = [f for f in list(g.facts.values()) if f.valid_to is None and f.predicate == p and f.subject == a
                 and float(f.valid_from) > since and str(f.obj) != str(b)]
        retracted = [f for f in list(g.facts.values()) if f.predicate == p and f.subject == a and str(f.obj) == str(b)
                     and f.valid_to is not None and float(f.valid_to) > since]
        if clash or retracted:
            contradicted.append({"atom": s, "observed": [f"{f.predicate}({f.subject}, {f.obj}) [{f.source}]" for f in clash][:2]
                                 + [f"{f.predicate}({f.subject}, {f.obj}) ended [{f.source}]" for f in retracted][:1]})
    known = {e for e in getattr(g, "entities", {})}
    affected = []
    for s in missing:
        _, p, a, b = parse(s)
        affected += [x for x in (a, b) if isinstance(x, str) and x in known and x not in affected]
    if not executed_ok:
        cls = "action_failed"
        ev = str((result or {}).get("failure_reason") or "executor reported failure")[:200]
    elif contradicted:
        cls = "contradicted"
        ev = "; ".join(f"expected {c['atom']}, observed {', '.join(c['observed']) or 'it ended'}" for c in contradicted)[:240]
    elif missing:
        cls = "unverified"
        gap = _gap(result)
        ev = ("no fresh observation of " + ", ".join(affected or ["the affected entities"]) + " shows " + "; ".join(missing)
              + (f" ({gap})" if gap else ""))[:260]
    else:
        cls, ev = "verified", "all predicted effects hold in memory"
    return {"class": cls, "expected": expected, "missing": missing, "affected": affected,
            "observed": fresh_facts(g, affected, since)[:6], "evidence": ev}



# ======================================================================================================================
# Model-based outcome prediction (Dhruv 2026-11-27 20:18: "Predict, Then Coordinate" without rule-based checking).
# Order stays: observe -> shared memory -> the planner chooses ONE step -> THIS check evaluates that step -> safety -> execute ->
# re-observe and compare. The predictor never lists, ranks or proposes options. check_step above (declared-rule chaining) is
# kept only as the RQ2 baseline (--predictor rules-baseline).
# ======================================================================================================================
import base64 as _b64
import json as _json
import math as _math
import os as _os
import re as _re
import time as _time
import urllib.request as _ur
from pathlib import Path as _Path

ATOM_RE = _re.compile(r"^\s*(not\s+)?[A-Za-z_][A-Za-z0-9_]*\(\s*[^(),]+(\s*,\s*[^(),]+)?\s*\)\s*$")


def _vllm_key() -> str:
    f = _Path(_os.path.expanduser("~/.config/crossbot/vllm.env"))
    for line in (f.read_text().splitlines() if f.exists() else []):
        k, _, v = line.partition("=")
        if "KEY" in k.upper() and v.strip():
            return v.strip().strip('"')
    return _os.environ.get("CROSSBOT_VLLM_KEY", "")


def _latest_frame(state: Dict[str, Any], robot: str) -> Optional[str]:
    """The robot's own most recent camera image: evidence files of its latest executed results (newest first)."""
    paths = []
    res = state.get("result") or {}
    paths += list(res.get("evidence") or [])
    for h in reversed(list(state.get("history") or [])[-6:]):
        paths += list(h.get("evidence") or [])
    for p in paths:
        p = str(p)
        if p.lower().endswith((".jpg", ".jpeg", ".png")) and _Path(p).exists():
            return p
    return None


def _img_part(path: str) -> Dict[str, Any]:
    data = _Path(path).read_bytes()
    try:
        import cv2, numpy as _np
        im = cv2.imdecode(_np.frombuffer(data, _np.uint8), cv2.IMREAD_COLOR)
        if im is not None and im.shape[1] > 640:
            s = 640.0 / im.shape[1]
            im = cv2.resize(im, (640, int(im.shape[0] * s)))
            ok, buf = cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok:
                data = buf.tobytes()
    except Exception:
        pass
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _b64.b64encode(data).decode()}}


def memory_text(g, robot: str, ents: List[str], now: float, limit: int = 60) -> str:
    """Current facts with provenance and age, the step's entities and this robot first, newest first."""
    rows = []
    for f in list(g.facts.values()):
        if f.valid_to is not None or getattr(f, "scope", "world") != "world":
            continue
        rel = (f.subject in ents or f.subject == robot or (isinstance(f.obj, str) and f.obj in ents))
        rows.append((0 if rel else 1, -float(f.valid_from), f))
    rows.sort(key=lambda r: (r[0], r[1]))
    out = []
    for _, _, f in rows[:limit]:
        std = getattr(f, "position_std", None)
        out.append(f"{f.predicate}({f.subject}, {f.obj})  age {now - float(f.valid_from):.0f} s, source {f.source}"
                   + (f", by {f.observer}" if getattr(f, "observer", None) else "") + (f", std {float(std):.2f} m" if std else ""))
    return "\n".join(out) or "(empty)"


def fact_sigma(f) -> Optional[float]:
    """The publisher's sigma of a pose fact: its position_std attribute, else the 'position_std:<m>' evidence that the team body
    writes (world.BodyAdapter.ingest); None when neither exists or the value is not finite."""
    s = getattr(f, "position_std", None)
    if s is None:
        for e in (getattr(f, "evidence", None) or []):
            if str(e).startswith("position_std:"):
                v = str(e).split(":", 1)[1]
                if v.strip() == "unknown":          # the executor published no sigma (live.ready_pose_facts)
                    return None
                try:
                    s = float(v)
                except Exception:
                    return None
    try:
        s = None if s is None else float(s)
    except Exception:
        return None
    return s if s is not None and _math.isfinite(s) and s >= 0.0 else None


def robot_pose(g, robot: str):
    """(x, y, sigma, t) from this robot's newest at_position / near fact with a position, else None (its own published estimate).
    NOT fail-closed: sigma is 0.0 when the fact object carries no position_std attribute, which memory facts never do (generic
    reader, unchanged for G1/xArm compatibility); own_sigma_known() is the fail-closed reader the Go2 walk gate uses."""
    best = None
    for f in list(g.facts.values()):
        if f.subject != robot or f.valid_to is not None or f.predicate not in ("at_position", "near"):
            continue
        pos = getattr(f, "position", None) or (f.obj if isinstance(f.obj, (list, tuple)) else None)
        if not pos:
            continue
        if best is None or float(f.valid_from) > best[3]:
            best = (float(pos[0]), float(pos[1]), float(getattr(f, "position_std", None) or 0.0), float(f.valid_from))
    return best


def own_sigma_known(g, robot: str, max_age_s: float = 30.0, now: Optional[float] = None, max_future_s: float = 2.0) -> Optional[float]:
    """Sigma of this robot's newest own at_position fact, fail-closed: None when there is no such fact; it was not published by a
    live executor (evidence 'provenance:live:...'; privileged / scenario / launcher sources refused); its publication time is
    older than max_age_s or more than max_future_s in the future (clock skew or a bad stamp is not freshness); or it carries no
    finite sigma ('position_std:unknown' when the executor published none or no publication time)."""
    best = None
    for f in list(g.facts.values()):
        if f.subject == robot and f.predicate == "at_position" and f.valid_to is None and (best is None or float(f.valid_from) > float(best.valid_from)):
            best = f
    if best is None:
        return None
    if str(getattr(best, "source", "")) in ("privileged_sim", "scenario") or str(getattr(best, "observer", robot)) not in (robot, ""):
        return None
    if not any(str(e).startswith("provenance:live:") for e in (getattr(best, "evidence", None) or [])):
        return None
    try:
        age = (_time.time() if now is None else now) - float(best.valid_from)
    except Exception:
        return None
    if not _math.isfinite(age) or age > max_age_s or age < -max_future_s:
        return None
    return fact_sigma(best)


class ModelOutcomePredictor:
    """Predicts the outcome of ONE planner-chosen step with Cosmos-Reason2-8B: the robot's latest own camera frame (when one
    exists), shared memory with provenance and age, the robot's pose and sigma, its capability card, the step, and recent step
    failures; plus body feasibility hooks (body.feasibility(step) when the body offers one, e.g. cuRobo for the arms) and an
    optional world-action-model hook (CROSSBOT_WAM_URL, off unless set). Returns
    {ok, p_success, predicted_atoms, failure_risk, reasons, prediction}; never chooses or proposes another step."""
    name = "model"

    def __init__(self, url: Optional[str] = None, model: str = "cosmos-reason2-8b", timeout_s: float = 45.0, max_tokens: int = 700,
                 min_p: Optional[float] = None, chat=None):
        self.url = (url or _os.environ.get("CROSSBOT_COSMOS_URL", "http://127.0.0.1:8001")).rstrip("/")
        self.model, self.timeout_s, self.max_tokens = model, float(timeout_s), int(max_tokens)
        self.min_p = float(_os.environ.get("CROSSBOT_PREDICT_MIN_P", "0.3") if min_p is None else min_p)
        self.wam_url = _os.environ.get("CROSSBOT_WAM_URL") or None
        self.fail_window_s = float(_os.environ.get("CROSSBOT_PREDICT_FAIL_WINDOW_S", "600"))
        self._chat_fn = chat                     # injectable (offline tests)
        self._key = None

    # ---- transport
    def _chat(self, content, max_tokens, timeout):
        if self._chat_fn is not None:
            return self._chat_fn(content, max_tokens, timeout)
        if self._key is None:
            self._key = _vllm_key()
        body = {"model": self.model, "temperature": 0, "max_tokens": max_tokens, "messages": [{"role": "user", "content": content}]}
        req = _ur.Request(self.url + "/v1/chat/completions", data=_json.dumps(body).encode(),
                          headers={"Authorization": "Bearer " + self._key, "Content-Type": "application/json"})
        ch = _json.load(_ur.urlopen(req, timeout=timeout))["choices"][0]
        m = ch["message"]
        txt = " ".join(str(m.get(k) or "") for k in ("content", "reasoning_content", "reasoning")).strip()
        return (txt.split("</think>")[-1].strip() if "</think>" in txt else txt), ch.get("finish_reason")

    @staticmethod
    def _parse(txt: str) -> Optional[dict]:
        """The answer object: the LAST complete JSON object that carries p_success (e2ediag_8 F8-6: answers whose tail was a
        complete JSON object were 'unparsable' because reasoning text before it contained a brace, and first-{ to last-} spanned
        both). Falls back to the old first-{ / last-} slice."""
        txt = txt or ""
        dec = _json.JSONDecoder()
        best = None
        i = txt.find("{")
        while i >= 0:
            try:
                obj, end = dec.raw_decode(txt, i)
            except ValueError:
                i = txt.find("{", i + 1); continue
            if isinstance(obj, dict) and "p_success" in obj:
                best = obj
            i = txt.find("{", end)
        if best is not None:
            return best
        s, e = txt.find("{"), txt.rfind("}")
        if s < 0 or e <= s:
            return None
        try:
            return _json.loads(txt[s:e + 1])
        except Exception:
            return None

    # ---- hooks
    def _feasibility(self, body, step) -> Dict[str, Any]:
        fn = getattr(body, "feasibility", None)
        if not callable(fn):
            return {"hook": None, "note": "body offers no feasibility hook"}
        try:
            r = fn(dict(step)) or {}
            return {"hook": getattr(fn, "__qualname__", "body.feasibility"), **r}
        except Exception as ex:
            return {"hook": "body.feasibility", "error": f"{type(ex).__name__}: {str(ex)[:160]}"}

    def _wam(self, robot, step, mem_txt) -> Optional[Dict[str, Any]]:
        if not self.wam_url:
            return None
        try:
            req = _ur.Request(self.wam_url.rstrip("/") + "/score", data=_json.dumps({"robot": robot, "step": step, "memory": mem_txt[:6000]}).encode(),
                              headers={"Content-Type": "application/json"})
            return _json.load(_ur.urlopen(req, timeout=20))
        except Exception as ex:
            return {"error": f"{type(ex).__name__}: {str(ex)[:160]}"}

    # ---- past outcomes shown to the model (e2ediag_6 F6-3)
    @staticmethod
    def _sig(skill, params, arm=None) -> str:
        p = _json.dumps(params or {}, sort_keys=True, default=str)
        return f"{skill}@{arm}:{p}" if arm else f"{skill}:{p}"      # the arm, as the repeat gate's signature (F7-4)

    def _related_failures(self, ctx, step, state, ents, t0) -> List[Dict[str, Any]]:
        """Executed failures that bear on THIS step: the same step (skill + params), or a step on one of its entities, no older
        than fail_window_s. e2ediag_6 F6-3: every failure ever remembered (fail_memo keeps one per signature until that exact step
        succeeds) plus planner refusals were shown under 'recent failed steps'; after one TrackingError on inspect(coffee_machine)
        the model answered 0.00 with that error for 76 of 86 later steps (other skills, other arm). Planner refusals (vetoes) are
        not outcomes and are not shown; the planner sees them itself."""
        sig = self._sig(step.get("skill"), step.get("params"), step.get("arm"))
        mine = set(ents or [])
        out, seen = [], set()
        rows = [(float(r.get("t") or t0), self._sig(r.get("skill"), r.get("params"), r.get("arm")), r.get("class"), r.get("evidence"), r.get("params"))
                for r in list(state.get("step_records") or []) if r.get("class") not in ("verified", "handed_back")]
        # executed failures recorded only in the team history (executor-side failure without a step record); refusals
        # (executed False) stay out
        for h in list(state.get("history") or [])[-4:]:
            if h.get("executed") and not h.get("ok") and not h.get("handed_back"):
                res_ = h.get("result") if isinstance(h.get("result"), dict) else {}
                ev = h.get("why") or res_.get("failure_reason")
                rows.append((float(h.get("t") or t0), self._sig(h.get("skill"), h.get("params"), h.get("arm")), "action_failed", ev, h.get("params")))
        for k, v in ((getattr(ctx, "extra", None) or {}).get("fail_memo") or {}).items():
            rows.append((float(v.get("t") or t0), k, v.get("class"), v.get("evidence"), None))
        for t_, s_, cls, ev, prm in sorted(rows, key=lambda x: -x[0]):
            age = t0 - t_
            if s_ in seen or age > self.fail_window_s:
                continue
            same = s_ == sig
            shared = bool(mine) and bool(mine & self._sig_entities(s_, prm))
            if not (same or shared):
                continue
            seen.add(s_)
            out.append({"step": s_, "same_step": same, "outcome": cls, "evidence": str(ev)[:240], "age_s": round(age)})
            if len(out) >= 3:
                break
        return out

    @staticmethod
    def _sig_entities(sig: str, params=None) -> Set[str]:
        """Exact string values in a step's params (from the params dict, else from the JSON after 'skill:'), so mug_1 does not
        match mug_10 (review note on F6-3)."""
        if params is None:
            try:
                params = _json.loads(sig.split(":", 1)[1])
            except Exception:
                return set()
        out: Set[str] = set()
        def walk(v):
            if isinstance(v, str):
                out.add(v)
            elif isinstance(v, dict):
                for x in v.values():
                    walk(x)
            elif isinstance(v, (list, tuple)):
                for x in v:
                    walk(x)
        walk(params)
        return out

    @staticmethod
    def _echoes(risk: Optional[str], fails: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """The model's failure_risk restates a shown failure of a DIFFERENT step (word overlap >= 0.6 of that failure's evidence)."""
        if not risk:
            return None
        words = lambda s: set(_re.findall(r"[a-z]{3,}", str(s).lower()))
        rw = words(risk)
        for f in fails:
            if f.get("same_step"):
                continue
            fw = words(f.get("evidence"))
            if len(fw) >= 3 and len(rw & fw) / len(fw) >= 0.6:
                return f
        return None

    # ---- the check
    def check(self, ctx, step: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
        t0 = _time.time()
        robot, g = ctx.robot, ctx.mem()
        sk, params = step.get("skill"), dict(step.get("params") or {})
        known = set(getattr(g, "entities", {})) | set(getattr(g, "regions", {}) or {})
        ents = _entities_in(params, known)
        mem_txt = memory_text(g, robot, ents, t0)
        pose = robot_pose(g, robot)
        try:
            spec = ctx.catalog.get(sk)
            card = {"skill": sk, "description": getattr(spec, "description", ""), "needs": [str(c) for c in spec.pre],
                    "declared_effects": [str(c) for c in spec.effects]}
        except Exception:
            card = {"skill": sk, "note": "no catalog entry"}
        resume = ctx.resume
        cap = {"robot": robot, "embodiment": getattr(resume, "embodiment_class", None), "mobile": getattr(resume, "mobile", None),
               "skills": list(ctx.caps or []), **body_card(resume)}
        observe_only = not side_effecting(ctx.catalog, sk)
        fails = self._related_failures(ctx, step, state, ents, t0)
        feas = self._feasibility(ctx.body, step)
        wam = self._wam(robot, step, mem_txt)
        frame, frame_label, frame_why = None, None, None
        hook = (getattr(ctx, "extra", None) or {}).get("check_frame")       # team-supplied frame for THIS step (G1: the cited top-camera frame)
        strict, refuse = False, False
        if callable(hook):
            try:
                tf = hook(state) or {}
                strict = bool(tf.get("no_fallback"))
                refuse = bool(tf.get("refuse"))
                frame_why = tf.get("why")
                if tf.get("path") and _Path(str(tf["path"])).exists():
                    frame, frame_label = str(tf["path"]), tf.get("label")
            except Exception as ex:
                strict = True                               # a broken team hook never falls back to another image
                frame_why = f"check_frame error {type(ex).__name__}: {str(ex)[:160]}"
                ctx.journal("check_frame_error", error=frame_why) if hasattr(ctx, "journal") else None
        if strict and frame is None:
            refuse = True        # shared review B: a strict (camera-dependent) step never reaches a text-only model call
            frame_why = frame_why or "the team's strict frame hook yielded no readable frame"
        if refuse:
            # the team says its cited frame cannot support this step: return it to the planner with the reason; no model call
            # (an image-less check would judge a camera step without the view it was decided on)
            why_r = f"cited camera frame not usable: {frame_why}; step returned to the planner without a model call"
            return {"ok": False, "p_success": None, "predicted_atoms": [], "failure_risk": None, "reasons": [why_r], "frame_refused": True,
                    "prediction": {"skill": sk, "params": params, "arm": step.get("arm"), "predictor": self.name, "model": None, "frame": None,
                                   "frame_why": frame_why, "frame_strict": True, "frame_refused": True, "feasibility": feas, "wam": wam,
                                   "latency_s": round(_time.time() - t0, 2), "predicted_atoms": [], "p_success": None}}
        if frame is None and not strict:
            frame = _latest_frame(state, robot)
        prompt = (
            f"You are the outcome predictor of robot '{robot}' in a shared workspace. The robot's planner has ALREADY chosen the step "
            f"below. Do not suggest other steps. Predict what will happen if the robot executes it now.\n\n"
            f"STEP: {_json.dumps({'skill': sk, 'params': params, 'arm': step.get('arm'), 'expect': step.get('expect')}, default=str)}\n"
            f"SKILL CARD: {_json.dumps(card, default=str)}\nROBOT: {_json.dumps(cap, default=str)}\n"
            f"ROBOT POSE (its own estimate): {('x %.2f, y %.2f, sigma %.2f m, %.0f s old' % (pose[0], pose[1], pose[2], t0 - pose[3])) if pose else 'unknown'}\n"
            f"BODY FEASIBILITY CHECK: {_json.dumps(feas, default=str)[:600]}\n"
            + (f"WORLD MODEL ROLLOUT: {_json.dumps(wam, default=str)[:600]}\n" if wam is not None else "")
            + (f"PAST OUTCOMES OF RELATED STEPS (already happened; same_step true = this exact step failed before; otherwise a different "
               f"step on a shared entity. Judge the STEP above: a past failure counts only if its cause still applies to this step now): "
               f"{_json.dumps(fails, default=str)[:1200]}\n\n" if fails else "PAST OUTCOMES OF RELATED STEPS: none\n\n")
            + f"SHARED MEMORY (facts, provenance, age; older facts may be stale):\n{mem_txt}\n\n"
            + (((frame_label or "The image is the robot's own latest camera frame.") + "\n") if frame
               else ("No camera frame is available" + (f" ({frame_why})" if frame_why else "") + ".\n"))
            + 'Answer ONLY JSON: {"p_success": <0..1, probability the step succeeds now>, "predicted_atoms": ["pred(subject, object)", ...] '
              '(facts that will hold afterwards, entity ids from memory), "failure_risk": "<main way it could fail>", "reasons": ["<short>", ...]}')
        content = ([_img_part(frame)] if frame else []) + [{"type": "text", "text": prompt}]
        out, txt, fin, err = None, "", None, None
        heads = []
        for k_, (mt, to) in enumerate(((self.max_tokens, self.timeout_s), (int(self.max_tokens * 0.6), self.timeout_s * 0.7))):
            if k_ == 1 and fin == "length":
                mt = self.max_tokens                         # the first answer was cut at the budget: a smaller retry budget cannot fit it
            try:
                txt, fin = self._chat(content, mt, to)
                heads.append((txt or "")[:400])
                out = self._parse(txt)
                if out is not None:
                    break
                err = f"try {k_ + 1}: unparsable answer" + (" (cut at max_tokens)" if fin == "length" else "")
            except Exception as ex:
                err = f"try {k_ + 1}: {type(ex).__name__}: {str(ex)[:140]}"
        lat = round(_time.time() - t0, 2)
        base = {"skill": sk, "params": params, "arm": step.get("arm"), "predictor": self.name, "model": self.model,
                "frame": frame, "frame_label": frame_label, "frame_why": frame_why, "frame_strict": strict, "feasibility": feas, "wam": wam, "latency_s": lat, "inputs": {"facts_chars": len(mem_txt), "pose": pose}}
        if out is None and strict:
            # shared review B: a strict camera-dependent step does not pass on an unavailable predictor (no fallback)
            return {"ok": False, "p_success": None, "predicted_atoms": [], "failure_risk": None, "frame_refused": False,
                    "reasons": [f"outcome predictor unavailable ({err}) for a strict camera-dependent step; returned to the planner (no fallback)"],
                    "prediction": {**base, "predicted_atoms": [], "p_success": None, "raw": txt[-300:], "strict_unavailable": True}}
        if out is None:
            return {"ok": True, "p_success": None, "predicted_atoms": [], "failure_risk": None, "unavailable": True,
                    "reasons": [f"outcome predictor unavailable ({err}); step passed on to safety, listed as fallback PREDICT-UNAVAILABLE"],
                    "prediction": {**base, "predicted_atoms": [], "p_success": None, "raw": txt[-300:], "raw_heads": heads}}
        try:
            p = float(out.get("p_success"))
            p = min(1.0, max(0.0, p)) if _math.isfinite(p) else None
        except Exception:
            p = None
        atoms = [str(a).strip() for a in (out.get("predicted_atoms") or []) if isinstance(a, str) and ATOM_RE.match(str(a))]
        atoms = [a for a in atoms if not a.lower().startswith("not ")][:12]
        reasons = [str(r)[:200] for r in (out.get("reasons") or []) if r][:5]
        risk = str(out.get("failure_risk") or "")[:240] or None
        echo = None
        if p is not None and p < self.min_p and fails:
            hit = self._echoes(risk, fails)
            if hit is not None:
                # F6-3: the answer restates another step's past failure. Ask once more for THIS step without the past outcomes;
                # the second answer decides (no pass-through), and both answers are kept in the prediction record
                echo = {"first_p_success": p, "first_failure_risk": risk, "echoed": hit.get("step")}
                prompt2 = _re.sub(r"PAST OUTCOMES OF RELATED STEPS.*?\n\n", "PAST OUTCOMES OF RELATED STEPS: withheld for this re-check\n\n",
                                  prompt, count=1, flags=_re.S)
                content2 = ([_img_part(frame)] if frame else []) + [{"type": "text", "text": prompt2}]
                try:
                    txt2, fin2 = self._chat(content2, self.max_tokens, self.timeout_s)
                    out2 = self._parse(txt2)
                except Exception as ex:
                    out2, fin2 = None, None
                    echo["recheck_error"] = f"{type(ex).__name__}: {str(ex)[:140]}"
                if out2 is not None:
                    try:
                        p2 = float(out2.get("p_success")); p2 = min(1.0, max(0.0, p2)) if _math.isfinite(p2) else None
                    except Exception:
                        p2 = None
                    if p2 is not None:
                        out, p, fin = out2, p2, fin2
                        atoms = [str(a).strip() for a in (out.get("predicted_atoms") or []) if isinstance(a, str) and ATOM_RE.match(str(a))]
                        atoms = [a for a in atoms if not a.lower().startswith("not ")][:12]
                        reasons = [str(r)[:200] for r in (out.get("reasons") or []) if r][:5]
                        risk = str(out.get("failure_risk") or "")[:240] or None
                echo["recheck_p_success"] = p
        infeasible = feas.get("feasible") is False
        # e2ediag_8 root cause: the model refused inspect(coffee_machine) at p=0.00 ('no manipulator', 'out of range'), the only
        # step that could locate the machine. A perception-only step (its declared effects are observations) changes nothing in the
        # world, so a low predicted success is recorded but does not return it; the body feasibility check still applies.
        # CROSSBOT_PREDICT_GATE_OBSERVE=1 restores the gate on every step (baseline).
        gate_p = (not observe_only) or _os.environ.get("CROSSBOT_PREDICT_GATE_OBSERVE") == "1"
        ok = (not infeasible) and (p is None or p >= self.min_p or not gate_p)
        why = []
        if infeasible:
            why.append(f"body feasibility check says it cannot be done: {feas.get('reason') or feas}")
        if p is not None and p < self.min_p and gate_p:
            why.append(f"predicted success {p:.2f} < {self.min_p:.2f}" + (f": {risk}" if risk else ""))
        if p is not None and p < self.min_p and not gate_p and ok:
            reasons = [f"perception-only step: predicted success {p:.2f} recorded, not gated"] + reasons[:4]
        pred = {**base, "predicted_atoms": atoms, "p_success": p, "failure_risk": risk, "model_reasons": reasons, "finish_reason": fin,
                "past_outcomes_shown": fails, "observe_only": observe_only, "p_gated": gate_p,
                **({"echo_recheck": echo} if echo else {})}
        return {"ok": ok, "p_success": p, "predicted_atoms": atoms, "failure_risk": risk, "reasons": why if not ok else reasons, "prediction": pred}


class RulesBaselinePredictor:
    """RQ2 baseline: declared catalog effects + environment-pack rules chained to a fixpoint (check_step above)."""
    name = "rules-baseline"

    def check(self, ctx, step, state):
        r = check_step(ctx.robot, ctx.caps, step, ctx.catalog, ctx.mem(), getattr(ctx.pack, "rules", []))
        pred = r.get("prediction") or {}
        return {"ok": r["ok"], "p_success": None, "predicted_atoms": pred.get("predicted_atoms") or [], "failure_risk": None,
                "reasons": r["reasons"], "prediction": {**pred, "predictor": self.name, "p_success": None}}


def make_predictor(name: Optional[str] = None):
    from .zero_rule import predictor_name
    n = name or predictor_name()
    return RulesBaselinePredictor() if n == "rules-baseline" else ModelOutcomePredictor()


# ---------------- calibration (Brier score and ECE over logged predictions) ----------------
def calibration_record(ctx, decision_id, p_success, predicted_atoms, outcome_ok, cls, held_frac, skill, params) -> Optional[dict]:
    if p_success is None:
        return None
    rec = {"t": round(_time.time(), 3), "robot": ctx.robot, "decision_id": decision_id, "skill": skill, "params": params,
           "p_success": float(p_success), "y": 1 if outcome_ok else 0, "class": cls, "predicted_atoms": list(predicted_atoms or []),
           "atoms_held_frac": held_frac}
    p = _Path(ctx.state_dir) / ctx.robot / "predictions.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(_json.dumps(rec, default=str) + "\n")
    return rec


def calibration(records: List[dict], bins: int = 10) -> Dict[str, Any]:
    """Brier score and expected calibration error (equal-width bins) of p_success against executed outcome y."""
    rs = [r for r in records if r.get("p_success") is not None and r.get("y") in (0, 1)]
    if not rs:
        return {"n": 0, "brier": None, "ece": None, "bins": []}
    brier = sum((r["p_success"] - r["y"]) ** 2 for r in rs) / len(rs)
    out, ece = [], 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        sel = [r for r in rs if (lo <= r["p_success"] < hi) or (b == bins - 1 and r["p_success"] == 1.0)]
        if not sel:
            continue
        conf = sum(r["p_success"] for r in sel) / len(sel); acc = sum(r["y"] for r in sel) / len(sel)
        ece += len(sel) / len(rs) * abs(conf - acc)
        out.append({"lo": lo, "hi": hi, "n": len(sel), "mean_p": round(conf, 3), "success_rate": round(acc, 3)})
    return {"n": len(rs), "brier": round(brier, 4), "ece": round(ece, 4), "bins": out}
