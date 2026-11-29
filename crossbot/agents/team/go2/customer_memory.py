"""Go2 customer-memory agent (LangGraph). One survey's person detections in, an updated persistent customer registry out.

Detections come from the Go2's own perception (SAM 3 person masks + aligned depth for the 3D position, Qwen3.5 pointing,
posture and appearance per person). This agent decides WHO each detection is:
  associate   geometric association to remembered customers (position gate) -> matched / candidates / unmatched
  consolidate one person fused into two clusters from two viewpoints counts once (position + Qwen appearance check)
  reidentify  Qwen compares an unmatched or ambiguous detection's appearance with remembered customers' descriptions
              (a person who moved seats is the same customer, not a new one)
  register    still-unknown people become new customers; a new person in a region surveyed before is a NEW ARRIVAL
  departures  a remembered customer whose position was inside this survey's visible area but who was not detected
              twice in a row is marked as left
  persist     registry written atomically (survives commands, runs and restarts); facts for shared memory returned
The registry file is the agent's long-term memory; the facts go to the shared memory through the bridge.
"""
from __future__ import annotations

import json
import math
import os
import time
import urllib.request
from typing import Any, Callable, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph



def sync_customer_at(g, cid: str, c: Dict[str, Any], table: Optional[str], observer: str, put: Optional[Callable] = None,
                     source: str = "perception", journal: Optional[Callable] = None) -> Optional[str]:
    """customer_at(customer, table): the ONE table this robot remembers for the customer. The predicate is not functional in
    shared memory, so a new table never closed the old one: e2ediag_8 F8-6 customer_3 kept customer_at(table_a) after the live
    camera seated them at table_b (sitting_at moved, customer_at was only rewritten at survey ends). This closes this observer's
    open customer_at facts of the customer on another table, then writes the new one through `put` (None table: a departure,
    close only). Returns what it did, or None when the remembered table is already the current fact."""
    now = time.time()
    try:
        opened = [f for f in list(g.facts.values()) if f.subject == cid and f.predicate == "customer_at" and f.valid_to is None
                  and str(f.observer or "") == str(observer)]
    except Exception:
        opened = []
    if table and c.get("published_customer_at") == table and any(f.obj == table for f in opened):
        return None
    closed = [f.obj for f in opened if f.obj != table]
    for f in opened:
        if f.obj != table:
            g.retract(f.id, now)
    wrote = False
    if table and not any(f.obj == table for f in opened) and put is not None:
        put({"subject": cid, "predicate": "customer_at", "obj": table, "source": source, "observer": observer, "t": now})
        wrote = True
    c["published_customer_at"] = table
    if journal is not None and (closed or wrote):
        journal("customer_at_sync", customer=cid, table=table, closed=closed, wrote=wrote)
    return f"closed {closed}, wrote {table if wrote else None}"

class CMState(TypedDict, total=False):
    detections: List[Dict[str, Any]]        # {xy, table, seat, posture, appearance, crop_path?, score}
    visible: List[List[float]]              # map points (x, y) this survey could see (for departures)
    regions: List[str]
    t: float
    matched: List[Dict[str, Any]]
    unmatched: List[Dict[str, Any]]
    decisions: List[Dict[str, Any]]
    facts: List[List[Any]]
    log: List[str]


class Registry:
    def __init__(self, path: str):
        self.path = path
        d = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
        self.customers: Dict[str, Dict[str, Any]] = d.get("customers", {})
        self.surveyed = set(d.get("surveyed_regions", []))
        self.observed: List[List[float]] = d.get("observed_points", [])     # places seen in earlier surveys (seats in view)

    def seen_before(self, xy, r=0.7) -> bool:
        return any(math.dist(xy, p[:2]) < r for p in self.observed)

    def save(self):
        tmp = self.path + ".tmp"
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"customers": self.customers, "surveyed_regions": sorted(self.surveyed), "observed_points": self.observed,
                       "saved_at": time.time()}, f, indent=1)
        os.replace(tmp, self.path)

    def present(self):
        # livePerception: a customer whose live track Cosmos rejected is not present (never matched, offered or delivered to)
        return {k: v for k, v in self.customers.items() if v.get("status") not in ("left", "rejected")}

    def new_id(self, preferred: Optional[str]):
        if preferred and preferred not in self.customers:
            return preferred
        n = 1
        while f"customer_{n}" in self.customers or f"customer_{n}" == preferred:
            n += 1
        return f"customer_{n}"


def qwen_json(url: str, key: str, model: str, prompt: str, timeout: float = 60.0) -> Optional[Dict[str, Any]]:
    body = {"model": model, "temperature": 0, "max_tokens": 400, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    try:
        m = json.load(urllib.request.urlopen(req, timeout=timeout))["choices"][0]["message"]
    except Exception:
        return None
    txt = str(m.get("content") or m.get("reasoning") or "")
    s, e = txt.find("{"), txt.rfind("}")
    try:
        return json.loads(txt[s:e + 1]) if s >= 0 else None
    except Exception:
        return None


def build_customer_memory_agent(registry: Registry, *, llm: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
                                gate_m: float = 0.8, arrival_id: Optional[str] = None, misses_to_leave: int = 2,
                                arrival_evidence: Optional[Callable[[List[float], List[List[float]]], Optional[str]]] = None,
                                register_new: bool = True):
    """Compiled LangGraph graph. `llm(prompt) -> dict|None` answers the re-identification question (Qwen)."""

    def associate(s: CMState) -> CMState:
        present = registry.present()
        used, matched, unmatched, log = set(), [], [], []
        pairs = sorted(((math.dist(d["xy"], c["xy"]), i, cid) for i, d in enumerate(s["detections"]) for cid, c in present.items()))
        taken = set()
        for dd, i, cid in pairs:
            if dd > gate_m or i in taken or cid in used:
                continue
            taken.add(i); used.add(cid)
            matched.append({**s["detections"][i], "id": cid, "how": f"position ({dd:.2f} m from remembered)"})
        for i, d in enumerate(s["detections"]):
            if i not in taken:
                unmatched.append(d)
        log.append(f"associate: {len(matched)} matched by position, {len(unmatched)} unmatched")
        return {"matched": matched, "unmatched": unmatched, "log": log}

    def consolidate(s: CMState) -> CMState:
        """One person seen twice in one survey (two views fused into two nearby clusters) is one person: an unmatched
        detection within 1.0 m of another detection of this survey, at the same table, with a matching appearance
        (Qwen judges; without a model, position alone) is dropped as a duplicate view."""
        keep, log = [], list(s.get("log", []))
        others = list(s["matched"])
        for d in s["unmatched"]:
            near = [o for o in others + keep if o is not d and math.dist(o["xy"], d["xy"]) < 1.0 and o.get("table") == d.get("table")]
            dup = None
            for o in near:
                if llm is None or not (o.get("appearance") and d.get("appearance")):
                    if math.dist(o["xy"], d["xy"]) < 0.5:      # no appearance to compare: only near-coincident detections merge
                        dup = o; break
                    continue
                ans = llm(f"""Two detections from the same look around a cafe, {math.dist(o['xy'], d['xy']):.2f} m apart at the same table:
A: "{o['appearance']}" ({o.get('posture', '?')})
B: "{d['appearance']}" ({d.get('posture', '?')})
Are A and B the same person seen from two viewpoints? Answer only JSON: {{"same": true|false, "why": "<short>"}}""")
                if (ans or {}).get("same") is True:
                    dup = o; break
            if dup is not None:
                log.append(f"consolidate: detection at {[round(v, 2) for v in d['xy']]} is the same person as {dup.get('id', 'another detection')} (duplicate view)")
            else:
                keep.append(d)
        return {"unmatched": keep, "log": log}

    def reidentify(s: CMState) -> CMState:
        matched, still, log = list(s["matched"]), [], list(s.get("log", []))
        taken = {m["id"] for m in matched}
        cands = {cid: c for cid, c in registry.present().items() if cid not in taken}
        for d in s["unmatched"]:
            if not cands or llm is None or not d.get("appearance"):
                still.append(d); continue
            listing = "\n".join(f'- {cid}: "{c.get("appearance", "unknown")}", last seen at table {c.get("table")}, {c.get("posture", "?")}'
                                for cid, c in cands.items())
            ans = llm(f"""A robot is keeping track of customers in a cafe. It just saw a person: "{d['appearance']}", {d.get('posture', '?')}, at table {d.get('table')}.
Customers it remembers who were NOT seen at their old place in this look:
{listing}
Is the person one of these customers (who may have moved), or someone new? Judge by clothing and appearance only.
Answer only JSON: {{"same_as": "<customer id or null>", "confidence": <0-1>, "why": "<short>"}}""")
            sid = (ans or {}).get("same_as")
            if sid in cands and float((ans or {}).get("confidence") or 0) >= 0.6:
                matched.append({**d, "id": sid, "how": f"appearance re-identified ({(ans or {}).get('why', '')[:80]})"}); cands.pop(sid)
                log.append(f"reidentify: matched {sid} by appearance")
            else:
                still.append(d)
        return {"matched": matched, "unmatched": still, "log": log}

    def register(s: CMState) -> CMState:
        regions = s.get("regions") or []
        baseline = bool(regions) and all(r in registry.surveyed for r in regions)
        decisions, log = [], list(s.get("log", []))
        for m in s["matched"]:
            c = registry.customers[m["id"]]
            if c.get("status") == "left":                 # came back: a new visit (served memory counts per visit)
                c["visit_started"] = s["t"]
            c.update({"xy": [round(v, 3) for v in m["xy"]], "table": m.get("table"), "seat": m.get("seat"), "posture": m.get("posture"),
                      "last_seen": s["t"], "n_obs": c.get("n_obs", 0) + 1, "misses": 0, "status": "present"})
            if m.get("appearance") and not c.get("appearance"):
                c["appearance"] = m["appearance"]
            # last_seen_sim moves only with a frame that actually saw them (its own simulation time); a match without a frame
            # time, a re-registration or a reasserted fact never refreshes it
            if m.get("t_sim") is not None and float(m["t_sim"]) >= float(c.get("last_seen_sim") or -1.0):
                c["last_seen_sim"], c["last_seen_by"] = float(m["t_sim"]), m.get("seen_by")
            decisions.append({"k": m.get("k"), "id": m["id"], "decision": "known", "how": m["how"], "xy": c["xy"], "table": c["table"]})
        others_all = [list(c["xy"][:2]) for c in registry.present().values() if c.get("xy")] + [list(x["xy"][:2]) for x in s["unmatched"]]
        if not register_new:
            # livePerception (survey as a consistency check): a person no live, Cosmos-confirmed track registered is counted as a
            # miss; nothing is written to the registry and no customer fact follows (only the baseline flag registers here)
            for d in s["unmatched"]:
                decisions.append({"k": d.get("k"), "id": None, "decision": "survey_miss", "xy": [round(v, 3) for v in d["xy"][:2]],
                                  "table": d.get("table"), "how": "not matched to a remembered customer; not registered (live mode)"})
                log.append(f"register: survey miss at {[round(v, 2) for v in d['xy'][:2]]} counted, not registered (live mode)")
            registry.surveyed |= set(regions)
            return {"decisions": decisions, "log": log}
        for d in s["unmatched"]:
            # a NEW ARRIVAL only where an earlier survey actually saw that place (and nobody remembered was there), or where the
            # robots' own anonymous sightings show a person walking up to this place (E4; e2ediag_3a: the guest walked in while
            # the Go2 was on its way to its first survey, so the first-look rule alone called her 'already there').
            # Otherwise a person at a place never seen before is just registered: we cannot know when they came.
            arrived = baseline and registry.seen_before(d["xy"])
            ev_arr = None
            if not arrived and arrival_evidence is not None:
                try:
                    ev_arr = arrival_evidence(list(d["xy"][:2]), [o for o in others_all if math.dist(o, d["xy"][:2]) > 0.3])
                except Exception as ex:
                    log.append(f"arrival evidence unavailable: {type(ex).__name__}: {str(ex)[:120]}")
                arrived = bool(ev_arr)
            cid = registry.new_id(arrival_id if arrived else None)
            registry.customers[cid] = {"xy": [round(v, 3) for v in d["xy"]], "table": d.get("table"), "seat": d.get("seat"),
                                       "posture": d.get("posture"), "appearance": d.get("appearance"), "first_seen": s["t"], "last_seen": s["t"],
                                       "n_obs": 1, "misses": 0, "status": "present", "new_arrival": arrived, "visit_started": s["t"],
                                       "last_seen_sim": d.get("t_sim"), "last_seen_by": d.get("seen_by") if d.get("t_sim") is not None else None,
                                       **({"arrival_evidence": ev_arr} if ev_arr else {})}
            decisions.append({"k": d.get("k"), "id": cid, "decision": (f"new arrival ({ev_arr})" if ev_arr else "new arrival") if arrived else ("registered (place not seen before)" if baseline else "registered (first look at this region)"),
                              "how": "not matched by position or appearance to anyone remembered",
                              "xy": registry.customers[cid]["xy"], "table": d.get("table")})
            log.append(f"register: {cid} ({'new arrival' if arrived else 'first sighting of that place'})")
        registry.surveyed |= set(regions)
        return {"decisions": decisions, "log": log}

    def departures(s: CMState) -> CMState:
        seen = {d.get("id") for d in s["decisions"] if d.get("id")}
        vis = s.get("visible") or []
        log, dec = list(s.get("log", [])), list(s["decisions"])
        for cid, c in registry.present().items():
            if cid in seen:
                continue
            if any(math.dist(c["xy"], v) < 0.5 for v in vis):          # its place was in view and nobody was there
                c["misses"] = c.get("misses", 0) + 1
                if c["misses"] >= misses_to_leave:
                    c["status"], c["left_at"] = "left", s["t"]
                    dec.append({"id": cid, "decision": "left", "table": c.get("table")}); log.append(f"departures: {cid} left")
                else:
                    log.append(f"departures: {cid} not seen at its place ({c['misses']}/{misses_to_leave})")
        return {"decisions": dec, "log": log}

    def persist(s: CMState) -> CMState:
        for v in s.get("visible") or []:                  # remember which places this survey saw (after the arrival test)
            if not registry.seen_before(v, 0.2):
                registry.observed.append([round(float(v[0]), 3), round(float(v[1]), 3), s["t"]])
        registry.save()
        facts = []
        for d in s["decisions"]:
            if not d.get("id"):                           # a survey miss (live mode): counted, no registry entry, no fact
                continue
            c = registry.customers[d["id"]]
            if d["decision"] == "left":
                facts.append(["left", d["id"], c.get("table")])
            else:
                facts.append(["sitting_at" if c.get("posture") == "sitting" else "located_near", d["id"], c.get("table")])
        return {"facts": facts}

    g = StateGraph(CMState)
    for name, fn in (("associate", associate), ("consolidate", consolidate), ("reidentify", reidentify), ("register", register), ("departures", departures), ("persist", persist)):
        g.add_node(name, fn)
    g.add_edge(START, "associate")
    g.add_conditional_edges("associate", lambda s: "consolidate" if s["unmatched"] else "register",
                            {"consolidate": "consolidate", "register": "register"})
    g.add_conditional_edges("consolidate", lambda s: "reidentify" if s["unmatched"] and llm is not None else "register",
                            {"reidentify": "reidentify", "register": "register"})
    g.add_edge("reidentify", "register"); g.add_edge("register", "departures"); g.add_edge("departures", "persist"); g.add_edge("persist", END)
    return g.compile()
