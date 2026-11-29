"""Terminal order evidence, not a planner rule or a served/fill observation."""
from __future__ import annotations

import hashlib
import math

PROFILE = "verified-press-assumed-fill"
_SUPPORT = {"station_table": "xarm_station", "serving_tray": "tray"}


def claim_key(token):
    return hashlib.sha256(token.encode()).hexdigest() if isinstance(token, str) and token else None


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def fact(call, s, p, o, **flags):
    return next((f for f in call.get("facts_seen") or [] if isinstance(f, dict)
                 and (f.get("subject"), f.get("predicate"), f.get("obj")) == (s, p, o)
                 and all(f.get(k) is v for k, v in flags.items())), None)


def write_receipt(ctx, task, status):
    """Bind station observations to a terminal EventLog attempt, without publishing the fencing token."""
    token, tid = task.get("token"), task.get("task_id")
    key = claim_key(token)
    if not key or not tid:
        return
    history = ctx.log.history(tid)
    events = {e["kind"]: e for e in history if e.get("producer") == ctx.robot and e.get("token") == token}
    claim, accept, end = (events.get(k) for k in ("claim", "accept", "complete" if status == "completed" else "fail"))
    if not (claim and accept and end and claim["seq"] < accept["seq"] < end["seq"]):
        return
    env = (accept.get("payload") or {}).get("env") or {}
    cup = env.get("cup")
    target = env.get("support") or "xarm_station"
    lo, hi = accept["stamp"], end["stamp"]
    receipt = {"task": tid, "status": status, "cup": cup, "claim_seq": claim["seq"],
               "accept_seq": accept["seq"], "terminal_seq": end["seq"], "support": target}
    press_time = None
    if cup and target in ("xarm_station", "tray"):
        calls = sorted((c for c in ctx.body.calls if c.get("op") == "execute" and c.get("task_id") == tid
                        and c.get("brew_claim") == key and c.get("executor") == "station"
                        and c.get("success") is True and isinstance(c.get("seq"), str) and c["seq"]
                        and number(c.get("t_wall")) and lo - 1.0 <= c["t_wall"] <= hi + 1.0),
                       key=lambda c: c["t_wall"])
        for call in calls:
            m = call.get("measured") or {}
            if not isinstance(m, dict):
                continue
            if call.get("skill") == "press" and press_time is None:
                verdict, emitted, fill = (m.get(k) or {} for k in ("press_verdict", "brewed_with", "fill_assumption"))
                if not all(isinstance(x, dict) for x in (verdict, emitted, fill)):
                    continue
                waited, cycle = fill.get("waited_s"), fill.get("cycle_s")
                if (all(verdict.get(k) is True for k in ("pressed", "travel_ok", "force_ok"))
                        and emitted.get("emitted") is True and fact(call, "coffee_machine", "brewed_with", cup)
                        and fill.get("profile") == PROFILE and fill.get("assumed") is True
                        and number(waited) and number(cycle) and 0 < cycle <= waited + 1e-6):
                    press_time = call["t_wall"]
                    receipt["press"] = {"seq": call["seq"], "t_end": call.get("t_end")}
                    if fact(call, cup, "assumed_contents", "coffee", assumed=True, measured=False):
                        receipt["assumed_fill"] = {"s": cup, "p": "assumed_contents", "o": "coffee", "assumed": True, "measured": False}
            elif call.get("skill") == "pick" and (call.get("params") or {}).get("object") == cup:
                receipt.pop("placement", None)
            elif call.get("skill") == "place" and press_time is not None and call["t_wall"] > press_time:
                params = call.get("params") or {}
                if params.get("object") != cup:
                    continue
                # A later successful place of this cup supersedes earlier placement evidence.
                receipt.pop("placement", None)
                on = fact(call, cup, "on", target, support_measured=True)
                measured = m.get("cup_support") or {}
                sid = measured.get("support") if isinstance(measured, dict) else None
                source = str((on or {}).get("source") or "").strip()
                if (params.get("target") == target and source and not m.get("still_held_by")
                        and (sid is None or _SUPPORT.get(sid, sid) == target)):
                    receipt["placement"] = {"seq": call["seq"], "object": cup, "target": target, "on_seen": True,
                                            "verification": source, "t_end": call.get("t_end")}
    receipt["missing"] = [k for k in ("press", "assumed_fill", "placement") if k not in receipt]
    ctx.journal("brew_receipt", **receipt)
