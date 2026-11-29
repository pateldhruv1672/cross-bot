"""HandoverTools: the ONLY way robots coordinate work (no central planner). Thin, journalled wrappers over the existing
EventLog protocol (crossbot.memory.events, via crossbot.runtime.logclient.HandoverLog):
    offer -> claim (lease + fencing token) -> accept (receiver re-verified preconditions) -> progress* -> complete(evidence)
    release / fail / reject at any point; the store refuses illegal transitions (raises HandoverLog.Refused).
Payloads are built and validated from the environment pack's handover kinds (crossbot.tasks.handover), so a kind says
WHAT must become true (success atoms), never HOW."""
from __future__ import annotations
import threading
import time
from typing import Any, Dict, List, Optional, Sequence

from ....tasks import handover as H
from ....core.capability import skill_gaps


class LeaseKeeper:
    """Renews ONE accepted claim through the EventLog (progress with the fencing token) on a background timer, every
    lease_s/4, for as long as this robot process lives and holds the claim, including while a planner call is in flight.
    Daemon thread: when the process dies, renewals stop and the lease expires as the protocol intends. Stops on complete /
    fail / release (stop_lease), when the claim is no longer ours (still_mine) or on a refusal by the log. Every renewal
    and the stop reason are journalled. The pack lease length is unchanged."""

    def __init__(self, tools, task: Dict[str, Any], lease_s: float):
        self.tools, self.task, self.lease_s = tools, dict(task), float(lease_s)
        self.every = max(2.0, self.lease_s / 4.0)
        self.stop_ev, self.n, self.t0 = threading.Event(), 0, time.time()
        self.th = threading.Thread(target=self._run, daemon=True, name=f"lease-{tools.ctx.robot}-{task['task_id']}")

    @property
    def alive(self) -> bool:
        return self.th.is_alive() and not self.stop_ev.is_set()

    def _run(self):
        ctx, tid, tok = self.tools.ctx, self.task["task_id"], self.task["token"]
        while not self.stop_ev.wait(self.every):
            try:
                why = self.tools.still_mine(self.task, tok)
            except Exception as e:                       # transient read error: keep the timer, try again next period
                ctx.journal("lease_renewal_error", task=tid, n=self.n, reason=f"{type(e).__name__}: {str(e)[:200]}")
                continue
            if why:
                ctx.journal("lease_renewal_stopped", task=tid, renewals=self.n, reason=why, held_s=round(time.time() - self.t0, 1))
                return
            try:
                self.n += 1
                self.tools.log.progress(tid, ctx.robot, tok, payload={"note": "lease renewal (team process alive)", "n": self.n},
                                        lease_s=self.lease_s, event_id=f"{tid}:lease:{ctx.robot}:{tok}:{self.n}", note="lease renewal")
                ctx.journal("lease_renewal", task=tid, n=self.n, lease_s=self.lease_s, held_s=round(time.time() - self.t0, 1))
            except self.tools.log.Refused as e:
                ctx.journal("lease_renewal_stopped", task=tid, renewals=self.n, reason=f"refused: {str(e)[:200]}", held_s=round(time.time() - self.t0, 1))
                return
            except Exception as e:                       # transient write error: logged, retried next period
                ctx.journal("lease_renewal_error", task=tid, n=self.n, reason=f"{type(e).__name__}: {str(e)[:200]}")

    def stop(self, why: str):
        if self.stop_ev.is_set():
            return
        self.stop_ev.set()
        if threading.current_thread() is not self.th:
            self.th.join(timeout=30)
        self.tools.ctx.journal("lease_renewal_stopped", task=self.task["task_id"], renewals=self.n, reason=why,
                               held_s=round(time.time() - self.t0, 1))


class HandoverTools:
    def __init__(self, ctx):
        self.ctx = ctx

    # ---------- claim lease renewal (one registry per robot process, shared by every HandoverTools on this ctx) ----------
    def _keepers(self) -> Dict[str, LeaseKeeper]:
        return self.ctx.extra.setdefault("_lease_keepers", {})

    def keep_lease(self, task: Dict[str, Any]) -> Optional[LeaseKeeper]:
        """Start renewing this accepted claim unless a live keeper already renews the same token (idempotent)."""
        if not task.get("token"):
            return None
        lock = self.ctx.extra.setdefault("_lease_lock", threading.Lock())
        with lock:
            ks = self._keepers()
            cur = ks.get(task["task_id"])
            if cur and cur.alive and cur.task.get("token") == task["token"]:
                return cur
            if cur:
                cur.stop("replaced by a keeper for token " + str(task["token"]))
            k = self.ctx.pack.handovers[(task.get("payload") or {})["kind"]]
            kp = ks[task["task_id"]] = LeaseKeeper(self, task, k.lease_s)
            kp.th.start()
            self.ctx.journal("lease_renewal_started", task=task["task_id"], lease_s=kp.lease_s, every_s=kp.every)
            return kp

    def stop_lease(self, task: Dict[str, Any], why: str):
        kp = self._keepers().pop((task or {}).get("task_id"), None)
        if kp:
            kp.stop(why)

    def stop_all_leases(self, why: str):
        for tid in list(self._keepers()):
            self.stop_lease({"task_id": tid}, why)

    @property
    def log(self):
        return self.ctx.log

    def _j(self, op, **kw):
        self.ctx.journal("handover", op=op, **kw)
        return {"op": op, "t": round(time.time(), 3), **kw}

    # ---------- discovery ----------
    def kinds(self) -> Dict[str, Any]:
        return dict(self.ctx.pack.handovers)

    def kinds_text(self, exclude: Sequence[str] = ()) -> str:
        rows = []
        for name, k in self.ctx.pack.handovers.items():
            if name in exclude:
                continue
            ps = ", ".join(k.params.keys()) if isinstance(getattr(k, "params", None), dict) else ""
            mine = "you can do it yourself" if not self.gaps(k) else "another robot must do it"
            rows.append(f"- {name}({ps}): {k.description} Done when: {'; '.join(k.success)}. Needs skills {list(k.required_skills)} ({mine}).")
        return "\n".join(rows) or "none"

    def gaps(self, k) -> List[str]:
        out = []
        for s in k.required_skills:
            out += skill_gaps(self.ctx.resume, s, self.ctx.catalog, self.ctx.registry)
        return sorted(set(out))

    def open_offers(self) -> List[Dict[str, Any]]:
        """Offered tasks this robot could take: recipient open or me, not rejected by me, payload valid against memory,
        required skills available on this body. Eligibility only: whether to claim is the planner's decision."""
        out = []
        for t in self.log.tasks(statuses=["offered"]):
            p = t.get("payload") or {}
            if t.get("recipient") not in (None, "", self.ctx.robot) or self.ctx.robot in (t.get("rejected_by") or []):
                continue
            k = self.ctx.pack.handovers.get(p.get("kind"))
            if k is None or self.gaps(k):
                continue
            if H.validate_payload(self.ctx.pack, p, known=self.ctx.memory_ids() | set(p.get("refs") or [])):
                continue
            out.append(t)
        return out

    # ---------- transitions ----------
    def offer(self, kind: str, params: Dict[str, Any], cause: Optional[str] = None, evidence: Sequence[str] = (),
              recipient: Optional[str] = None, vouched: Sequence[str] = (), via: str = "planner") -> Dict[str, Any]:
        payload = H.make_payload(self.ctx.pack, kind, params, known=self.ctx.memory_ids() | set(vouched), defer_accept_bound=True)
        from . import order_admission as OA
        if kind in OA.ORDER_KINDS:                    # validity of the order itself (one per guest per visit); never offers. The cup is
            ok, why = OA.admit_order(self.log, kind, payload["params"], cause)   # checked by the accepting station (check_preconditions)
            if not ok:
                self._j("offer_refused", kind=kind, params=payload["params"], cause=cause, reason=why, via=via)
                raise ValueError(f"order refused: {why}")
        tid = H.task_id_for(self.ctx.robot, kind, payload["params"], cause or self.ctx.ns)
        self.log.offer(tid, kind, self.ctx.robot, recipient=recipient, required_capabilities=payload["required_skills"],
                       refs=payload["refs"], evidence=list(evidence), causes=[cause] if cause else [], payload=payload,
                       event_id=f"{tid}:offer")
        return self._j("offer", task=tid, kind=kind, params=payload["params"], cause=cause, via=via)

    def claim(self, task: Dict[str, Any]) -> Optional[str]:
        k = self.ctx.pack.handovers[(task.get("payload") or {})["kind"]]
        token = self.log.claim(task["task_id"], self.ctx.robot, self.ctx.caps, k.lease_s)
        self._j("claim", task=task["task_id"], ok=bool(token))
        return token

    def _order_cup(self, kind: str, params: Dict[str, Any]):
        """(cup or None, why): a cup named in the task must pass cup_ready as measured by THIS station; with no cup named the
        station binds one it measured (order_admission.bind_cup)."""
        from . import order_admission as OA
        named = params.get("cup")
        if named:
            ok, why = OA.cup_ready(self.ctx.mem(), self.ctx.pack, kind, named, station=self.ctx.robot)
            return (named if ok else None), why
        cup, why, checked = OA.bind_cup(self.ctx.mem(), self.ctx.pack, kind, self.ctx.robot)
        self._j("order_cup_check", kind=kind, bound=cup, why=why[:300], checked=checked[:6])
        return cup, why

    def check_preconditions(self, task: Dict[str, Any], reobserve=None):
        """Fresh-memory re-verification of the kind's preconditions (what accept() requires).
        Parameters bound at accept (HandoverParam.bound_at, e.g. the cup of an order) are bound here from this robot's own
        measurements and returned in res.env, so accept() records them and the task's plan and follow-ons use them. When the
        order's cup check fails and `reobserve` is given (a callable(task) that re-measures through the team's own perception),
        it is called ONCE, memory is refreshed and the check repeated; otherwise, or if it still fails, the order is refused."""
        p = task["payload"]; k = self.ctx.pack.handovers[p["kind"]]
        self.ctx.refresh()
        params, bound, problems = dict(p["params"]), {}, []
        from . import order_admission as OA
        if p["kind"] in OA.ORDER_KINDS:              # admission validity at accept: rule 1 against the log, rule 2 seen by THIS station
            ok, why = OA.admit_order(self.log, p["kind"], params, exclude=task.get("task_id"))
            if not ok:
                problems.append(why)
            cup, cwhy = self._order_cup(p["kind"], params)
            if cup is None and reobserve is not None:
                t0 = time.time()
                try:
                    rr = reobserve(task)
                except Exception as e:
                    rr = f"{type(e).__name__}: {str(e)[:200]}"
                self.ctx.refresh()
                cup, cwhy = self._order_cup(p["kind"], params)
                self._j("order_cup_reobserved", task=task.get("task_id"), result=str(rr)[:200], wall_s=round(time.time() - t0, 2),
                        bound=cup, why=cwhy[:300])
            if cup is None:
                problems.append(cwhy)
            elif not params.get("cup"):
                params["cup"] = bound["cup"] = cup
        unbound = [n for n in H.accept_bound(k) if n not in params and not (p["kind"] in OA.ORDER_KINDS and n == "cup")]
        for n in unbound:                              # an accept-bound parameter nothing here can bind: never guess it
            problems.append(f"parameter {n} is bound at accept and no measurement bound it")
        atoms = list(k.preconditions or [])
        if p["kind"] == "serve_coffee" and getattr(self.ctx.pack, "profile", None) == "verified-press-assumed-fill":
            support = params.get("support", "xarm_station")
            if support == "tray":
                atoms += ["on(tray, xarm_station)", "not held_by(tray, *)"]
            elif support != "xarm_station":
                problems.append(f"unsupported brew support {support!r}; use xarm_station or explicit tray handoff")
        res = H.check_atoms(self.ctx.mem(), atoms, params, time.time(), k.freshness_s, block_g=self.ctx.canvas.g)
        if bound:
            res.env = {**(res.env or {}), **bound}
        for reason in problems:
            res.ok = False
            res.missing.append("order admission: " + reason)
        return res

    def accept(self, task, token, env) -> Dict[str, Any]:
        k = self.ctx.pack.handovers[task["payload"]["kind"]]
        self.log.ack(task["task_id"], self.ctx.robot, token, {"env": env, "accepted_by": self.ctx.robot}, lease_s=k.lease_s,
                     event_id=f"{task['task_id']}:accept:{self.ctx.robot}:{token}")
        self.keep_lease({**task, "token": token})
        return self._j("accept", task=task["task_id"])

    def progress(self, task, token, payload, n: int) -> Dict[str, Any]:
        k = self.ctx.pack.handovers[task["payload"]["kind"]]
        self.log.progress(task["task_id"], self.ctx.robot, token, payload=payload, lease_s=k.lease_s,
                          event_id=f"{task['task_id']}:tstep{n}:{self.ctx.robot}:{token}")
        return self._j("progress", task=task["task_id"], n=n)

    def complete(self, task, token, outcome, evidence) -> Dict[str, Any]:
        self.stop_lease(task, "complete")
        self.log.complete(task["task_id"], self.ctx.robot, token, outcome, list(evidence),
                          event_id=f"{task['task_id']}:complete:{self.ctx.robot}")
        return self._j("complete", task=task["task_id"], evidence=list(evidence)[:10])

    def fail(self, task, token, reason) -> Dict[str, Any]:
        self.stop_lease(task, "fail")
        self.log.fail(task["task_id"], self.ctx.robot, token, reason[:500], event_id=f"{task['task_id']}:fail:{self.ctx.robot}:{token}")
        return self._j("fail", task=task["task_id"], reason=reason[:300])

    def release(self, task, token, reason) -> Dict[str, Any]:
        self.stop_lease(task, "release")
        self.log.release(task["task_id"], self.ctx.robot, token, reason[:500], event_id=f"{task['task_id']}:release:{self.ctx.robot}:{token}")
        return self._j("release", task=task["task_id"], reason=reason[:300])

    def reject(self, task, reason, token=None) -> Dict[str, Any]:
        self.log.reject(task["task_id"], self.ctx.robot, reason[:500], token=token,
                        event_id=f"{task['task_id']}:reject:{self.ctx.robot}:{int(time.time())}")
        return self._j("reject", task=task["task_id"], reason=reason[:300])

    def publish(self, kind, payload, refs=(), evidence=(), causes=(), task_id=None) -> Dict[str, Any]:
        self.log.publish(kind, self.ctx.robot, refs=list(refs), evidence=list(evidence), causes=list(causes), payload=payload,
                         event_id=f"{task_id or self.ctx.robot}:{kind}:{int(time.time() * 1000)}", task_id=task_id)
        return self._j("publish", kind=kind, task=task_id)

    def still_mine(self, task, token) -> Optional[str]:
        """Fencing check before any actuation: None if the claim is still current, else the reason it is not."""
        t = self.log.get(task["task_id"])
        if not t:
            return "task vanished from the log"
        if t.get("claimed_by") != self.ctx.robot or t.get("claim_token") != token:
            return f"claim lost (now {t.get('claimed_by')}, status {t.get('status')})"
        if t.get("status") in ("completed", "failed", "cancelled", "expired", "rejected"):
            return f"task is {t.get('status')}"
        return None
