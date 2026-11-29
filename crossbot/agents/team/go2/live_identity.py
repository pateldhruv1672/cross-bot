"""Go2 live identity (F6-6 livePerception, Dhruv 2026-11-29 03:32 PT): customers mapped, validated and stored LIVE.

A thread of the Go2 team process, beside the sighting pump and independent of the planner cycle. It reads the executor's person
tracks (op 'tracks': camera agent + tracker + Cosmos validation; acknowledged per version) and, per track:
  provisional  a new or unconfirmed track: only its own non-actionable record (track_<id>: track_state, tentative_seat) in shared
               memory; nothing in the registry, no customer fact. Promoted only when Cosmos confirms it is a person;
               rejected by Cosmos -> never a customer
  identity     at promotion, the team's customer-memory graph (position gate to remembered customers, then register) decides
               known / new customer, at once; arrival evidence from the track itself (it walked in)
  facts        sitting_at(customer, table) when seated at an assigned table, else located_near(customer, table or 'cafe'),
               written live with the camera position, provenance go2_camera_agent:<track> -> go2_customer_memory:<customer>,
               confidence and the frame time; a later change (another table, stood up) re-asserts the same functional fact,
               which supersedes the old value instead of adding a second one
A track within robot_gate_m of another robot's own published pose is a robot, not a person. No Qwen call in this loop (no
re-identification by appearance here: a person who changed seats out of view stays a new provisional track until the
survey-time customer-memory agent reconciles it). Registry writes are serialised with the customer-memory verifier.
"""
from __future__ import annotations

import math
import os
import threading
import time
from typing import Any, Dict, List, Optional


class SnapDict(dict):
    """A dict whose iteration works on a snapshot: the live identity thread adds customers while the team thread iterates."""

    def __iter__(self):
        return iter(list(dict.keys(self)))

    def keys(self):
        return list(dict.keys(self))

    def values(self):
        return list(dict.values(self))

    def items(self):
        return list(dict.items(self))


class LiveIdentity(threading.Thread):
    def __init__(self, ctx, world_addr, key: str, ns: str, every_s: float = 1.0, promote_n: int = 3, promote_span_s: float = 2.0,
                 robot_gate_m: float = 0.8, client=None, body=None):
        super().__init__(daemon=True, name=f"live-identity-{ctx.robot}")
        self.ctx, self.addr, self.key, self.ns, self.every_s = ctx, tuple(world_addr or ()), key, ns, float(every_s)
        self.promote_n, self.promote_span_s, self.robot_gate_m = int(promote_n), float(promote_span_s), float(robot_gate_m)
        self.client, self.body = client, body
        self.stop_ev = threading.Event()
        self.state: Dict[str, Dict[str, Any]] = {}
        self.latency: List[Dict[str, Any]] = []
        self.stats = {"polls": 0, "tracks": 0, "promoted": 0, "known": 0, "new": 0, "rejected": 0, "demoted": 0, "robots": 0, "published": 0,
                      "errors": 0, "last_error": None}
        self._cur = None
        self.records: List[Dict[str, Any]] = []          # track record writes (provisional / validated / rejected): timing evidence
        self.demotions: List[Dict[str, Any]] = []
        self.lock = ctx.extra.setdefault("registry_lock", threading.RLock())

    # -------- setup
    def _setup(self):
        if self.client is None:
            from ....runtime.world_service import WorldClient
            self.client = WorldClient(self.addr, self.key.encode(), self.ctx.robot)
            self.client.contract = dict(getattr(self.ctx.body, "contract", {}) or {})
        if self.body is None:
            from ....memory.canvas import SharedCanvas
            from ....memory.store_neo4j import Neo4jStore
            from ..core.world import BodyAdapter
            self.body = BodyAdapter(self.client, self.ctx.robot, SharedCanvas(Neo4jStore.from_env(), self.ns))
        from .customer_memory import build_customer_memory_agent
        self.reg = self.ctx.extra["registry"]
        self.agent = build_customer_memory_agent(self.reg, llm=None, arrival_id=None, arrival_evidence=self._arrival)

    def _arrival(self, xy, others) -> Optional[str]:
        tr = self._cur or {}
        if tr.get("walked") and tr.get("walk_from"):
            wf = tr["walk_from"]
            return (f"camera track {tr.get('track_id')}: walked from ({wf[0]:.2f}, {wf[1]:.2f}) at sim {wf[2]:.1f} s to "
                    f"({float(xy[0]):.2f}, {float(xy[1]):.2f})")
        return None

    def run(self):
        try:
            self._setup()
        except Exception as e:
            self.ctx.journal("live_identity_error", reason=f"setup: {type(e).__name__}: {e}"[:300]); return
        self.ctx.journal("live_identity_started", every_s=self.every_s, promote_n=self.promote_n, promote_span_s=self.promote_span_s)
        while not self.stop_ev.wait(self.every_s):
            if self.poll() == "unsupported":
                return

    def poll(self) -> Optional[str]:
        try:
            out = self.client._call("tracks", self.ctx.robot)
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            if "unknown op" in msg:
                self.ctx.journal("live_identity_unsupported", reason=msg[:200]); return "unsupported"
            self.stats["errors"] += 1; self.stats["last_error"] = msg[:200]
            return None
        self.stats["polls"] += 1
        keys = []
        for tr in (out or {}).get("tracks") or []:
            try:
                if self.process(tr, (out or {}).get("robot_poses") or {}):
                    keys.append(tr["_key"])
            except Exception as e:                       # not acknowledged: handed out again after the lease
                self.stats["errors"] += 1; self.stats["last_error"] = f"{type(e).__name__}: {e}"[:200]
                self.ctx.journal("live_identity_error", track=tr.get("track_id"), reason=self.stats["last_error"])
        if keys:
            try:
                self.client._call("tracks_ack", self.ctx.robot, keys)
            except Exception as e:
                self.stats["errors"] += 1; self.stats["last_error"] = f"ack: {type(e).__name__}: {e}"[:200]
        return None

    # -------- shared-memory records
    def _track_record(self, tid: str, tr: Dict[str, Any], state: str, cid: Optional[str] = None) -> None:
        """The track's own record in shared memory, distinct from any customer and never actionable: entity track_<id> (type
        person_track), track_state(track, provisional|validated|rejected|robot) and tentative_seat(track, table|none) with the
        camera position, provenance, validation state and frame time. Nothing that offers or delivers orders reads these
        predicates (orders need a present registry customer; delivery needs a current sitting_at). The same record is updated in
        place: the previous state / seat fact is closed when it changes; identified_as(track, customer) links it on promotion."""
        st = self.state[tid]
        val = tr.get("validation") or {}
        xy = [round(float(tr["xy"][0]), 2), round(float(tr["xy"][1]), 2)]
        seat = tr.get("table") or "none"
        key = (state, seat, val.get("state") or "pending")
        moved = st.get("rec_xy") is None or math.dist(st["rec_xy"], xy) > 0.4
        if st.get("rec_key") == key and not moved:
            return
        g = self.body.canvas.g
        now = time.time()
        ent = f"track_{tid}"
        if st.get("rec_key") is None:
            self.body.ingest({"entities": [{"id": ent, "type": "person_track", "label": f"camera track {tid} (anonymous, not a customer)"}],
                              "evidence": [], "source": "perception"}, [])
        ev = [f"provenance:go2_camera_agent:{tid}", f"validation:{val.get('state') or 'pending'}", f"frame_sim_t:{tr.get('t_sim_last')}",
              f"observed_position:{xy[0]:.2f},{xy[1]:.2f} std={float(tr.get('std') or 0.3):.2f} t_sim={tr.get('t_sim_last')}",
              f"posture:{tr.get('posture')} ({str(tr.get('posture_source'))[:60]})", "actionable:false"]
        ctx_ = {"actionable": False, "track": tid, "validation": val.get("state") or "pending", "frame_sim_t": tr.get("t_sim_last"),
                "position": xy, "provenance": f"go2_camera_agent:{tid}"}
        for pred, obj in (("track_state", state), ("tentative_seat", seat)):
            old = (st.get("rec_ids") or {}).get(pred)
            if old and old in g.facts and g.facts[old].valid_to is None and g.facts[old].obj == obj and pred == "tentative_seat" and not moved:
                continue
            if old:
                g.retract(old, now)
            f = g.assert_fact(ent, pred, obj, now, observer=self.ctx.robot, confidence=0.9 if val.get("state") == "confirmed" else 0.5,
                              source="perception", capability_context=ctx_, evidence=ev)
            st.setdefault("rec_ids", {})[pred] = f.id
        if cid and not st.get("linked") == cid:
            g.assert_fact(ent, "identified_as", cid, now, observer=self.ctx.robot, confidence=0.9 if val.get("state") == "confirmed" else 0.6,
                          source="perception", capability_context=ctx_, evidence=ev)
            st["linked"] = cid
        first = st.get("rec_key") is None
        st["rec_key"], st["rec_xy"] = key, xy
        self.records.append({"track": tid, "state": state, "seat": seat, "validation": key[2], "wall": round(now, 3),
                             "frame_sim_t": tr.get("t_sim_last"), "first": first})

    def _customer_fact(self, tid, st, tr, cid) -> None:
        """sitting_at / located_near for the customer, live. A changed place closes the previous fact of this track (located_near
        is not functional); the same place with a new validation state updates the SAME fact (confidence, provenance)."""
        val = tr.get("validation") or {}
        xy = [float(tr["xy"][0]), float(tr["xy"][1])]
        table = self._held_table(st, tr, xy)
        pred = "sitting_at" if tr.get("posture") == "sitting" and table else "located_near"
        obj = table or "cafe"
        vstate = val.get("state") or "pending"
        pub = (pred, obj, vstate)
        if st.get("pub") == pub and st.get("pub_xy") and math.dist(st["pub_xy"], xy) < 0.4:
            return                                       # nothing new: the remembered fact stands
        g = self.body.canvas.g
        now = time.time()
        conf = 0.9 if vstate == "confirmed" else 0.6
        how = "Cosmos confirmed a person" if vstate == "confirmed" else (st.get("how") or "consistent camera sightings")
        prov = f"go2_camera_agent:{tid} -> go2_customer_memory:{cid}"
        f = {"subject": cid, "predicate": pred, "obj": obj, "source": "perception", "observer": self.ctx.robot, "t": now,
             "t_sim": tr.get("t_sim_last"), "position": [xy[0], xy[1], 0.7], "position_std": float(tr.get("std") or 0.3),
             "sensor": "go2 head D435i camera agent (SAM 3 + depth track, Cosmos validation); identity by go2_customer_memory (live)",
             "provenance": prov}
        ev = [f"confidence:{conf:.2f}", f"validation:{vstate}", f"identity:{how}", f"provenance:{prov}",
              f"posture_source:{str(tr.get('posture_source'))[:80]}", f"table_source:{str(tr.get('table_source'))[:120]}",
              f"frame_sim_t:{tr.get('t_sim_last')}",
              f"observed_position:{xy[0]:.2f},{xy[1]:.2f} std={f['position_std']:.2f} t_sim={tr.get('t_sim_last')}"]
        ent = {"id": cid, "type": "person", "label": (self.reg.customers[cid].get("appearance") or cid)[:80]}
        prev = st.get("pub")
        old = st.get("cust_fact")
        same_place = bool(old and prev and (prev[0], prev[1]) == (pred, obj) and old in g.facts and g.facts[old].valid_to is None)
        if old and prev and not same_place and old in g.facts and g.facts[old].valid_to is None:
            g.retract(old, now)                          # another place: the previous fact of this track ends now
        if same_place and pred not in ("sitting_at",):
            # same place, new validation (located_near is not functional, a second assert would add a second open fact):
            # the SAME fact carries the new validation, confidence and provenance
            fo = g.facts[old]
            fo.confidence = max(float(fo.confidence or 0.0), conf)
            for k_, v_ in (("validation", vstate), ("identity", how), ("confidence", conf), ("frame_sim_t", tr.get("t_sim_last")), ("provenance", prov)):
                try:
                    g.mark_fact(old, k_, v_)
                except Exception:
                    pass
            st["pub"], st["pub_xy"] = pub, xy
            self.stats["published"] += 1
            self.ctx.journal("customer_live_fact", track=tid, customer=cid, fact=[pred, cid, obj], confidence=conf, validation=vstate,
                             frame_sim_t=tr.get("t_sim_last"), first=False, fact_id=old, updated_in_place=True)
            return
        # the measured position first, then the location fact: a position that moved closes the old location fact in memory;
        # written after it, the new sitting_at stays the current one
        self.body.ingest({"entities": [ent], "evidence": [], "source": "perception"}, [])
        self.body.store_position(f, now, ev)
        fact = g.assert_fact(cid, pred, obj, now, observer=self.ctx.robot, confidence=conf, source="perception",
                             capability_context={"provenance": prov, "validation": vstate, "identity": how, "frame_sim_t": tr.get("t_sim_last"),
                                                 "confidence": conf, "track": tid}, evidence=ev)
        for k_, v_ in (("validation", vstate), ("identity", how), ("confidence", conf), ("frame_sim_t", tr.get("t_sim_last")), ("provenance", prov)):
            try:
                g.mark_fact(fact.id, k_, v_)             # an extended (same place) fact carries the new validation and provenance
            except Exception:
                pass
        first = prev is None
        st["pub"], st["pub_xy"], st["cust_fact"] = pub, xy, fact.id
        if pred == "sitting_at" and getattr(self.ctx, "store", None) is not None and os.environ.get("CROSSBOT_GO2_CUSTOMER_AT_SYNC", "1") != "0":
            # F8-6: a live seat change moves customer_at with sitting_at (it was only rewritten at survey ends)
            from .customer_memory import sync_customer_at
            try:
                sync_customer_at(g, cid, self.reg.customers[cid], obj, self.ctx.robot, journal=self.ctx.journal,
                                 put=lambda v, k=f"go2:at:{cid}": self.ctx.store.put(("world",), k, v))
                self.reg.save()
            except Exception as e:
                self.ctx.journal("customer_at_sync_error", customer=cid, error=f"{type(e).__name__}: {e}")
        self.stats["published"] += 1
        if first:
            self.latency.append({"track": tid, "customer": cid, "predicate": pred, "obj": obj, "frame_sim_t_first": tr.get("t_sim_first"),
                                 "validated_sim_t": val.get("t_sim"), "fact_frame_sim_t": tr.get("t_sim_last"), "written_wall": round(now, 3),
                                 "validation": vstate})
        self.ctx.journal("customer_live_fact", track=tid, customer=cid, fact=[pred, cid, obj], confidence=conf, validation=vstate,
                         frame_sim_t=tr.get("t_sim_last"), first=first, fact_id=fact.id)

    @staticmethod
    def _held_table(st, tr, xy):
        """The track's table, held while the person stays put: a frame whose per-frame assignment drops the table at a seat
        boundary (jitter, ambiguity margin) does not move a still customer off their table; moving > 0.6 m or walking does."""
        if tr.get("table"):
            return tr["table"]
        prev = st.get("pub")
        if prev and prev[1] != "cafe" and st.get("pub_xy") and math.dist(st["pub_xy"], xy) < 0.6 and tr.get("motion") != "walking":
            return prev[1]
        return None

    def _demote(self, tid, st, tr, val) -> bool:
        """Cosmos rejected a track after it had been confirmed and promoted (a later re-validation; promotion itself needs a
        confirmation since the review of 4bec569). A customer this
        track created is no longer present (status rejected: never offered an order) and its location fact is closed (never a
        delivery target); a remembered customer the track had matched is detached from it, not changed."""
        now = time.time()
        with self.lock:
            cid = st["cid"]
            c = self.reg.customers.get(cid) or {}
            if st.get("decision_new"):
                c.update({"status": "rejected", "rejected_why": f"Cosmos: {str(val.get('why'))[:120]}", "rejected_wall": now})
                g = self.body.canvas.g
                for fid in [st.get("cust_fact")] + [f.id for f in g.facts.values() if f.subject == cid and f.valid_to is None
                                                    and f.predicate in ("sitting_at", "located_near")]:
                    if fid and fid in g.facts and g.facts[fid].valid_to is None:
                        g.retract(fid, now)
                action = "customer rejected, location fact closed"
            else:
                c["live_tracks"] = [x for x in (c.get("live_tracks") or []) if x != tid]
                action = "track detached from the remembered customer (customer unchanged)"
            self.reg.save()
        st.update({"status": "rejected_after_promotion", "demoted": True})
        self.stats["demoted"] = self.stats.get("demoted", 0) + 1
        self._track_record(tid, tr, "rejected", None)
        self.ctx.journal("customer_live_rejected", track=tid, customer=cid, action=action, why=val.get("why"), validated_sim_t=val.get("t_sim"))
        self.demotions.append({"track": tid, "customer": cid, "action": action, "wall": round(now, 3), "validated_sim_t": val.get("t_sim")})
        return True

    # -------- one track version
    def process(self, tr: Dict[str, Any], robot_poses: Dict[str, Any]) -> bool:
        self.stats["tracks"] += 1
        tid = str(tr.get("track_id"))
        st = self.state.setdefault(tid, {"cid": None, "status": "provisional", "first_wall": time.time()})
        xy = [float(tr["xy"][0]), float(tr["xy"][1])]
        val = tr.get("validation") or {}
        vstate = val.get("state") or "pending"
        near_r = [r for r, p in (robot_poses or {}).items() if math.dist(xy, p[:2]) < self.robot_gate_m]
        if near_r and st["cid"] is not None:          # a customer's track next to a robot: never move the customer onto the robot
            self.ctx.journal("live_track_near_robot", track=tid, customer=st["cid"], robot=near_r[0], xy=xy)
            return True
        if near_r and st["cid"] is None:
            if st["status"] != "robot":
                st["status"] = "robot"; self.stats["robots"] += 1
                self.ctx.journal("live_track_is_robot", track=tid, robot=near_r[0], xy=xy)
            self._track_record(tid, tr, "robot")
            return True
        if vstate == "rejected":
            if st["cid"] is not None and not st.get("demoted"):
                return self._demote(tid, st, tr, val)  # promoted on a confirmation, then a later Cosmos answer said no
            if st["status"] not in ("rejected", "rejected_after_promotion"):
                st["status"] = "rejected"; self.stats["rejected"] += 1
                self.ctx.journal("live_track_rejected", track=tid, why=val.get("why"))
            self._track_record(tid, tr, "rejected")
            return True
        if st.get("demoted") and vstate != "confirmed":
            self._track_record(tid, tr, "rejected")      # stays out until Cosmos confirms it again
            return True
        if st["cid"] is None and tr.get("motion") == "walking":
            # a walking person is not associated by position (a passer-by near a seated customer would take their identity):
            # provisional until still; their sightings are in memory meanwhile (sees_person)
            if st["status"] != "provisional_walking":
                st["status"] = "provisional_walking"
                self.ctx.journal("customer_provisional", track=tid, xy=xy, motion="walking", frame_sim_t=tr.get("t_sim_first"))
            self._track_record(tid, tr, "provisional")
            return True
        confirmed = vstate == "confirmed"
        if not confirmed:
            # coordinator review of 4bec569: an unconfirmed track (pending, unclear, error) never writes the canonical registry
            # or a customer's location fact, for a new OR a remembered customer: its position and tentative seat live only on the
            # non-actionable track record until Cosmos confirms it is a person
            if st["status"] != "provisional_logged":
                st["status"] = "provisional_logged"
                self.ctx.journal("customer_provisional", track=tid, xy=xy, n_obs=tr.get("n_obs"), consistent=bool(tr.get("consistent")),
                                 frame_sim_t=tr.get("t_sim_first"), validation=vstate)
            self._track_record(tid, tr, "provisional")
            return True
        now = time.time()
        with self.lock:
            if st["cid"] is None:
                det = {"k": tid, "xy": xy, "table": tr.get("table"), "seat": tr.get("nearest_seat"), "posture": tr.get("posture"),
                       "appearance": val.get("appearance"), "t_sim": tr.get("t_sim_last"),
                       "seen_by": f"{self.ctx.robot} camera agent track {tid}"}
                self._cur = tr
                try:
                    res = self.agent.invoke({"detections": [det], "visible": [], "regions": [], "t": round(now, 2)})
                finally:
                    self._cur = None
                d0 = (res.get("decisions") or [{}])[0]
                if not d0.get("id"):
                    return False
                st["cid"], st["status"] = d0["id"], "validated"
                st["how"] = "Cosmos confirmed a person"
                known = d0.get("decision") == "known"
                st["decision_new"] = not known
                self.stats["promoted"] += 1; self.stats["known" if known else "new"] += 1
                self.ctx.journal("customer_live", track=tid, customer=st["cid"], decision=d0.get("decision"), how=st["how"],
                                 frame_sim_t_first=tr.get("t_sim_first"), validated_sim_t=val.get("t_sim"))
            cid = st["cid"]
            c = self.reg.customers.get(cid)
            if c is None:
                return False
            if st.get("demoted"):                          # Cosmos confirmed it after all: back to present
                st["demoted"] = False
                self.ctx.journal("customer_live_restored", track=tid, customer=cid)
            c.update({"xy": [round(v, 3) for v in xy], "table": self._held_table(st, tr, xy), "seat": tr.get("nearest_seat"), "posture": tr.get("posture"),
                      "status": "present", "misses": 0, "registered_live": True, "last_seen_wall": now,
                      # a customer this track created carries its validation (no order until confirmed); a remembered
                      # customer the track matched keeps its own unless Cosmos now confirms
                      "live_validation": vstate if (st.get("decision_new") or vstate == "confirmed") else c.get("live_validation")})
            if val.get("appearance") and not c.get("appearance"):
                c["appearance"] = val["appearance"]
            if tr.get("t_sim_last") is not None and float(tr["t_sim_last"]) >= float(c.get("last_seen_sim") or -1.0):
                c["last_seen_sim"], c["last_seen_by"] = float(tr["t_sim_last"]), f"{self.ctx.robot} camera agent track {tid}"
            c["live_tracks"] = sorted(set(c.get("live_tracks") or []) | {tid})[-10:]
            self.reg.save()
        self._track_record(tid, tr, "validated", cid)
        self._customer_fact(tid, st, tr, cid)
        return True


def live_threads(ctx, world_addr, key: str, ns: str) -> list:
    """Team-process threads the core starts beside the sighting pump (live backend only)."""
    import os
    if os.environ.get("CROSSBOT_GO2_LIVE_IDENTITY", "1") == "0":
        return []
    return [LiveIdentity(ctx, world_addr, key, ns, every_s=float(os.environ.get("CROSSBOT_GO2_LIVE_IDENTITY_EVERY_S", "1.0")))]
