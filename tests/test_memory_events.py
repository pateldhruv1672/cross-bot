"""Shared event memory / task handover (crossbot/memory/events.py). The in-memory backend runs everywhere; the same
scenarios run against the disposable Neo4j test container (:7688) when it is up, including separate OS processes."""
import json, os, subprocess, sys, textwrap, threading, time, uuid
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest
from crossbot.memory.events import EventLog, LocalCursor, EventConsumer, TransitionRefused, TERMINAL
from crossbot.memory.graph import MemoryGraph

ENV = os.path.expanduser(os.environ.get("CROSSBOT_NEO4J_TEST_ENV", "~/.config/crossbot/neo4j-test.env"))
PRE = {"preconditions_checked": [{"atom": "on(tray_1, handover_spot)", "fact_ids": ["f1"], "age_s": 2.0}], "checked_at": 0}


class Clock:
    def __init__(self, t=1_794_470_000.0):
        self.t = t

    def __call__(self):
        return self.t


def mem_log(**kw):
    c = Clock()
    return EventLog(None, "shared", clock=c, **kw), c


def _neo_store():
    if not os.path.exists(ENV):
        return None
    from crossbot.memory.store_neo4j import Neo4jStore
    try:
        s = Neo4jStore.from_env(ENV)
        if ":7688" not in s.uri:
            return None
        s.run("RETURN 1"); s.ensure_schema()
        return s
    except Exception:
        return None


@pytest.fixture(scope="module")
def store():
    s = _neo_store()
    if s is None:
        pytest.skip("Neo4j test container not running (tools/memory/neo4j_service.sh test-start)")
    yield s
    s.close()


@pytest.fixture
def ns(store):
    n = f"test:{uuid.uuid4().hex[:8]}"
    yield n
    store.wipe_namespace(n)


# ---------------------------------------------------------------- state machine (in-memory backend)
def test_offer_claim_accept_progress_complete():
    log, clk = mem_log()
    r = log.offer("deliver_1", "deliver_tray", "xarm", payload={"skill": "carry_tray"}, required_capabilities=["carry_tray", "navigate"])
    assert r["seq"] == 1 and log.get("deliver_1")["status"] == "offered"
    c = log.claim("deliver_1", "g1", ["carry_tray", "navigate", "walk"], lease_s=30)
    tok = c["token"]
    assert log.get("deliver_1")["claimed_by"] == "g1" and log.get("deliver_1")["lease_until"] == clk.t + 30
    log.accept("deliver_1", "g1", tok, PRE)
    clk.t += 10
    log.progress("deliver_1", "g1", tok, note="walking")
    assert log.get("deliver_1")["status"] == "in_progress" and log.get("deliver_1")["lease_until"] == clk.t + 60
    log.complete("deliver_1", "g1", tok, outcome={"delivered_to": "cust_1"}, evidence=["fact_delivered_1"])
    t = log.get("deliver_1")
    assert t["status"] == "completed" and [e["kind"] for e in log.history("deliver_1")] == ["offer", "claim", "accept", "progress", "complete"]
    assert log.history("deliver_1")[2]["payload"] == PRE                          # verified preconditions persisted


def test_refusals_are_typed_and_write_nothing():
    log, _ = mem_log()
    log.offer("t1", "deliver_tray", "xarm", required_capabilities=["carry_tray"])
    n = len(log.history("t1"))
    with pytest.raises(TransitionRefused, match="missing capabilities"):
        log.claim("t1", "go2", ["navigate"])
    tok = log.claim("t1", "g1", ["carry_tray"])["token"]
    with pytest.raises(TransitionRefused, match="accept only from claimed|current claimant"):
        log.complete("t1", "xarm", tok, evidence=["f"])                          # the producer can never complete it
    with pytest.raises(TransitionRefused, match="after accept"):
        log.complete("t1", "g1", tok, evidence=["f"])                            # out of order: complete before accept
    log.accept("t1", "g1", tok, PRE)
    with pytest.raises(TransitionRefused, match="evidence"):
        log.complete("t1", "g1", tok, evidence=[])
    with pytest.raises(TransitionRefused, match="stale or foreign"):
        log.complete("t1", "g1", "t1#999", evidence=["f"])
    with pytest.raises(TransitionRefused, match="update only while offered"):
        log.update("t1", "xarm", payload={"x": 1})
    with pytest.raises(TransitionRefused, match="only the producer"):
        log.cancel("t1", "g1")
    assert len(log.history("t1")) == n + 2                                        # claim + accept only


def test_duplicate_delivery_is_idempotent():
    log, _ = mem_log()
    a = log.offer("t1", "k", "xarm", event_id="cup_ready#7")
    b = log.offer("t1", "k", "xarm", event_id="cup_ready#7")
    assert b["duplicate"] and b["seq"] == a["seq"] and len(log.history("t1")) == 1
    c1 = log.claim("t1", "g1", [], event_id="g1-claim-1")
    c2 = log.claim("t1", "g1", [], event_id="g1-claim-1")                       # same event re-delivered
    c3 = log.claim("t1", "g1", [])                                               # restart: no stored event id
    assert c2["duplicate"] and c1["token"] == c2["token"] == c3["token"] and c3["already"]
    assert [e["kind"] for e in log.history("t1")] == ["offer", "claim"]


def test_concurrent_claims_one_winner_memory():
    log, _ = mem_log()
    log.offer("t1", "k", "xarm")
    wins, errs = [], []

    def go(i):
        try:
            wins.append((f"r{i}", log.claim("t1", f"r{i}", [])["token"]))
        except TransitionRefused as e:
            errs.append(e.reason)
    th = [threading.Thread(target=go, args=(i,)) for i in range(8)]
    [t.start() for t in th]; [t.join() for t in th]
    assert len(wins) == 1 and len(errs) == 7 and log.get("t1")["claimed_by"] == wins[0][0]


def test_lease_expiry_takeover_and_fencing():
    log, clk = mem_log()
    log.offer("t1", "deliver_tray", "xarm", required_capabilities=["carry_tray"])
    old = log.claim("t1", "g1", ["carry_tray"], lease_s=5)["token"]
    log.accept("t1", "g1", old, PRE, lease_s=5)
    with pytest.raises(TransitionRefused):
        log.claim("t1", "g1b", ["carry_tray"])                                   # lease still valid
    clk.t += 6                                                                    # g1 died
    assert log.get("t1")["status"] == "offered"                                   # lease_expired materialised
    kinds = [e["kind"] for e in log.history("t1")]
    assert kinds[-1] == "lease_expired" and log.history("t1")[-1]["expired_claim_of"] == "g1"
    new = log.claim("t1", "g1b", ["carry_tray"])["token"]
    assert new != old
    log.accept("t1", "g1b", new, {"preconditions_checked": [{"atom": "fresh(cust_1)", "fact_ids": ["f9"], "age_s": 0.5}], "checked_at": clk.t})
    with pytest.raises(TransitionRefused, match="stale or foreign"):
        log.complete("t1", "g1", old, evidence=["f"])                            # the old claimant woke up: fenced
    log.complete("t1", "g1b", new, evidence=["f2"])
    assert log.get("t1")["status"] == "completed"


def test_release_reopens_with_new_token():
    log, _ = mem_log()
    log.offer("t1", "k", "xarm")
    tok = log.claim("t1", "g1", [])["token"]
    log.release("t1", "g1", tok, reason="battery low")
    t = log.get("t1")
    assert t["status"] == "offered" and t["claimed_by"] is None
    tok2 = log.claim("t1", "g1b", [])["token"]
    assert tok2 != tok


def test_reject_targeted_vs_capability_addressed():
    log, _ = mem_log()
    log.offer("open", "deliver_tray", "xarm", required_capabilities=["carry_tray"])
    log.offer("fixed", "deliver_tray", "xarm", recipient="g1")
    log.reject("open", "g1", "tray not verified", capabilities=["carry_tray"])
    assert log.get("open")["status"] == "offered" and log.get("open")["rejected_by"] == ["g1"]
    assert [e["kind"] for e in log.poll("g1", ["carry_tray"]) if e["task_id"] == "open"] == []   # no longer offered to g1
    with pytest.raises(TransitionRefused, match="you rejected"):
        log.claim("open", "g1", ["carry_tray"])
    tok = log.claim("open", "g1b", ["carry_tray"])["token"]                       # still open for another capable robot
    log.reject("open", "g1b", "customer moved", token=tok)                        # reject from claimed -> back on offer
    assert log.get("open")["status"] == "offered" and log.get("open")["rejected_by"] == ["g1", "g1b"]
    log.reject("fixed", "g1", "unsafe")
    assert log.get("fixed")["status"] == "rejected"
    xa = [e["kind"] for e in log.poll("xarm", [])]
    assert xa.count("reject") == 3                                                # the producer sees every refusal
    log.update("open", "xarm", payload={"note": "customer at seat 3"})            # producer update clears rejected_by
    assert log.get("open")["rejected_by"] == [] and log.get("open")["version"] > 1


def test_expiry_cancel_supersede():
    log, clk = mem_log()
    log.offer("t1", "k", "xarm", expires_in_s=10)
    clk.t += 11
    assert log.get("t1")["status"] == "expired"
    log.offer("t2", "k", "xarm")
    log.cancel("t2", "xarm", reason="customer left")
    log.offer("t3", "k", "xarm", supersedes="t2")
    assert log.get("t2")["status"] == "cancelled" and log.get("t3")["supersedes"] == "t2"
    with pytest.raises(TransitionRefused):
        log.offer("t4", "k", "xarm", supersedes="nope")
    assert set(t["status"] for t in log.tasks(statuses=TERMINAL)) == {"expired", "cancelled"}


def test_poll_audience_and_notices():
    log, _ = mem_log()
    log.offer("t1", "deliver_tray", "xarm", required_capabilities=["carry_tray"])
    log.offer("t2", "survey", "xarm", recipient="go2")
    n = log.publish("cup_ready", "xarm", payload={"cup": "cup_1"}, event_id="xarm:cup_ready:cup_1", task_id="t1")
    assert log.publish("cup_ready", "xarm", payload={"cup": "cup_1"}, event_id="xarm:cup_ready:cup_1", task_id="t1")["duplicate"]
    assert log.get("t1")["status"] == "offered"                                   # a notice changes no task state
    g1 = [(e["task_id"], e["kind"]) for e in log.poll("g1", ["carry_tray", "navigate"])]
    go2 = [(e["task_id"], e["kind"]) for e in log.poll("go2", ["navigate"])]
    assert g1 == [("t1", "offer"), ("t1", "cup_ready")] and go2 == [("t2", "offer"), ("t1", "cup_ready")]
    seqs = [e["seq"] for e in log.poll("xarm", [], include_all=True)]
    assert seqs == sorted(seqs) == list(range(1, 4)) and n["seq"] == 3
    with pytest.raises(TransitionRefused):
        log.publish("claim", "xarm")


def test_validator_and_refs():
    g = MemoryGraph()
    g.add_entity("tray_1", "object", "tray")
    v = lambda kind, payload, refs: None if "skill" in payload else "missing skill"
    log = EventLog(None, "shared", validator=v, entity_exists=lambda e: e in g.entities)
    with pytest.raises(TransitionRefused, match="missing skill"):
        log.offer("t1", "deliver_tray", "xarm", payload={})
    with pytest.raises(TransitionRefused, match="not an entity"):
        log.offer("t1", "deliver_tray", "xarm", payload={"skill": "carry"}, refs=["ghost"])
    assert log.offer("t1", "deliver_tray", "xarm", payload={"skill": "carry"}, refs=["tray_1"])["accepted"]


def test_local_cursor_restart_no_double_execution(tmp_path):
    log, _ = mem_log()
    for i in range(5):
        log.offer(f"t{i}", "k", "xarm")
    done = []

    def handler(ev, task):
        if ev["kind"] == "offer" and task["status"] == "offered":
            try:
                tok = log.claim(ev["task_id"], "g1", [])["token"]
                done.append(ev["task_id"])
            except TransitionRefused:
                pass

    path = str(tmp_path / "g1_cursor.json")
    c = EventConsumer(log, "g1", [], LocalCursor(path), handler)
    evs = log.poll("g1", [], 0, limit=2)
    for ev in evs:                                                                # crash after handling, before marking
        handler(ev, log.get(ev["task_id"]))
    c2 = EventConsumer(log, "g1", [], LocalCursor(path), handler)                # restart: cursor still at 0
    c2.run_once()
    assert sorted(set(done)) == [f"t{i}" for i in range(5)] and len(done) == 5   # re-delivered, claims idempotent, no double work
    c3 = EventConsumer(log, "g1", [], LocalCursor(path), handler)
    assert c3.cursor.after_seq > 0 and c3.run_once() == 0
    assert all(log.get(f"t{i}")["claimed_by"] == "g1" for i in range(5))


def test_fact_extend_records_last_confirmed():
    g = MemoryGraph()
    for e in ("cust_1", "seat_3"):
        g.add_entity(e, "object", e)
    f = g.assert_fact("cust_1", "sitting_at", "seat_3", 100.0, observer="go2")
    g.assert_fact("cust_1", "sitting_at", "seat_3", 160.0, observer="go2")
    g.assert_fact("cust_1", "sitting_at", "seat_3", 130.0, observer="g1")         # late re-observation keeps the max
    assert f.valid_from == 100.0 and f.capability_context["last_confirmed"] == 160.0


# ---------------------------------------------------------------- Neo4j
def test_neo4j_state_machine_and_db_time(store, ns):
    log = EventLog(store, ns)
    log.offer("t1", "deliver_tray", "xarm", payload={"skill": "carry_tray"}, required_capabilities=["carry_tray"])
    tok = log.claim("t1", "g1", ["carry_tray"], lease_s=30)["token"]
    t = log.get("t1")
    assert abs(t["lease_until"] - (log.now() + 30)) < 5                           # database time
    log.accept("t1", "g1", tok, PRE)
    log.complete("t1", "g1", tok, outcome={"ok": True}, evidence=["f1"])
    h = log.history("t1")
    assert [e["kind"] for e in h] == ["offer", "claim", "accept", "complete"] and h[2]["payload"] == PRE
    assert store.run("MATCH (t:LedgerTask {ns:$ns, id:'t1'})-[:HAS_EVENT]->(e:TaskEvent) RETURN count(e) AS n", ns=ns)[0]["n"] == 4
    with pytest.raises(TransitionRefused):
        log.complete("t1", "g1", tok, evidence=["f1"], event_id="different")     # already completed


def test_neo4j_duplicates_concurrency_and_seq_order(store, ns):
    from crossbot.memory.store_neo4j import Neo4jStore
    log = EventLog(store, ns)
    log.offer("t1", "k", "xarm", event_id="cup_ready#1")
    assert log.offer("t1", "k", "xarm", event_id="cup_ready#1")["duplicate"]
    stores = [Neo4jStore.from_env(ENV) for _ in range(8)]
    wins, errs = [], []

    def go(i):
        try:
            wins.append(EventLog(stores[i], ns).claim("t1", f"r{i}", [])["token"])
        except TransitionRefused as e:
            errs.append(e.reason)
    th = [threading.Thread(target=go, args=(i,)) for i in range(8)]
    [t.start() for t in th]; [t.join() for t in th]
    assert len(wins) == 1 and len(errs) == 7

    def pub(i):
        EventLog(stores[i], ns).publish("ping", f"r{i}", event_id=f"ping{i}")
    th = [threading.Thread(target=pub, args=(i,)) for i in range(8)]
    [t.start() for t in th]; [t.join() for t in th]
    for s in stores:
        s.close()
    seqs = [e["seq"] for e in log.poll("x", [], include_all=True)]
    assert seqs == list(range(1, len(seqs) + 1)) and len(seqs) == 10             # offer, claim, 8 pings: dense, ordered


def test_neo4j_lease_expiry_reject_and_notice(store, ns):
    store.run("MERGE (e:Entity {ns:$ns, id:'tray_1'}) SET e.type='object', e.label='tray'", ns=ns)
    log = EventLog(store, ns)
    log.offer("t1", "deliver_tray", "xarm", required_capabilities=["carry_tray"], refs=["tray_1"])
    tok = log.claim("t1", "g1", ["carry_tray"], lease_s=0.5)["token"]
    time.sleep(1.2)
    assert log.get("t1")["status"] == "offered"
    assert store.run("MATCH (e:TaskEvent {ns:$ns, kind:'lease_expired'}) RETURN count(e) AS n", ns=ns)[0]["n"] == 1
    log.sweep()
    assert store.run("MATCH (e:TaskEvent {ns:$ns, kind:'lease_expired'}) RETURN count(e) AS n", ns=ns)[0]["n"] == 1   # idempotent
    with pytest.raises(TransitionRefused):
        log.accept("t1", "g1", tok, PRE)
    log.reject("t1", "g1", "tray tilted", capabilities=["carry_tray"])
    assert [e["kind"] for e in log.poll("g1", ["carry_tray"])].count("offer") == 0  # not re-offered to the rejecter
    assert store.run("MATCH (:TaskEvent {ns:$ns, kind:'offer'})-[:ABOUT]->(:Entity {id:'tray_1'}) RETURN count(*) AS n", ns=ns)[0]["n"] == 1
    n = log.publish("tray_ready", "xarm", refs=["tray_1"], event_id="tray_ready#1", task_id="t1")
    assert n["seq"] > 0 and log.get("t1")["status"] == "offered"
    assert [e["kind"] for e in log.poll("xarm", [])][-1] == "tray_ready"


def test_neo4j_separate_processes_sender_exit_and_recipient_restart(store, ns, tmp_path):
    """Producer process offers and exits; recipient process handles it, crashes before marking its cursor, restarts
    as a new process and finishes without double execution."""
    root = os.path.join(os.path.dirname(__file__), "..")
    env = dict(os.environ, PYTHONPATH=root, CROSSBOT_NS=ns, CROSSBOT_ENV=ENV, CURSOR=str(tmp_path / "g1.json"))
    env.pop("PYTHONHASHSEED", None)
    producer = textwrap.dedent("""
        import os
        from crossbot.memory.store_neo4j import Neo4jStore
        from crossbot.memory.events import EventLog
        log = EventLog(Neo4jStore.from_env(os.environ['CROSSBOT_ENV']), os.environ['CROSSBOT_NS'])
        for i in range(3):
            log.offer(f'deliver_{i}', 'deliver_tray', 'xarm', required_capabilities=['carry_tray'], event_id=f'xarm:offer:{i}')
        print('producer exits')
    """)
    recipient = textwrap.dedent("""
        import os, sys
        from crossbot.memory.store_neo4j import Neo4jStore
        from crossbot.memory.events import EventLog, LocalCursor, EventConsumer, TransitionRefused
        log = EventLog(Neo4jStore.from_env(os.environ['CROSSBOT_ENV']), os.environ['CROSSBOT_NS'])
        crash_after = int(sys.argv[1])
        handled = []
        def handler(ev, task):
            if ev['kind'] != 'offer' or task['status'] != 'offered' and task.get('claimed_by') != 'g1':
                return
            r = log.claim(ev['task_id'], 'g1', ['carry_tray'], event_id='g1:claim:' + ev['task_id'])
            tok = r['token']
            if log.get(ev['task_id'])['status'] == 'claimed':
                log.accept(ev['task_id'], 'g1', tok, {'preconditions_checked': [{'atom': 'ok', 'fact_ids': ['f'], 'age_s': 0}]})
            if log.get(ev['task_id'])['status'] == 'accepted':
                log.complete(ev['task_id'], 'g1', tok, outcome={'by': os.getpid()}, evidence=['f_done'])
            handled.append(ev['task_id'])
            if len(handled) >= crash_after:
                os._exit(3)                       # crash after doing the work, before the cursor is marked
        c = EventConsumer(log, 'g1', ['carry_tray'], LocalCursor(os.environ['CURSOR']), handler)
        c.run_once()
        print('handled', handled)
    """)
    p = subprocess.run([sys.executable, "-c", producer], env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    r1 = subprocess.run([sys.executable, "-c", recipient, "2"], env=env, capture_output=True, text=True, timeout=120)
    assert r1.returncode == 3, r1.stderr                                          # crashed mid-stream
    r2 = subprocess.run([sys.executable, "-c", recipient, "99"], env=env, capture_output=True, text=True, timeout=120)
    assert r2.returncode == 0, r2.stderr
    log = EventLog(store, ns)
    for i in range(3):
        kinds = [e["kind"] for e in log.history(f"deliver_{i}")]
        assert kinds == ["offer", "claim", "accept", "complete"], (i, kinds)      # exactly once each despite re-delivery
        assert log.get(f"deliver_{i}")["status"] == "completed"
    cur = json.load(open(env["CURSOR"]))
    assert cur["after_seq"] == max(e["seq"] for e in log.poll("g1", ["carry_tray"], include_all=True) if e["kind"] == "offer")
