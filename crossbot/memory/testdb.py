"""Disposable Neo4j test database for tests and benchmarks: never the shared canvas.

Each agent/workstream runs its OWN disposable container (tools/memory/neo4j_service.sh test-start with
CROSSBOT_NEO4J_TEST_NAME / CROSSBOT_NEO4J_TEST_PORT) and stops only its own. Tests find it through:

  CROSSBOT_NEO4J_TEST_ENV   credentials file written by test-start (default ~/.config/crossbot/neo4j-test.env;
                            a named container writes ~/.config/crossbot/<name>.env)
  CROSSBOT_NEO4J_TEST_URI   optional bolt URI overriding the file's NEO4J_URI (password still from the file)

The file is parsed directly (NEO4J_* shell variables, which may point at the shared server, are ignored). A URI on the
shared port 7687, or equal to the shared server's URI in ~/.config/crossbot/neo4j.env, is refused unless
CROSSBOT_NEO4J_TEST_ALLOW_ANY=1.
"""
from __future__ import annotations
import os
from typing import Dict, Optional
from urllib.parse import urlparse

SHARED_PORT = 7687
DEFAULT_ENV = "~/.config/crossbot/neo4j-test.env"
SHARED_ENV = "~/.config/crossbot/neo4j.env"


class TestDBUnavailable(RuntimeError):
    """No disposable test database configured or reachable (tests skip on this)."""
    __test__ = False   # not a pytest test class


def _parse(path: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1); out[k.strip()] = v.strip()
    return out


def env_path() -> str:
    return os.path.expanduser(os.environ.get("CROSSBOT_NEO4J_TEST_ENV", DEFAULT_ENV))


def _hostport(uri: str):
    u = urlparse(uri)
    return (u.hostname or "").lower(), u.port or SHARED_PORT


def is_disposable(uri: str) -> bool:
    if os.environ.get("CROSSBOT_NEO4J_TEST_ALLOW_ANY"):
        return True
    host, port = _hostport(uri)
    if port == SHARED_PORT:
        return False
    shared = os.path.expanduser(SHARED_ENV)
    if os.path.exists(shared):
        try:
            s_uri = _parse(shared).get("NEO4J_URI")
            if s_uri and _hostport(s_uri) == (host, port):
                return False
        except OSError:
            pass
    return True


def settings() -> Dict[str, str]:
    path = env_path()
    if not os.path.exists(path):
        raise TestDBUnavailable(f"no Neo4j test credentials at {path} (tools/memory/neo4j_service.sh test-start)")
    e = _parse(path)
    uri = os.environ.get("CROSSBOT_NEO4J_TEST_URI") or e.get("NEO4J_URI")
    if not uri or "NEO4J_PASSWORD" not in e:
        raise TestDBUnavailable(f"incomplete Neo4j test credentials in {path}")
    if not is_disposable(uri):
        raise TestDBUnavailable(f"refusing {uri}: not a disposable test database (shared port {SHARED_PORT} or shared URI)")
    return {"uri": uri, "user": e.get("NEO4J_USER", "neo4j"), "password": e["NEO4J_PASSWORD"], "database": e.get("NEO4J_DATABASE", "neo4j")}


def open_test_store(schema: bool = True, **kw):
    """Connected Neo4jStore on the disposable test DB, or TestDBUnavailable."""
    from .store_neo4j import Neo4jStore
    c = settings()
    s = Neo4jStore(c["uri"], c["user"], c["password"], c["database"], **kw)
    try:
        s.run("RETURN 1")
        if schema:
            s.ensure_schema()
    except Exception as e:  # connection refused, auth, container gone
        s.close()
        raise TestDBUnavailable(f"Neo4j test server {c['uri']} unreachable: {type(e).__name__}: {e}") from e
    return s


def store_or_skip(**kw):
    import pytest
    try:
        return open_test_store(**kw)
    except TestDBUnavailable as e:
        pytest.skip(str(e))
