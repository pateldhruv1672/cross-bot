"""crossbot/memory/testdb.py: the disposable test DB is found by env var and never resolves to the shared server."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pytest
from crossbot.memory import testdb


def _env(tmp_path, uri, name="t.env"):
    p = tmp_path / name
    p.write_text(f"NEO4J_URI={uri}\nNEO4J_USER=neo4j\nNEO4J_PASSWORD=pw\nNEO4J_DATABASE=neo4j\n")
    return str(p)


@pytest.fixture(autouse=True)
def clean(monkeypatch, tmp_path):
    for k in ("CROSSBOT_NEO4J_TEST_ENV", "CROSSBOT_NEO4J_TEST_URI", "CROSSBOT_NEO4J_TEST_ALLOW_ANY", "NEO4J_URI", "NEO4J_PASSWORD"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(testdb, "SHARED_ENV", str(tmp_path / "shared.env"))


def test_env_file_and_uri_override(monkeypatch, tmp_path):
    monkeypatch.setenv("CROSSBOT_NEO4J_TEST_ENV", _env(tmp_path, "bolt://127.0.0.1:7690"))
    assert testdb.settings()["uri"] == "bolt://127.0.0.1:7690"
    monkeypatch.setenv("CROSSBOT_NEO4J_TEST_URI", "bolt://127.0.0.1:7691")
    s = testdb.settings()
    assert s["uri"] == "bolt://127.0.0.1:7691" and s["password"] == "pw"


def test_shell_neo4j_vars_do_not_leak_in(monkeypatch, tmp_path):
    monkeypatch.setenv("NEO4J_URI", "bolt://127.0.0.1:7687"); monkeypatch.setenv("NEO4J_PASSWORD", "shared")
    monkeypatch.setenv("CROSSBOT_NEO4J_TEST_ENV", _env(tmp_path, "bolt://127.0.0.1:7690"))
    s = testdb.settings()
    assert s["uri"].endswith(":7690") and s["password"] == "pw"


def test_refuses_shared_port_and_shared_uri(monkeypatch, tmp_path):
    monkeypatch.setenv("CROSSBOT_NEO4J_TEST_ENV", _env(tmp_path, "bolt://127.0.0.1:7687"))
    with pytest.raises(testdb.TestDBUnavailable):
        testdb.settings()
    _env(tmp_path, "bolt://100.104.2.79:7700", "shared.env")
    monkeypatch.setenv("CROSSBOT_NEO4J_TEST_ENV", _env(tmp_path, "bolt://100.104.2.79:7700"))
    with pytest.raises(testdb.TestDBUnavailable):
        testdb.settings()
    monkeypatch.setenv("CROSSBOT_NEO4J_TEST_URI", "bolt://127.0.0.1:7690")
    assert testdb.settings()["uri"].endswith(":7690")


def test_missing_or_unreachable_is_unavailable(monkeypatch, tmp_path):
    monkeypatch.setenv("CROSSBOT_NEO4J_TEST_ENV", str(tmp_path / "missing.env"))
    with pytest.raises(testdb.TestDBUnavailable):
        testdb.settings()
    monkeypatch.setenv("CROSSBOT_NEO4J_TEST_ENV", _env(tmp_path, "bolt://127.0.0.1:1"))
    with pytest.raises(testdb.TestDBUnavailable):
        testdb.open_test_store()
