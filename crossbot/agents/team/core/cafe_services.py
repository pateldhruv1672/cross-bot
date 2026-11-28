"""Live service checks for the integrated cafe run (Kit-free). The launcher runs this with the team venv BEFORE the host
preflight; the host preflight (--check-services) reads the report it writes and refuses to start if any required service is down
or the report is stale or for another namespace.

    python -m crossbot.agents.team.core.cafe_services --run-spec <run>/run_spec.json --out <run>/services.json [--need-openrouter]

Checks (nothing here changes, restarts or probes a single-client service):
  cosmos      GET <cosmos_url>/v1/models lists the expected model (vLLM serves many clients)
  neo4j       bolt connect with the run's env file; the run namespace holds no Entity/Fact/Observation yet (fresh)
  sam3        LISTENER-only check of the local SAM 3 tunnel ports and of the Spark ports (`ss -ltn` over ssh); the SAM 3 servers
              serve one client, so no connection is ever opened to them
  planner     LISTENER-only check (`ss -ltn` over ssh) of the cafe station's own cuRobo planner + its systemd unit environment
              carries the lowered setup file; the shared planners (18733/18735/18736) are refused as the station planner
  grounding   only when the run asks for the Cosmos-Reason2-2B RoboPoint LoRA: GET <url>/v1/models
  openrouter  only with --need-openrouter: the key is present in THIS process environment (no call is made)
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

SHARED_PLANNER_PORTS = (18733, 18735, 18736)


def _item(i: str, ok: bool, detail: str, owner: str) -> Dict[str, Any]:
    return {"id": i, "ok": bool(ok), "detail": detail, "owner": owner}


def _auth_headers() -> Dict[str, str]:
    """The Cosmos/vLLM key by the same precedence as crossbot.cosmos (env, ~/.crossbot/cosmos.env, vllm.env); never printed."""
    try:
        from crossbot.cosmos import CosmosReasoner
        k = CosmosReasoner()._api_key
    except Exception:
        k = os.environ.get("CROSSBOT_COSMOS_API_KEY", "")
    return {"Authorization": "Bearer " + k} if k else {}


def _get_json(url: str, timeout: float = 10.0) -> Any:
    hdr = {"Accept": "application/json", **_auth_headers()}
    with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _models(url: str, timeout: float = 10.0) -> List[str]:
    d = _get_json(url.rstrip("/") + "/v1/models", timeout)
    return [str(m.get("id")) for m in (d.get("data") or []) if isinstance(m, dict)]


def check_models(i: str, url: str, want: str, owner: str) -> Dict[str, Any]:
    t0 = time.time()
    try:
        ids = _models(url)
    except Exception as e:
        return _item(i, False, f"{url}: {type(e).__name__}: {e}", owner)
    ok = any(want.lower() in m.lower() for m in ids)
    return _item(i, ok, f"{url} serves {ids} ({(time.time() - t0) * 1000:.0f} ms); expected a model containing {want!r}", owner)


def _local_listening(port: int) -> Optional[bool]:
    try:
        if platform.system() == "Windows":
            cmd = ["powershell", "-NoProfile", "-Command",
                   f"if (Get-NetTCPConnection -LocalPort {int(port)} -State Listen -ErrorAction SilentlyContinue) {{ 'LISTEN' }} else {{ 'NONE' }}"]
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
            return "LISTEN" in out
        out = subprocess.run(["ss", "-ltn"], capture_output=True, text=True, timeout=15).stdout
        return any(line.split()[3].endswith(f":{int(port)}") for line in out.splitlines()[1:] if len(line.split()) > 3)
    except Exception:
        return None


def _ssh(host: str, cmd: str, timeout: float = 30.0) -> subprocess.CompletedProcess:
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", host, cmd],
                          capture_output=True, text=True, timeout=timeout)


def _remote_listeners(ssh_host: str, attempts: int = 2, backoff_s: float = 3.0) -> Optional[List[str]]:
    """Spark listeners via `ss -ltn` over ssh. One bounded retry after `backoff_s` (E7: a single transient ssh failure
    once refused a whole preflight); it only lists sockets, so repeating it cannot affect a single-client service."""
    import time
    for k in range(max(1, attempts)):
        if k:
            time.sleep(backoff_s)
        try:
            r = _ssh(ssh_host, "ss -ltn")
        except Exception:
            continue
        if r.returncode == 0:
            return [ln.split()[3] for ln in r.stdout.splitlines()[1:] if len(ln.split()) > 3]
    return None


def check_sam3(local_ports, remote: Optional[List[str]], owner: str) -> Dict[str, Any]:
    loc = {int(p): _local_listening(int(p)) for p in local_ports}
    rem = None if remote is None else {int(p): any(a.endswith(f":{int(p)}") for a in remote) for p in local_ports}
    ok = all(v is True for v in loc.values()) and (rem is None or all(rem.values()))
    return _item("svc_sam3", ok, f"local tunnel listeners {loc}; Spark listeners {rem if rem is not None else 'not checked (ssh failed)'} "
                 "(listener check only, no connection opened)", owner)


def check_planner(ssh_host: str, bind_ip: str, port: int, unit: str, setup_name: str, remote: Optional[List[str]]) -> Dict[str, Any]:
    owner = "integration (tools/curobo/start_cafe_planner.sh on the Spark)"
    if int(port) in SHARED_PLANNER_PORTS:
        return _item("svc_planner", False, f"station planner port {port} is a shared planner (0.900 m setup); use the cafe planner", owner)
    if remote is None:
        return _item("svc_planner", False, f"cannot list Spark listeners over ssh {ssh_host!r}", owner)
    listening = f"{bind_ip}:{int(port)}" in remote
    env_ok, state = False, "?"
    try:
        r = _ssh(ssh_host, "export XDG_RUNTIME_DIR=/run/user/$(id -u); systemctl --user show -p ActiveState -p Environment " + unit)
        props = dict(ln.split("=", 1) for ln in r.stdout.splitlines() if "=" in ln)
        state = props.get("ActiveState", "?"); env_ok = setup_name in props.get("Environment", "")
    except Exception as e:
        state = f"{type(e).__name__}: {e}"
    ok = listening and state == "active" and env_ok
    return _item("svc_planner", ok, f"{bind_ip}:{port} listening={listening}; unit {unit} {state}; CROSSBOT_SETUP has {setup_name}: {env_ok} "
                 "(listener check only, no connection opened)", owner)


def check_neo4j(env_path: str, ns: str) -> Dict[str, Any]:
    owner = "integration (Spark Neo4j :7687 must be up; namespace must be fresh)"
    if not ns.startswith("test:agent_teams:"):
        return _item("svc_neo4j", False, f"namespace {ns!r} is not test:agent_teams:*", owner)
    try:
        from crossbot.memory.store_neo4j import Neo4jStore
        t0 = time.time()
        s = Neo4jStore.from_env(os.path.expanduser(env_path))
        try:
            n = {lab: s.run(f"MATCH (n:{lab}) WHERE n.ns = $ns RETURN count(n) AS c", ns=ns)[0]["c"] for lab in ("Entity", "Fact", "Observation")}
        finally:
            s.close()
    except Exception as e:
        return _item("svc_neo4j", False, f"{env_path}: {type(e).__name__}: {e}", owner)
    return _item("svc_neo4j", sum(n.values()) == 0, f"connected in {(time.time() - t0) * 1000:.0f} ms; namespace {ns} counts {n} (must be empty)", owner)


def run_checks(spec: Dict[str, Any], need_openrouter: bool = False) -> Dict[str, Any]:
    sv = spec.get("services") or {}
    ssh_host = sv.get("ssh_host", "spark")
    remote = _remote_listeners(ssh_host)
    items = [
        check_models("svc_cosmos", sv.get("cosmos_url", "http://100.104.2.79:8001"), sv.get("cosmos_model", "Cosmos-Reason2-8B"),
                     "Spark crossbot-cosmos (not restarted by this agent)"),
        check_neo4j(spec.get("memory_env") or "~/.crossbot/neo4j.env", str(spec.get("namespace") or "")),
        check_sam3(sv.get("sam3_ports", [18742, 18741]), remote, "Spark SAM 3 services + laptop ssh tunnel"),
        check_planner(ssh_host, sv.get("planner_host", "100.104.2.79"), int(sv.get("planner_port", 18737)),
                      sv.get("planner_unit", "crossbot-cafe-planner-18737"), sv.get("planner_setup", "setup_station_lowered.json"), remote),
    ]
    if sv.get("grounding") == "cosmos2b-lora":
        items.append(check_models("svc_grounding_2b", sv.get("grounding_url", "http://100.104.2.79:8012"), sv.get("grounding_model", "robopoint"),
                                  "integration (crossbot-cosmos2b-lora, extra service, only without a Spark training claim)"))
    if need_openrouter:
        items.append(_item("svc_openrouter_key", bool(os.environ.get("OPENROUTER_API_KEY")),
                           "OPENROUTER_API_KEY present in the team launcher environment (no call made)", "launching chat"))
    return {"ok": all(i["ok"] for i in items), "items": items, "t": time.time(), "namespace": spec.get("namespace")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-spec", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--need-openrouter", action="store_true")
    a = ap.parse_args(argv)
    spec = json.loads(Path(a.run_spec).read_text(encoding="utf-8-sig"))
    rep = run_checks(spec, a.need_openrouter)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    for it in rep["items"]:
        print(("PASS " if it["ok"] else "FAIL ") + f"{it['id']}: {it['detail']}  [{it['owner']}]", flush=True)
    return 0 if rep["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
