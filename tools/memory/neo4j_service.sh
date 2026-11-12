#!/usr/bin/env bash
# Neo4j service for Cross-Bot memory on the DGX Spark.
#   tools/memory/neo4j_service.sh start|stop|status|backup|test-start|test-stop
# live:  container crossbot-neo4j, bolt 127.0.0.1:7687 + <tailscale-ip>:7687, browser 127.0.0.1:7474,
#        data ~/Dhruv/neo4j/data, credentials ~/.config/crossbot/neo4j.env (chmod 600, never in git).
# test:  disposable tmpfs container, loopback only. One container PER AGENT, each stops only its own:
#        CROSSBOT_NEO4J_TEST_NAME (default crossbot-neo4j-test) / CROSSBOT_NEO4J_TEST_PORT (default 7688);
#        creds ~/.config/crossbot/neo4j-test.env for the default name, else ~/.config/crossbot/<name>.env.
#        Tests read CROSSBOT_NEO4J_TEST_ENV (+ optional CROSSBOT_NEO4J_TEST_URI); see crossbot/memory/testdb.py.
#        test-start REUSES a running container (never removes it); test-stop removes only the named one.
set -euo pipefail
IMAGE="${CROSSBOT_NEO4J_IMAGE:-neo4j:5.26.33-community@sha256:577eb43120e8688e62e753e962c47d30044ecaa95147ee5386c29f226b878008}"
CFG="$HOME/.config/crossbot"; ROOT="$HOME/Dhruv/neo4j"
TNAME="${CROSSBOT_NEO4J_TEST_NAME:-crossbot-neo4j-test}"; TPORT="${CROSSBOT_NEO4J_TEST_PORT:-7688}"
TTMPFS="${CROSSBOT_NEO4J_TEST_TMPFS:-4g}"; THEAP="${CROSSBOT_NEO4J_TEST_HEAP:-2g}"; TPAGE="${CROSSBOT_NEO4J_TEST_PAGECACHE:-1g}"
TIMAGE="${CROSSBOT_NEO4J_TEST_IMAGE:-$IMAGE}"
if [ "$TNAME" = "crossbot-neo4j-test" ]; then TENV="$CFG/neo4j-test.env"; TDENV="$CFG/neo4j-test.docker.env"; else TENV="$CFG/$TNAME.env"; TDENV="$CFG/$TNAME.docker.env"; fi
TS_IP="${CROSSBOT_TS_IP:-$(ip -4 -o addr show tailscale0 2>/dev/null | awk '{print $4}' | cut -d/ -f1)}"
mkdir -p "$CFG" "$ROOT/data" "$ROOT/logs" "$ROOT/backups"; chmod 700 "$CFG"

ensure_creds() {   # $1 = env file, $2 = docker env file, $3 = uri
  if [ ! -s "$1" ]; then
    umask 077; pw="$(openssl rand -hex 24)"
    printf 'NEO4J_URI=%s\nNEO4J_USER=neo4j\nNEO4J_PASSWORD=%s\nNEO4J_DATABASE=neo4j\n' "$3" "$pw" > "$1"
    printf 'NEO4J_AUTH=neo4j/%s\n' "$pw" > "$2"; unset pw
  fi
  chmod 600 "$1" "$2"
}

mem_env() {  # conservative: the Spark shares 121 GB with vLLM (Qwen ~54 GB, Cosmos ~22 GB) and Isaac checks
  echo "-e NEO4J_server_memory_heap_initial__size=$1 -e NEO4J_server_memory_heap_max__size=$1 -e NEO4J_server_memory_pagecache_size=$2"
}

wait_bolt() {  # $1 = container
  for i in $(seq 1 90); do
    if docker logs "$1" 2>&1 | grep -q 'Started.'; then echo "$1 ready"; return 0; fi; sleep 2
  done
  echo "$1 not ready after 180 s"; docker logs --tail 30 "$1"; return 1
}

case "${1:-status}" in
  start)
    [ -n "$TS_IP" ] || { echo "no tailscale0 address; refusing to start without it (set CROSSBOT_TS_IP)"; exit 2; }
    ensure_creds "$CFG/neo4j.env" "$CFG/neo4j.docker.env" "bolt://$TS_IP:7687"
    if docker inspect crossbot-neo4j >/dev/null 2>&1; then docker start crossbot-neo4j >/dev/null; else
      docker run -d --name crossbot-neo4j --restart unless-stopped \
        -p 127.0.0.1:7687:7687 -p "$TS_IP:7687:7687" -p 127.0.0.1:7474:7474 \
        -v "$ROOT/data:/data" -v "$ROOT/logs:/logs" --env-file "$CFG/neo4j.docker.env" \
        $(mem_env 3g 2g) -e NEO4J_db_tx__log_rotation_retention__policy="2 days 1G" \
        -e NEO4J_server_bolt_listen__address=0.0.0.0:7687 \
        "$IMAGE" >/dev/null
    fi
    wait_bolt crossbot-neo4j ;;
  stop) docker stop crossbot-neo4j ;;
  status) docker ps -a --filter name=crossbot-neo4j --format '{{.Names}} {{.Status}} {{.Ports}}'; docker stats --no-stream --format '{{.Name}} {{.MemUsage}}' crossbot-neo4j 2>/dev/null || true ;;
  backup)   # Community edition: offline dump only -> brief downtime
    ts="$(date +%Y%m%d_%H%M%S)"; docker stop crossbot-neo4j >/dev/null
    docker run --rm -v "$ROOT/data:/data" -v "$ROOT/backups:/backups" "$IMAGE" \
      neo4j-admin database dump neo4j --to-path=/backups --overwrite-destination=true && mv "$ROOT/backups/neo4j.dump" "$ROOT/backups/neo4j_$ts.dump"
    docker start crossbot-neo4j >/dev/null; wait_bolt crossbot-neo4j; ls -la "$ROOT/backups/neo4j_$ts.dump" ;;
  test-start)
    case "$TNAME" in crossbot-neo4j|crossbot-neo4j-bak*) echo "refusing: $TNAME is not a test container name"; exit 2;; esac
    [ "$TPORT" != "7687" ] || { echo "refusing: 7687 is the shared Neo4j port"; exit 2; }
    ensure_creds "$TENV" "$TDENV" "bolt://127.0.0.1:$TPORT"
    if [ "$(docker inspect -f '{{.State.Running}}' "$TNAME" 2>/dev/null)" = "true" ]; then
      echo "$TNAME already running: reusing it (never removed by test-start; stop it with test-stop when it is yours)"
      wait_bolt "$TNAME"; echo "CROSSBOT_NEO4J_TEST_ENV=$TENV"; exit 0
    fi
    docker rm "$TNAME" >/dev/null 2>&1 || true      # a stopped leftover only
    docker run -d --name "$TNAME" -p "127.0.0.1:$TPORT:7687" --tmpfs "/data:size=$TTMPFS" \
      --label crossbot.disposable=true --env-file "$TDENV" $(mem_env "$THEAP" "$TPAGE") "$TIMAGE" >/dev/null
    wait_bolt "$TNAME"; echo "CROSSBOT_NEO4J_TEST_ENV=$TENV" ;;
  test-stop)
    case "$TNAME" in crossbot-neo4j|crossbot-neo4j-bak*) echo "refusing: $TNAME is not a test container"; exit 2;; esac
    [ "$(docker inspect -f '{{index .Config.Labels "crossbot.disposable"}}' "$TNAME" 2>/dev/null)" = "true" ] || \
      [ "$TNAME" = "crossbot-neo4j-test" ] || { echo "refusing: $TNAME is not a disposable test container"; exit 2; }
    docker rm -f "$TNAME" ;;
  test-status) docker ps -a --filter label=crossbot.disposable=true --filter name=crossbot-neo4j-test --format '{{.Names}} {{.Status}} {{.Ports}}' ;;
  *) echo "usage: $0 start|stop|status|backup|test-start|test-stop|test-status  (test-*: CROSSBOT_NEO4J_TEST_NAME/PORT)"; exit 1 ;;
esac
