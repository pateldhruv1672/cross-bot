#!/usr/bin/env bash
# Start the Go2 + customer coffee-lab executor for one live e2e run (foreground; wrap in systemd-run --user to detach).
#   tools/e2e/run_go2_customer.sh <run dir> [extra executor args]
# e.g. systemd-run --user --unit=e2e-go2c-run2 --collect tools/e2e/run_go2_customer.sh ~/Dhruv/sim-eval/e2e/live/run2
set -e
RUN_DIR=$(readlink -f "${1:?run dir}"); shift
REPO=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$RUN_DIR/go2_customer"
export CROSSBOT_G1_REVO2_USD=${CROSSBOT_G1_REVO2_USD:-$HOME/Dhruv/assets/g1_revo2/g1_revo2_pelvis_root/g1_revo2_pelvis_root.usda}
cd "$REPO"
exec ./isaac.sh tools/e2e/go2_customer_executor.py --exec-dir "$RUN_DIR/go2_customer" "$@" > "$RUN_DIR/go2_customer_console.log" 2>&1
