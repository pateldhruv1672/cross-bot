#!/usr/bin/env bash
# Cross-Bot GitHub sync (DGX Spark cron, every 15 min). Pushes ~/Dhruv/xarm_bimanual main to github.com/pateldhruv1672/cross-bot
# using a repo-only deploy key. Safety rules:
#   * skips the commit while any changed file was modified in the last 120 s (an edit may be in progress);
#   * regenerates integrations/cloak/patches from ~/Dhruv/cloak (upstream f0b60ee..xarm7) so Cloak changes ship too;
#   * runs the tests and refuses to commit if they fail;
#   * refuses files over 50 MB and anything that looks like a secret;
#   * commit messages list the files changed (never a timestamp). Already-made commits are pushed regardless.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"; cd "$REPO"
LOG="$REPO/bridge/local/logs/sync_github.log"; mkdir -p "$(dirname "$LOG")"
exec 9>/tmp/crossbot_sync.lock; flock -n 9 || exit 0
exec >>"$LOG" 2>&1
PY="${CROSSBOT_PY:-$HOME/miniforge3/bin/python3}"
say() { echo "[$(date -Is)] $*"; }
status() { printf '{"time":"%s","result":"%s","head":"%s"}\n' "$(date -Is)" "$1" "$(git rev-parse --short HEAD)" > "$REPO/bridge/local/sync_status.json"; }

# 1. Cloak patches
CLOAK="$HOME/Dhruv/cloak"
if [[ -d "$CLOAK/.git" ]] && git -C "$CLOAK" rev-parse -q --verify xarm7 >/dev/null; then
  tmp=$(mktemp -d); git -C "$CLOAK" format-patch --binary -q -o "$tmp" f0b60ee..xarm7
  strip() { sed '1d;/^-- $/,$d' "$1"; }   # ignore the From <sha> line and version trailer
  changed=0; for f in "$tmp"/*.patch; do b=integrations/cloak/patches/$(basename "$f"); [[ -f "$b" ]] && diff -q <(strip "$f") <(strip "$b") >/dev/null || changed=1; done
  [[ $(ls "$tmp" | wc -l) -ne $(ls integrations/cloak/patches/*.patch 2>/dev/null | wc -l) ]] && changed=1
  if [[ $changed -eq 1 ]]; then rm -f integrations/cloak/patches/*.patch; cp "$tmp"/*.patch integrations/cloak/patches/; say "cloak patches regenerated"; fi
  rm -rf "$tmp"
fi

# 2. Commit local changes if safe
if [[ -n "$(git status --porcelain)" ]]; then
  mapfile -t files < <(git status --porcelain | awk '{print $NF}')
  now=$(date +%s); fresh=""
  for f in "${files[@]}"; do [[ -e "$f" ]] && (( now - $(stat -c %Y "$f") < 120 )) && fresh="$fresh $f"; done
  if [[ -n "$fresh" ]]; then say "skip commit: recently edited:$fresh"; status "skipped-recent-edit"
  else
    git add -A
    big=$(git diff --cached --name-only -z | xargs -0 -r stat -c '%s %n' 2>/dev/null | awk '$1>52428800{print $2}')
    secret=$(git diff --cached -U0 | grep -E '^\+' | grep -nE '(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|hf_[A-Za-z0-9]{30,}|BEGIN [A-Z ]*PRIVATE KEY)' | head -3)
    if [[ -n "$big" || -n "$secret" ]]; then git reset -q; say "REFUSED: large files [$big] or possible secret"; status "refused"
    elif ! ( [[ -f libalignment.so && libalignment.so -nt alignment.cpp ]] || g++ -O3 -ffp-contract=off -shared -fPIC alignment.cpp -o libalignment.so ) \
         || ! "$PY" tests/test_alignment.py >/tmp/crossbot_test.log 2>&1 || ! PYTHONPATH=. "$PY" tests/check_pointcloud.py >>/tmp/crossbot_test.log 2>&1 \
         || { [[ -x .venv_crossbot/bin/python ]] && ! env -u PYTHONPATH .venv_crossbot/bin/python -m pytest -q -p no:cacheprovider tests/test_crossbot.py tests/test_sim2real.py tests/test_pilot.py envs/coffee_lab/tests >>/tmp/crossbot_test.log 2>&1; }; then
      git reset -q; say "tests failed, not committing: $(tail -3 /tmp/crossbot_test.log | tr '\n' ' ')"; status "tests-failed"
    else
      mapfile -t staged < <(git diff --cached --name-only)
      areas=$(printf '%s\n' "${staged[@]}" | awk -F/ '{print (NF>1?$1:$0)}' | sort -u | head -4 | paste -sd, -)
      subj="sync: update ${staged[0]}"; (( ${#staged[@]} > 1 )) && subj="sync: update ${#staged[@]} files in ${areas}"
      { echo "$subj"; echo; echo "Automatic sync from the DGX Spark working tree (tests passed)."; echo "Files:"; git diff --cached --name-status | sed 's/^/  /'; } > /tmp/crossbot_msg
      git commit -q -F /tmp/crossbot_msg && say "committed: $subj"
    fi
  fi
fi

# 3. Push
if git push -q github main 2>/tmp/crossbot_push.err; then
  remote=$(git ls-remote github main | cut -c1-7); say "pushed, github main = $remote"; [[ -f "$REPO/bridge/local/sync_status.json" ]] && grep -q refused "$REPO/bridge/local/sync_status.json" || status "ok"
else say "push failed: $(tr '\n' ' ' </tmp/crossbot_push.err)"; status "push-failed"; fi
