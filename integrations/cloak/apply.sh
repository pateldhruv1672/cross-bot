#!/usr/bin/env bash
# Apply the Cross-Bot xArm-7 patches on upstream Cloak. Usage: integrations/cloak/apply.sh <cloak-dir>
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; DIR="${1:?usage: apply.sh <cloak-dir>}"
[[ -d "$DIR/.git" ]] || git clone https://github.com/Stanford-TML/cloak.git "$DIR"
cd "$DIR"
git cat-file -e f0b60ee^{commit}
if git rev-parse --verify -q xarm7 >/dev/null; then echo "branch xarm7 already exists in $DIR; not touching it"; exit 0; fi
git checkout -q -b xarm7 f0b60ee
git am --3way "$HERE"/patches/*.patch
git log --oneline -4
