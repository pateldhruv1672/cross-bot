"""Compare isolated benchmark arms; refuse comparisons with dissimilar cores."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("baseline", help="trials.json from fresh-memory condition")
    p.add_argument("transferred", help="trials.json from transferred-memory condition")
    args = p.parse_args()
    fresh = json.loads(Path(args.baseline).read_text())
    shared = json.loads(Path(args.transferred).read_text())
    if not fresh or not shared:
        raise SystemExit("Require nonempty trials files")
    cores = {x["cognitive_hash"] for x in fresh+shared}
    if len(cores) != 1:
        raise SystemExit("Different high-level cognitive core; memory utility is confounded")
    robots = sorted({x["embodiment"] for x in fresh} & {x["embodiment"] for x in shared})
    print("Memory utility (percentage points):")
    for robot in robots:
        fa = [x for x in fresh if x["embodiment"] == robot]
        sa = [x for x in shared if x["embodiment"] == robot]
        if len(fa) != len(sa) or {x["task_id"] for x in fa} != {x["task_id"] for x in sa}:
            raise SystemExit(f"Unpaired trial counts/tasks for {robot}")
        f = sum(x["success"] for x in fa)/len(fa)
        s = sum(x["success"] for x in sa)/len(sa)
        print(f"  {robot}: fresh={f:.3f}, shared={s:.3f}, delta={100*(s-f):+.1f} pp")
    print("CAUTION: verify paired simulator random seeds and identical task conditions externally")


if __name__ == "__main__":
    main()
