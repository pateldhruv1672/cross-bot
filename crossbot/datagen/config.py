"""Load configs/datagen/tasks.yaml and expand it into deterministic jobs.

A job = (task, variant, index, split, seed). Seeds are derived from a hash of the job identity and the attempt number,
so re-running the scheduler gives the same scenes and a retry of a failed attempt gets a new, reproducible seed.
Splits are assigned per job index with a fixed hash: 80/10/10 by default. Test jobs additionally use the held-out
colours (objects.HELDOUT_COLORS) and object families (`heldout_object_families`) that train/val never see.
"""
from __future__ import annotations
import hashlib, json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "configs" / "datagen" / "tasks.yaml"


def load(path=DEFAULT) -> Dict:
    return yaml.safe_load(Path(path).read_text())


def _h(*parts) -> int:
    return int(hashlib.sha256("/".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def variant_counts(task: Dict) -> Dict[str, int]:
    """Largest-remainder rounding of weight * episodes so the counts sum exactly to `episodes`."""
    n = int(task["episodes"]); vs = task["variants"]
    tot = sum(float(v["weight"]) for v in vs.values())
    raw = {k: n * float(v["weight"]) / tot for k, v in vs.items()}
    out = {k: int(r) for k, r in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - out[k], reverse=True)[: n - sum(out.values())]:
        out[k] += 1
    return out


def split_of(task: str, variant: str, index: int, splits: Dict) -> str:
    u = (_h("split", task, variant, index) % 10_000) / 10_000
    if u < splits["train"]:
        return "train"
    return "val" if u < splits["train"] + splits["val"] else "test"


@dataclass
class Job:
    task: str
    variant: str
    index: int
    split: str
    attempt: int = 0

    @property
    def seed(self) -> int:
        return _h("seed", self.task, self.variant, self.index, self.attempt) % (2 ** 31)

    @property
    def name(self) -> str:
        return f"{self.task}__{self.variant}__{self.index:04d}__a{self.attempt}"

    def to_dict(self):
        d = asdict(self); d["seed"] = self.seed; d["name"] = self.name; return d


def jobs(cfg: Dict) -> List[Job]:
    out = []
    for tname, t in cfg["tasks"].items():
        for v, n in variant_counts(t).items():
            for i in range(n):
                out.append(Job(tname, v, i, split_of(tname, v, i, cfg["splits"])))
    return out


if __name__ == "__main__":
    c = load(); js = jobs(c)
    from collections import Counter
    print(len(js), json.dumps(Counter(f"{j.task}/{j.variant}" for j in js), indent=1), Counter(j.split for j in js))
