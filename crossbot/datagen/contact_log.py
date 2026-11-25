"""Per-step robot contact log for recorded episodes (pure Python; the Isaac glue lives in tools/datagen).

PhysX contact reports (``PhysxContactReportAPI`` on every rigid link of both arms, threshold 0) are polled after EVERY
physics step and accumulated per table until the next 15 Hz record tick, where ``drain`` returns the pairs touched in
that interval. Paths are table-local (``<env>/...``) so a recorded row does not depend on the table index.

Classification for single-arm skills (press_button first): ``press_target`` = acting arm link <-> the goal button;
``mount`` = an arm base link <-> anything that is not the machine; ``self`` = two links of the same arm (gripper
internals); ``scene`` = no arm link involved. Everything else is UNEXPECTED (arm <-> other arm, arm <-> machine body,
wrong button, table, objects, partitions). The log is evidence for QA; it never filters or alters physics.
"""
from __future__ import annotations
import re
from typing import Dict, Iterable, List, Optional, Tuple

VERSION = "physx-contact-report-v1"
_ENV = re.compile(r"^(/World/envs/env_(\d+))(/.*)?$")
BASE_NAMES = {"link_base", "link0", "base_link", "base"}
EXPECTED_KINDS = {"press_target", "mount", "self", "scene"}


def table_of(path: str) -> Tuple[Optional[int], str]:
    """(table index or None, table-local path with the env root replaced by ``<env>``)."""
    m = _ENV.match(path)
    if not m:
        return None, path
    return int(m.group(2)), "<env>" + (m.group(3) or "")


class ContactRouter:
    """Accumulates contact pairs per table between record ticks. ``add`` once per reported pair per physics step."""

    def __init__(self):
        self.buf: Dict[int, Dict[Tuple[str, str], List[float]]] = {}
        self.steps_polled = 0
        self.unrouted = 0

    def add(self, a: str, b: str, impulse: float) -> None:
        ta, ra = table_of(a); tb, rb = table_of(b)
        t = ta if ta is not None else tb
        if t is None:
            self.unrouted += 1
            return
        if ta is not None and tb is not None and ta != tb:      # never expected: tables are 2.4 m apart
            ra, rb = f"{ra}@env_{ta}", f"{rb}@env_{tb}"
        key = tuple(sorted((ra, rb)))
        r = self.buf.setdefault(t, {}).setdefault(key, [0, 0.0, 0.0])
        r[0] += 1; r[1] += float(impulse); r[2] = max(r[2], float(impulse))

    def tick(self) -> None:
        self.steps_polled += 1

    def drain(self, table: int) -> List[Dict]:
        pairs = self.buf.pop(table, {})
        return [{"a": a, "b": b, "steps": int(v[0]), "impulse_sum": round(v[1], 6), "max_step_impulse": round(v[2], 6)}
                for (a, b), v in sorted(pairs.items())]


def _arm_of(p: str, arm_roots: Dict[str, str]) -> Optional[str]:
    for side, root in arm_roots.items():
        if p == root or p.startswith(root + "/"):
            return side
    return None


def _leaf(p: str) -> str:
    return p.rsplit("/", 1)[-1].lower()


def classify(a: str, b: str, arm_roots: Dict[str, str], acting: Optional[str], target_button: Optional[str]) -> str:
    """Kind of one table-local pair. ``arm_roots``: side -> table-local articulation root (``<env>/...``)."""
    sa, sb = _arm_of(a, arm_roots), _arm_of(b, arm_roots)
    if sa is None and sb is None:
        return "scene"
    if sa is not None and sb is not None:
        return "self" if sa == sb else "UNEXPECTED_arm_arm"
    side, link, other = (sa, a, b) if sa is not None else (sb, b, a)
    if "@env_" in other:
        return "UNEXPECTED_cross_table"
    btn = re.search(r"/btn_([A-Za-z0-9_]+?)(/|$)", other)
    if btn and target_button and btn.group(1) == target_button and side == acting:
        return "press_target"
    if btn:
        return "UNEXPECTED_wrong_button" if btn.group(1) != target_button else "UNEXPECTED_idle_arm_on_target"
    if _leaf(link) in BASE_NAMES and "/Magnifica" not in other and "/machine" not in other.lower():
        return "mount"
    return "UNEXPECTED_arm_scene"


def step_record(pairs: Iterable[Dict], arm_roots: Dict[str, str], acting: Optional[str], target_button: Optional[str]) -> Dict:
    """The ``contacts`` field of one recorded step."""
    rows = [dict(p, kind=classify(p["a"], p["b"], arm_roots, acting, target_button)) for p in pairs]
    return {"v": VERSION, "pairs": rows, "unexpected": sum(1 for r in rows if r["kind"] not in EXPECTED_KINDS),
            "press_target": sum(1 for r in rows if r["kind"] == "press_target")}


def summarize(rows: Iterable[Dict]) -> Dict:
    """Episode summary from recorded step rows (rows without a ``contacts`` field count as not logged)."""
    logged = unexpected_steps = target_steps = 0; kinds: Dict[str, int] = {}; first = None
    n = 0
    for i, r in enumerate(rows):
        n += 1
        c = r.get("contacts")
        if not isinstance(c, dict) or c.get("v") != VERSION:
            continue
        logged += 1
        if c.get("unexpected"):
            unexpected_steps += 1
            first = i if first is None else first
        if c.get("press_target"):
            target_steps += 1
        for p in c.get("pairs") or []:
            kinds[p.get("kind")] = kinds.get(p.get("kind"), 0) + 1
    return {"version": VERSION, "steps": n, "logged_steps": logged, "complete": n > 0 and logged == n,
            "unexpected_steps": unexpected_steps, "first_unexpected_step": first, "press_target_steps": target_steps,
            "pair_kinds": kinds}
