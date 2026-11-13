"""Continuous per-table episode packing for the multi-table collector (collector-throughput fix A). Pure Python, no Isaac.

Barrier mode (tools/datagen/multitable.py, default): every table starts generation g together after one timeline
stop/reset/play and waits at the batch barrier until the slowest table ends (measured table-busy fraction 0.53 over 18
Spark batches). Packed mode: a table that finishes generation g is reset ALONE (timeline keeps playing) and starts its
generation g+1 job at once. The job of (generation g, table i) is exactly the barrier-mode job of (batch g, table i)
(same task, variant, index, seed, split, fill, scale), and every table runs its generations in the same order, so the
job list, seeds and split groups are unchanged; only WHEN a job starts changes.

Two rules keep recorded frames consistent with barrier mode:
  * Record-tick alignment: barrier episodes start at scheduler tick 0, so episode step k == scheduler tick k and the
    15 Hz record steps (k % SUB == 0) are exactly the ticks the scheduler renders on. A packed refill therefore starts
    only at a tick with tick % SUB == 0 (the finished table idles at most SUB-1 physics steps).
  * Lighting epochs: the dome/key light is stage-wide. Barrier mode applies one draw per batch (that of the lowest
    table). Packed mode re-applies the light only at an epoch barrier every `light_epoch` generations (all tables idle,
    timeline stop/reset/play exactly as barrier mode). light_epoch=1 IS barrier mode; larger values change which draw
    lights generations after the first of each epoch. That is an observation change and is recorded per episode.
"""
from __future__ import annotations
from typing import Dict, List, Optional, Sequence, Tuple


def barrier_order(gens: Sequence[int], tables: Sequence[int]) -> Dict[int, List[int]]:
    """Per-table generation order in barrier mode: every table runs every generation, in generation order."""
    return {int(i): [int(g) for g in gens] for i in tables}


def epochs(gens: Sequence[int], light_epoch: int) -> List[List[int]]:
    """Split the generation list into lighting epochs of `light_epoch` generations (0 or >= len: one epoch)."""
    gens = [int(g) for g in gens]
    k = len(gens) if light_epoch <= 0 or light_epoch >= len(gens) else int(light_epoch)
    return [gens[s:s + k] for s in range(0, len(gens), k)] if gens else []


class PackState:
    """Which (table, generation) to start when. The driver calls epoch_start() after each epoch's timeline
    stop/reset/play, finished() when a table's episode ends, refills(tick) at the start of every scheduler round, and
    advance() once epoch_idle() is true. `tick` counts physics steps since the current epoch's play (barrier: since the
    batch's play), so tick % sub == 0 is a render/record tick."""

    def __init__(self, gens: Sequence[int], tables: Sequence[int], light_epoch: int, sub: int):
        if sub < 1:
            raise ValueError("sub must be >= 1")
        self.tables = [int(i) for i in tables]; self.sub = int(sub)
        self.epoch_list = epochs(gens, light_epoch); self.e = 0
        self.pos = {i: 0 for i in self.tables}            # index of the next generation within the current epoch
        self.running: Dict[int, Optional[int]] = {i: None for i in self.tables}
        self.done: Dict[int, List[int]] = {i: [] for i in self.tables}     # generations finished (or skipped), in order
        self.events: List[Tuple] = []                       # (epoch, tick, table, generation, event)
        self.stopped = False

    @property
    def epoch(self) -> List[int]:
        return self.epoch_list[self.e] if self.e < len(self.epoch_list) else []

    def epoch_start(self) -> List[Tuple[int, int]]:
        """(table, generation) pairs started together at the epoch barrier (tick 0)."""
        out = []
        for i in self.tables:
            g = self._next(i)
            if g is not None:
                out.append((i, g))
        return out

    def _next(self, i: int) -> Optional[int]:
        if self.stopped or self.pos[i] >= len(self.epoch):
            return None
        return self.epoch[self.pos[i]]

    def next_gen(self, i: int) -> Optional[int]:
        """Table i's next generation in this epoch (None: none left, or stopped)."""
        return self._next(int(i))

    def remaining(self) -> bool:
        """Any table still has a job to start in this epoch."""
        return any(self._next(i) is not None for i in self.tables)

    def started(self, i: int, g: int, tick: int) -> None:
        if self.running[i] is not None:
            raise RuntimeError(f"table {i} is still running generation {self.running[i]}")
        if g != self._next(i):
            raise RuntimeError(f"table {i}: generation {g} out of order (expected {self._next(i)})")
        if tick % self.sub != 0:
            raise RuntimeError(f"table {i}: start at tick {tick} is not a record tick (sub {self.sub})")
        self.running[i] = g; self.pos[i] += 1; self.events.append((self.e, tick, i, g, "start"))

    def skipped(self, i: int, g: int, tick: int, why: str = "skip") -> None:
        """A job that could not start (sampler error): it counts as done, exactly as barrier mode leaves the table idle."""
        if g != self._next(i):
            raise RuntimeError(f"table {i}: skipped generation {g} out of order")
        self.pos[i] += 1; self.done[i].append(g); self.events.append((self.e, tick, i, g, why))

    def finished(self, i: int, tick: int) -> int:
        g = self.running[i]
        if g is None:
            raise RuntimeError(f"table {i} finished but nothing was running")
        self.running[i] = None; self.done[i].append(g); self.events.append((self.e, tick, i, g, "end"))
        return g

    def refills(self, tick: int) -> List[Tuple[int, int]]:
        """Idle tables with a remaining job in this epoch, startable now (record ticks only, never after stop())."""
        if self.stopped or tick % self.sub != 0:
            return []
        return [(i, self._next(i)) for i in self.tables if self.running[i] is None and self._next(i) is not None]

    def stop(self) -> None:
        """No new jobs (abort, memory pressure, kit errors): running episodes drain, idle tables stay idle."""
        self.stopped = True

    def epoch_idle(self) -> bool:
        return all(r is None for r in self.running.values())

    def advance(self) -> bool:
        """Move to the next epoch; False when the run is over."""
        if not self.epoch_idle():
            raise RuntimeError("advance() with tables still running")
        self.e += 1; self.pos = {i: 0 for i in self.tables}
        return not self.stopped and self.e < len(self.epoch_list)

    def generation_complete(self, g: int) -> bool:
        """Every table has finished (or skipped) generation g: its batch summary can be written."""
        return all(g in self.done[i] for i in self.tables) or (self.stopped and all(self.running[i] != g for i in self.tables))


def check_job_list(jobs: Dict, n_layouts_known: Optional[set] = None) -> List[str]:
    """Structural check of a multi-generation job list (--job-list): same table count every generation, one layout per
    table, required fields present. Returns a list of problems (empty = ok)."""
    errs = []
    lays = jobs.get("layouts") or []
    gens = jobs.get("generations") or []
    if not lays:
        errs.append("no layouts")
    if not gens:
        errs.append("no generations")
    for g, row in enumerate(gens):
        if len(row) != len(lays):
            errs.append(f"generation {g}: {len(row)} jobs for {len(lays)} tables")
        for i, j in enumerate(row):
            for k in ("task", "variant", "index"):
                if k not in j:
                    errs.append(f"generation {g} table {i}: missing {k}")
    if n_layouts_known is not None:
        errs += [f"unknown layout {l}" for l in lays if l not in n_layouts_known]
    return errs
