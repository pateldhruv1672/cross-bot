"""Frozen pack semantics for the pre-registered symbolic strategy experiments (S7/E4, S8/E5, S12/E9).

Their held-out runs (2026-11-12) used coffee_lab's serve_coffee with the single precondition "not held_by($cup, *)".
integration/thesis-system added the tray-availability preconditions (agentic e2e A2 fix) to envs/coffee_lab/pack.yaml, so
reruns of those harnesses pin the pre-registered value here to reproduce what was recorded. The runtime and the pack
default (the integrated system) keep the new preconditions; the pack file on disk is not changed by this.
"""
PREREG_PRECONDITIONS = {"serve_coffee": ["not held_by($cup, *)"]}


def pin_prereg_preconditions(pack):
    """In place on a deep copy of the pack: restore the pre-registered preconditions; returns the pack."""
    for kind, pre in PREREG_PRECONDITIONS.items():
        if kind in pack.handovers:
            pack.handovers[kind].preconditions = list(pre)
    return pack
