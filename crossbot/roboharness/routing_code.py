"""Evolvable orchestration code (the target of harness refinement, paper Sec. 4.4 / App. C.3).

The routing function aggregates the understanding evidence into a policy choice when the agent gives no (valid)
assignment. Harness refinement may replace it with LLM-written source. Replacement source is compiled with a restricted
namespace (no imports, no file/network access), must define route(ctx), must pass the contract checks below on
recorded contexts, and is then a CANDIDATE: it is retained only if the validation window does not lower the success
rate (evolution.py). Retained versions are written to the run directory with their log ids.
"""
from __future__ import annotations
import ast, math
from typing import Any, Callable, Dict, List

DEFAULT_SOURCE = '''
def route(ctx):
    """ctx: {"subtask", "candidates": [names], "planned": name or None, "evidence": {name: {...}}, "stats": {name: {attempts, successes}}}"""
    best, best_s = None, -1e9
    for p in ctx["candidates"]:
        ev = ctx["evidence"].get(p, {})
        st = ctx["stats"].get(p, {"attempts": 0, "successes": 0})
        rate = (st["successes"] + 1.0) / (st["attempts"] + 2.0)
        vis = ev.get("visual_context", {}).get("topk_mean", 0.0) if ev.get("visual_context", {}).get("available") else 0.0
        sem = ev.get("semantic_context", {}).get("memory_max", 0.0) if ev.get("semantic_context", {}).get("available") else 0.0
        comp = ev.get("state_compatibility", {})
        c = 0.0
        if comp.get("available"):
            c = 1.0 if comp.get("in_support") else max(0.0, 1.0 - comp.get("support_distance", 1.0))
        s = rate + 0.5 * vis + 0.5 * sem + 0.25 * c + (0.05 if p == ctx.get("planned") else 0.0)
        if s > best_s:
            best, best_s = p, s
    return best
'''

_ALLOWED_BUILTINS = {"min": min, "max": max, "abs": abs, "len": len, "sum": sum, "sorted": sorted, "range": range,
                     "float": float, "int": int, "bool": bool, "dict": dict, "list": list, "enumerate": enumerate,
                     "zip": zip, "round": round, "any": any, "all": all, "isinstance": isinstance, "str": str}
_FORBIDDEN = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith, ast.AsyncFunctionDef, ast.Lambda)


class RoutingCodeError(ValueError):
    pass


def compile_route(source: str) -> Callable[[Dict[str, Any]], Any]:
    tree = ast.parse(source)
    for n in ast.walk(tree):
        if isinstance(n, _FORBIDDEN):
            raise RoutingCodeError(f"forbidden construct {type(n).__name__}")
        if isinstance(n, ast.Attribute) and n.attr.startswith("_"):
            raise RoutingCodeError("private attribute access is not allowed")
        if isinstance(n, ast.Name) and n.id.startswith("__"):
            raise RoutingCodeError("dunder names are not allowed")
    ns: Dict[str, Any] = {"__builtins__": dict(_ALLOWED_BUILTINS), "math": math}
    exec(compile(tree, "<routing_code>", "exec"), ns)
    if not callable(ns.get("route")):
        raise RoutingCodeError("source must define route(ctx)")
    return ns["route"]


def validate(source: str, contexts: List[Dict[str, Any]]) -> Callable:
    """Contract: for each recorded ctx, route returns one of ctx['candidates'] (or None) without raising."""
    fn = compile_route(source)
    for ctx in contexts:
        r = fn(ctx)
        if r is not None and r not in ctx["candidates"]:
            raise RoutingCodeError(f"route returned {r!r}, not a candidate of {ctx['candidates']}")
    return fn


class RoutingCode:
    def __init__(self, source: str = DEFAULT_SOURCE):
        self.source = source; self.fn = compile_route(source); self.version = 0
        self.history: List[Dict[str, Any]] = [{"version": 0, "source": source, "status": "initial"}]

    def __call__(self, ctx):
        return self.fn(ctx)

    def replace(self, source: str, contexts: List[Dict[str, Any]]) -> int:
        fn = validate(source, contexts)
        self.version += 1
        self.history.append({"version": self.version, "source": source, "status": "candidate", "previous": self.source})
        self.source, self.fn = source, fn
        return self.version

    def revert(self) -> None:
        cur = self.history[-1]
        if cur["status"] != "candidate":
            return
        cur["status"] = "reverted"
        self.source = cur["previous"]; self.fn = compile_route(self.source)

    def retain(self) -> None:
        if self.history[-1]["status"] == "candidate":
            self.history[-1]["status"] = "retained"
