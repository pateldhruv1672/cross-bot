"""Restricted interpreter for generated robot programs.

The Code as Policies reference (google-research/google-research code_as_policies, exec_safe) only bans the substrings
'import' and '__' and stubs exec/eval. That is not a security boundary, so this module adds an AST allowlist on top:

  * allowed syntax: assignments, arithmetic, comparisons, if/for/while/break/continue, literals, comprehensions, calls,
    subscripts, f-strings, and (only for hierarchical code generation) plain function definitions with return;
  * refused: import, attribute access of any kind, lambda, class, with, try/except/raise (a program may not swallow a
    refused primitive), global/nonlocal, del, async, yield, starred unpacking, decorators, names starting with '_';
  * calls only to whitelisted names: the robot API, a few pure builtins, and functions defined in the same program;
  * no builtins module: exec, eval, open, getattr, __import__ and friends simply do not exist inside the program;
  * runtime budgets: traced line steps, wall-clock time, sequence sizes (range and repetition are capped).

Primitive failures (crossbot.fallback.api.PrimitiveFailed) propagate out of the program unchanged.
"""
from __future__ import annotations
import ast, sys, time
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

MAX_SEQ = 10_000


class SandboxError(ValueError):
    """The program is not allowed (validation) or misbehaved (runtime type errors etc.)."""


class BudgetExceeded(SandboxError):
    pass


_ALLOWED = (ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.Name, ast.Load, ast.Store, ast.Constant, ast.List, ast.Tuple,
            ast.Dict, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.If, ast.For, ast.While, ast.Break,
            ast.Continue, ast.Pass, ast.Call, ast.keyword, ast.Subscript, ast.Slice, ast.ListComp, ast.DictComp,
            ast.comprehension, ast.JoinedStr, ast.FormattedValue,
            ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or,
            ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot)
_DEF_ONLY = (ast.FunctionDef, ast.arguments, ast.arg, ast.Return)

_REASON = {ast.Import: "import is not allowed", ast.ImportFrom: "import is not allowed", ast.Attribute: "attribute access is not allowed",
           ast.Lambda: "lambda is not allowed", ast.ClassDef: "class definitions are not allowed", ast.With: "with is not allowed",
           ast.Try: "try/except is not allowed (refused primitives must propagate)", ast.Raise: "raise is not allowed",
           ast.Global: "global is not allowed", ast.Nonlocal: "nonlocal is not allowed", ast.Delete: "del is not allowed",
           ast.Starred: "starred unpacking is not allowed", ast.Pow: "power operator is not allowed",
           ast.Yield: "yield is not allowed", ast.Await: "await is not allowed", ast.AsyncFunctionDef: "async is not allowed",
           ast.GeneratorExp: "generator expressions are not allowed; use a list comprehension", ast.Set: "sets are not allowed",
           ast.SetComp: "sets are not allowed", ast.NamedExpr: "walrus is not allowed", ast.Assert: "assert is not allowed"}

SAFE_BUILTINS: Dict[str, Any] = {
    "len": len, "min": min, "max": max, "abs": abs, "round": round, "sorted": sorted, "enumerate": enumerate, "zip": zip,
    "list": list, "dict": dict, "float": float, "int": int, "str": str, "bool": bool, "sum": sum, "any": any, "all": all,
    "True": True, "False": False, "None": None}


def _capped_range(*a):
    r = range(*a)
    if len(r) > MAX_SEQ:
        raise BudgetExceeded(f"range of {len(r)} elements exceeds {MAX_SEQ}")
    return r


def _cap_add(a, b):
    if isinstance(a, (str, list, tuple)) and isinstance(b, type(a)) and len(a) + len(b) > MAX_SEQ:
        raise BudgetExceeded("sequence concatenation too large")
    return a + b


def _cap_mod(a, b):
    if isinstance(a, str):
        raise SandboxError("percent string formatting is not allowed")
    return a % b


def _cap_mul(a, b):
    if isinstance(a, int) and isinstance(b, int) and a.bit_length() + b.bit_length() > 4096:
        raise BudgetExceeded("integer multiplication too large")
    for x, n in ((a, b), (b, a)):
        if isinstance(x, (str, list, tuple)) and isinstance(n, int) and len(x) * max(n, 0) > MAX_SEQ:
            raise BudgetExceeded("sequence repetition too large")
    return a * b


class _MulGuard(ast.NodeTransformer):
    def visit_BinOp(self, node):
        self.generic_visit(node)
        helper = {ast.Mult: "__cap_mul", ast.Add: "__cap_add", ast.Mod: "__cap_mod"}.get(type(node.op))
        if helper:
            return ast.copy_location(ast.Call(func=ast.Name(helper, ast.Load()), args=[node.left, node.right], keywords=[]), node)
        return node

    def visit_AugAssign(self, node):
        if not isinstance(node.target, ast.Name):
            raise SandboxError("augmented assignment requires a plain variable")
        expr = ast.BinOp(left=ast.Name(node.target.id, ast.Load()), op=node.op, right=node.value)
        return ast.copy_location(ast.Assign(targets=[node.target], value=self.visit_BinOp(expr)), node)


def strip_code_fences(code: str) -> str:
    code = code.strip()
    if code.startswith("```"):
        code = code.split("\n", 1)[1] if "\n" in code else ""
        if code.rstrip().endswith("```"):
            code = code.rstrip()[:-3]
    return code.strip("\n")


def validate_program(code: str, callables: Iterable[str], allow_defs: bool = False) -> Tuple[ast.Module, Set[str], Set[str]]:
    """Parse and check a program. Returns (tree, defined function names, called-but-undefined names).
    Raises SandboxError with the first violation. Undefined calls are reported, not refused, so the caller can ask for
    their definitions (hierarchical code generation) or refuse them."""
    if len(code) > 20_000:
        raise SandboxError("program longer than 20000 characters")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as e:
        raise SandboxError(f"syntax error at line {e.lineno}: {e.msg}") from None
    known = set(callables) | set(SAFE_BUILTINS) | {"range"}
    defined: Set[str] = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    called: Set[str] = set()
    nodes = list(ast.walk(tree))
    for node in nodes:                                    # pass 1: syntax allowlist (most specific reason first)
        if not isinstance(node, _ALLOWED + _DEF_ONLY):
            why = _REASON.get(type(node), f"{type(node).__name__} is not allowed")
            raise SandboxError(f"line {getattr(node, 'lineno', '?')}: {why}")
    for node in nodes:                                    # pass 2: definitions, names, calls
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str) and len(node.value) > MAX_SEQ:
                raise BudgetExceeded("string literal too large")
            if isinstance(node.value, int) and node.value.bit_length() > 4096:
                raise BudgetExceeded("integer literal too large")
        if isinstance(node, ast.FormattedValue) and node.format_spec is not None:
            raise SandboxError("f-string format specifications are not allowed")
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in known:
            raise SandboxError(f"cannot rebind whitelisted name {node.id!r}")
        if isinstance(node, (ast.FunctionDef, ast.arg)) and (getattr(node, "name", None) or getattr(node, "arg", "")) in known:
            raise SandboxError("cannot shadow whitelisted function names")
        if isinstance(node, _DEF_ONLY):
            if not allow_defs:
                raise SandboxError(f"line {getattr(node, 'lineno', '?')}: function definitions are only allowed in generated helper functions")
            if isinstance(node, ast.FunctionDef) and (node.decorator_list or node.returns):
                raise SandboxError(f"line {node.lineno}: decorators and annotations are not allowed")
            if isinstance(node, ast.arguments) and (node.vararg or node.kwarg or node.kwonlyargs or node.posonlyargs):
                raise SandboxError("only plain positional parameters are allowed")
            if isinstance(node, ast.arg) and node.annotation is not None:
                raise SandboxError("annotations are not allowed")
        elif not isinstance(node, _ALLOWED):
            why = _REASON.get(type(node), f"{type(node).__name__} is not allowed")
            raise SandboxError(f"line {getattr(node, 'lineno', '?')}: {why}")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise SandboxError(f"line {node.lineno}: names starting with '_' are not allowed ({node.id})")
        if isinstance(node, (ast.FunctionDef, ast.arg)) and (getattr(node, "name", None) or getattr(node, "arg", "")).startswith("_"):
            raise SandboxError("names starting with '_' are not allowed")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise SandboxError(f"line {node.lineno}: only direct calls of whitelisted functions are allowed")
            called.add(node.func.id)
        if isinstance(node, ast.Assign):
            for t in node.targets:
                for n in ast.walk(t):
                    if isinstance(n, ast.Name) and n.id in known:
                        raise SandboxError(f"line {node.lineno}: cannot rebind whitelisted name {n.id!r}")
    undefined = {c for c in called if c not in known and c not in defined}
    return tree, defined, undefined


def run_program(code: str, api: Dict[str, Callable], max_steps: int = 20_000, max_wall_s: float = 600.0,
                variables: Optional[Dict[str, Any]] = None, allow_defs: bool = False,
                clock: Callable[[], float] = time.monotonic) -> Dict[str, Any]:
    """Validate and run. Returns {'steps', 'wall_s', 'vars'}; raises SandboxError/BudgetExceeded/PrimitiveFailed."""
    tree, defined, undefined = validate_program(code, list(api) + list(variables or {}), allow_defs=allow_defs)
    if undefined:
        raise SandboxError(f"calls to functions that are not in the API: {sorted(undefined)}")
    tree = ast.fix_missing_locations(_MulGuard().visit(tree))
    compiled = compile(tree, "<fallback_program>", "exec")
    g: Dict[str, Any] = {"__builtins__": {}}
    g.update(SAFE_BUILTINS); g["range"] = _capped_range; g["__cap_mul"] = _cap_mul; g["__cap_add"] = _cap_add; g["__cap_mod"] = _cap_mod
    g.update(variables or {}); g.update(api)
    state = {"steps": 0}
    t0 = clock()

    def tracer(frame, event, arg):
        if frame.f_code.co_filename != "<fallback_program>":
            return None                                   # never trace API internals
        if event == "line":
            state["steps"] += 1
            if state["steps"] > max_steps:
                raise BudgetExceeded(f"step budget of {max_steps} exceeded")
            if clock() - t0 > max_wall_s:
                raise BudgetExceeded(f"time budget of {max_wall_s:.0f} s exceeded")
        return tracer

    old = sys.gettrace()
    sys.settrace(tracer)
    try:
        exec(compiled, g)  # noqa: S102 - validated AST, empty builtins, traced budgets
    except (TypeError, ValueError, KeyError, IndexError, ZeroDivisionError, NameError, RecursionError) as e:
        if isinstance(e, SandboxError):
            raise
        raise SandboxError(f"program error: {type(e).__name__}: {e}") from None
    finally:
        sys.settrace(old)
    out = {k: v for k, v in g.items() if k not in api and k not in SAFE_BUILTINS and not k.startswith("__") and k != "range"
           and not callable(v)}
    return {"steps": state["steps"], "wall_s": round(clock() - t0, 3), "vars": out}
