"""Program generation in the Code as Policies style (Liang et al. 2022).

Prompt pattern taken from the reference release (code-as-policies.github.io/prompts/tabletop_ui.txt and
google-research/google-research code_as_policies, LMP + LMPFGen): a header that imports the robot API, few-shot examples
written as a context line (`objects = [...]`) followed by the instruction as a comment and the policy code, then the
current context and the new instruction as the last comment. The model completes the code. Hierarchical code generation:
functions the program calls but the API does not define are written by a second prompt (`# define function: ...`),
recursively up to a depth limit, and are checked by the same sandbox rules.

Differences from the reference, on purpose: the model is Qwen3.5-35B-A3B served by vLLM (JSON reply {"code": ...}
because crossbot.vlm.OpenAICompatibleVLM requests JSON), generated code may not import anything (the header is context,
not executable), and no other prompt (parse_obj_name / parse_position LMPs) is chained: object and place arguments are
concept names resolved by perception inside the primitives.
"""
from __future__ import annotations
import ast
from typing import Any, Dict, List, Optional, Sequence

from .sandbox import SandboxError, strip_code_fences, validate_program

FGEN_EXAMPLES = """# define function: above(pose, h).
def above(pose, h):
    return offset(pose, 0.0, 0.0, h)
# define function: farthest(poses, ref).
def farthest(poses, ref):
    best = None
    for p in poses:
        if best is None or distance(p, ref) > distance(best, ref):
            best = p
    return best
"""


def ui_prompt(api, objects: Sequence[str], failure: str, instruction: str) -> str:
    lines = [f"# Python fallback policy for {api.robot_label} (code as policies)",
             "from robot_api import " + ", ".join(api.primitive_names()),
             "from utils import " + ", ".join(api.utility_names()), "", "# API reference:"]
    lines += ["#   " + s for s in api.signatures()]
    lines += ["# Every primitive perceives again with this robot's own cameras, plans collision-free against the depth",
              "# world, dry-runs, executes and verifies. A primitive that cannot do this raises and the program stops.",
              "# Allowed syntax ONLY: assignments, literals, direct API calls, subscripts, simple arithmetic, if/for/while.",
              "# NEVER emit imports, attributes (x.y), try/except/finally, raise, assert, with, class, lambda, or file/network I/O.",
              "# Do not catch errors or raise your own errors. Primitives stop safely on failure and verify their own effects.",
              "# Do not add your own verification, exception handling, or guessed result fields. Compose API calls directly.", ""]
    lines += [api.examples().strip(), ""]
    lines += [f"objects = {list(objects)!r}", f"failure = {failure!r}", f"# {instruction}"]
    return "\n".join(lines)


def fgen_prompt(api, name: str, call_example: str) -> str:
    return "\n".join([f"# Python helper functions for {api.robot_label}",
                      "from robot_api import " + ", ".join(api.primitive_names()),
                      "from utils import " + ", ".join(api.utility_names()), "", FGEN_EXAMPLES.strip(),
                      f"# define function: {call_example}."])


JSON_RULE = ('\n\nContinue the script above: write ONLY the Python code for the last comment, not the examples or imports. '
             'No attributes, try/except, raise, assert, with, class or lambda. Primitives handle failure internally. '
             'Use direct calls to the documented API. Reply as JSON {"code": "<python source>"}.')


def _code(reply: Dict[str, Any]) -> str:
    code = reply.get("code") if isinstance(reply, dict) else None
    if not isinstance(code, str) or not code.strip():
        raise SandboxError("model reply has no 'code' string")
    return strip_code_fences(code)


def _call_example(tree, name: str) -> str:
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == name:
            return ast.unparse(n)
    return name + "()"


class ProgramWriter:
    """LMP + LMPFGen. Returns {'code', 'helpers', 'prompt', 'calls'}; raises SandboxError if no valid program results."""

    def __init__(self, vlm, max_fgen: int = 3, max_depth: int = 2):
        self.vlm, self.max_fgen, self.max_depth = vlm, max_fgen, max_depth
        self.last_attempt: List[Dict[str, Any]] = []

    def write(self, api, objects: Sequence[str], failure: str, instruction: str) -> Dict[str, Any]:
        self.last_attempt = []
        prompt = ui_prompt(api, objects, failure, instruction)
        code = _code(self.vlm.json(prompt + JSON_RULE, kind="cap_ui"))
        self.last_attempt.append({"kind": "cap_ui", "code": code})
        calls = 1
        names = api.callable_names()
        tree, _, undefined = validate_program(code, names)
        helpers: List[str] = []
        defined: List[str] = []
        todo = [(u, _call_example(tree, u), 1) for u in sorted(undefined)]
        while todo:
            name, example, depth = todo.pop(0)
            if name in defined:
                continue
            if len(defined) >= self.max_fgen or depth > self.max_depth:
                raise SandboxError(f"program needs undefined function {name!r} beyond the helper budget")
            src = _code(self.vlm.json(fgen_prompt(api, name, example) + JSON_RULE, kind="cap_fgen")); calls += 1
            self.last_attempt.append({"kind": "cap_fgen", "name": name, "code": src})
            t2, d2, u2 = validate_program(src, names + defined, allow_defs=True)
            if name not in d2 or any(not isinstance(n, ast.FunctionDef) for n in t2.body):
                raise SandboxError(f"helper for {name!r} must be exactly function definitions including {name}")
            helpers.append(src); defined += sorted(d2)
            todo += [(u, _call_example(t2, u), depth + 1) for u in sorted(u2 - set(defined))]
        full = "\n\n".join(helpers + [code])
        validate_program(full, names, allow_defs=bool(helpers))
        return {"code": full, "main": code, "helpers": helpers, "prompt": prompt, "calls": calls, "allow_defs": bool(helpers)}
