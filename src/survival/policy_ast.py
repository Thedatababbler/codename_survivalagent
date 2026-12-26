"""The syntax check of a policy function before it is written into a skill (survival_policy_functions_e5.md §4.3).

A whitelist: what is not named here is refused. ``check(source, name)`` returns the list of problems ('' list: the
source may be written). It knows nothing of any task; the wording rules for the texts a function holds are the
caller's (``literals`` returns them).
"""

from __future__ import annotations

import ast

from survival.policy_child import SAFE_BUILTINS

SIGNATURES = {"decide": ("state",), "compact": ("messages", "state", "tools"), "remind": ("state",),
              # the local stack (survival.lh.policy, 2026-12-02); the ContextBench setting knows the first three only
              "handoff": ("messages", "state", "tools"), "observe": ("output", "state"),
              # AgentWorld e12 (2026-12-26, survival.aw_policy): the three functions of the team's coordination
              "on_complete": ("state",), "connect": ("state",), "remind_turn": ("state",)}
MAX_CHARS = 12_000
INT_MAX = 100                       # as in a skill's header: larger integers are absolute amounts
FLOAT_MAX = 100.0

# methods of strings, lists and dicts, and the two tools
METHODS = {"split", "rsplit", "splitlines", "join", "strip", "lstrip", "rstrip", "startswith", "endswith", "find", "rfind",
           "replace", "lower", "upper", "count", "index", "partition", "rpartition", "isdigit", "isalpha", "isspace",
           "append", "extend", "insert", "pop", "remove", "reverse", "sort", "copy", "clear",
           "get", "keys", "values", "items", "setdefault", "update",
           "summarize", "count_tokens"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "getattr", "setattr", "delattr", "hasattr", "globals", "locals", "vars",
                   "dir", "type", "object", "super", "input", "breakpoint", "print", "memoryview", "classmethod",
                   "staticmethod", "property", "help", "exit", "quit", "id", "callable", "iter", "next", "format", "chr",
                   "ord", "bytes", "bytearray", "repr", "ascii", "hash", "map", "filter", "slice", "frozenset", "complex",
                   "pow", "divmod", "bin", "hex", "oct"}

_STMT = (ast.FunctionDef, ast.Return, ast.Assign, ast.AugAssign, ast.If, ast.For, ast.While, ast.Break, ast.Continue,
         ast.Pass, ast.Expr)
_EXPR = (ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Compare, ast.IfExp, ast.Call, ast.Name, ast.Constant, ast.Attribute,
         ast.Subscript, ast.Slice, ast.List, ast.Tuple, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp,
         ast.GeneratorExp, ast.JoinedStr, ast.FormattedValue, ast.Lambda)
_OTHER = (ast.Module, ast.arguments, ast.arg, ast.keyword, ast.comprehension, ast.Load, ast.Store,
          ast.And, ast.Or, ast.Not, ast.USub, ast.UAdd, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
          ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot)
ALLOWED = (*_STMT, *_EXPR, *_OTHER)


def _bound(tree: ast.AST) -> set[str]:
    """Every name the source binds: parameters, assignment and loop targets, nested functions."""
    out: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            out.add(n.id)
        elif isinstance(n, ast.arg):
            out.add(n.arg)
        elif isinstance(n, ast.FunctionDef):
            out.add(n.name)
    return out


def check(source: str, name: str, extra_methods: tuple[str, ...] = ()) -> list[str]:
    if name not in SIGNATURES:
        return [f"{name!r} is not one of the functions ({', '.join(SIGNATURES)})"]
    if len(source) > MAX_CHARS:
        return [f"{name}: {len(source)} characters; at most {MAX_CHARS}"]
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [f"{name}: not Python ({e.msg}, line {e.lineno})"]
    top = tree.body
    if len(top) != 1 or not isinstance(top[0], ast.FunctionDef) or top[0].name != name:
        return [f"{name}: the code block must hold exactly one top-level function, `def {name}(...)`"]
    bad: list[str] = []
    say = lambda n, what: bad.append(f"{name}, line {getattr(n, 'lineno', '?')}: {what}")  # noqa: E731
    known = _bound(tree) | set(SAFE_BUILTINS)
    for n in ast.walk(tree):
        if not isinstance(n, ALLOWED):
            say(n, f"{type(n).__name__} is not allowed")
            continue
        if isinstance(n, ast.FunctionDef):
            a = n.args
            if n.decorator_list or n.returns is not None or a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or a.defaults:
                say(n, "a function takes plain positional parameters only (no decorator, default, *args, **kwargs, annotation)")
            if any(x.annotation is not None for x in a.args):
                say(n, "no annotations")
            if n is top[0] and tuple(x.arg for x in a.args) != SIGNATURES[name]:
                say(n, f"the signature is {name}({', '.join(SIGNATURES[name])})")
        elif isinstance(n, ast.Lambda):
            a = n.args
            if a.vararg or a.kwarg or a.kwonlyargs or a.posonlyargs or a.defaults:
                say(n, "a lambda takes plain positional parameters only")
        elif isinstance(n, ast.Name):
            if "__" in n.id:
                say(n, f"the name {n.id!r} holds a double underscore")
            elif n.id in FORBIDDEN_NAMES:
                say(n, f"{n.id} is not available")
            elif isinstance(n.ctx, ast.Load) and n.id not in known:
                say(n, f"the name {n.id!r} is not defined in the function and is not an allowed builtin")
            elif isinstance(n.ctx, ast.Store) and n.id in SAFE_BUILTINS:
                say(n, f"{n.id} is a builtin and may not be reassigned")
        elif isinstance(n, ast.arg):
            if "__" in n.arg or n.arg in FORBIDDEN_NAMES or n.arg in SAFE_BUILTINS:
                say(n, f"the parameter name {n.arg!r} is not allowed")
        elif isinstance(n, ast.Attribute):
            if n.attr not in METHODS and n.attr not in extra_methods:
                say(n, f".{n.attr} is not an allowed method")
            elif not isinstance(n.ctx, ast.Load):
                say(n, "attributes may not be assigned")
        elif isinstance(n, ast.Call):
            f = n.func
            if not isinstance(f, (ast.Name, ast.Attribute)):
                say(n, "only a named function or an allowed method may be called")
            if any(k.arg is None for k in n.keywords) or any(isinstance(x, ast.Starred) for x in n.args):
                say(n, "no * or ** in a call")
        elif isinstance(n, ast.Constant):
            v = n.value
            if isinstance(v, bool) or v is None:
                pass
            elif isinstance(v, int):
                if abs(v) > INT_MAX:
                    say(n, f"the integer {v} is an absolute amount (at most {INT_MAX}); work with shares of state['window']")
            elif isinstance(v, float):
                if not 0.0 <= v <= FLOAT_MAX:
                    say(n, f"the number {v} is out of range")
            elif isinstance(v, str):
                if "__" in v:
                    say(n, "a text holds a double underscore")
            else:
                say(n, f"a constant of type {type(v).__name__} is not allowed")
        elif isinstance(n, ast.FormattedValue):
            if n.format_spec is not None or n.conversion != -1:
                say(n, "no format specification or conversion in an f-string")
    return bad


def literals(source: str) -> list[str]:
    """The texts a function holds (string constants, the fixed parts of f-strings)."""
    return [n.value for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def identifiers(source: str) -> set[str]:
    tree = ast.parse(source)
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.arg for n in ast.walk(tree) if isinstance(n, ast.arg)} | {
        n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
