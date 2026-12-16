"""The process that runs a skill's policy functions (survival_policy_functions_e5.md, section 4).

Self-contained (standard library only): the driver starts it as ``python3 -I -S -c <this file's text>`` behind the
sandbox launcher, as the agent user, with no network and with no directory it may read or write beyond the
interpreter's own. Data goes in and out over stdin/stdout only, one JSON object per line:

    driver -> child   {"op": "load", "sources": {name: code}, "memory_mb": 512, "open_builtins": false}
    child  -> driver  {"op": "loaded"} | {"op": "error", "kind": ..., "text": ...}
    driver -> child   {"op": "call", "fn": name, "args": {...}}
    child  -> driver  {"op": "tool", "name": "summarize" | "count_tokens", "args": {...}}      (any number of times)
    driver -> child   {"op": "tool_result", "value": ...} | {"op": "tool_error", "text": ...}
    child  -> driver  {"op": "result", "value": ..., "scratch": {...}} | {"op": "error", "kind": ..., "text": ...}

With ``"branches": true`` in the load message (user decision 2026-12-16, e10) every block of an ``if`` (its body
and its ``else``/``elif`` part) and each side of a conditional expression is marked before it is compiled; the
loaded message then carries ``"blocks": {name: [mark, ...]}`` and every result ``"hit": [mark, ...]`` (the blocks the
call executed). A mark is ``"<line>:<column>:body|else"`` of the source. Without it nothing is marked and the
messages are as before.

The functions run with ``SAFE_BUILTINS`` only (the second line of defence after the syntax check of
``survival.policy_ast``; the third is the sandbox). The same loader is used by the driver for the fixed pi_0 copy,
in its own process (``load``).
"""

import builtins
import json
import sys

SAFE_BUILTINS = ("len", "min", "max", "sum", "sorted", "range", "enumerate", "zip", "any", "all", "abs", "round",
                 "int", "float", "str", "list", "dict", "tuple", "set", "bool", "reversed", "isinstance")


class ToolError(Exception):
    """A tool refused the call. The driver has already marked the function call as failed."""


def safe_builtins():
    return {n: getattr(builtins, n) for n in SAFE_BUILTINS}


HITS = set()


def _cov(mark, value=None):
    HITS.add(mark)
    return value


def marked(src):
    """The source's syntax tree with every branch marked, and the marks (see the module's text)."""
    import ast

    tree = ast.parse(src)
    blocks = []

    def mark(node, arm):
        k = str(node.lineno) + ":" + str(node.col_offset) + ":" + arm
        blocks.append(k)
        return k

    def stmt(k, at):
        e = ast.Expr(ast.Call(ast.Name("__cov__", ast.Load()), [ast.Constant(k)], []))
        return ast.copy_location(e, at)

    class Mark(ast.NodeTransformer):
        def visit_If(self, node):
            self.generic_visit(node)
            node.body.insert(0, stmt(mark(node, "body"), node.body[0]))
            if node.orelse:
                node.orelse.insert(0, stmt(mark(node, "else"), node.orelse[0]))
            return node

        def visit_IfExp(self, node):
            self.generic_visit(node)
            for arm in ("body", "orelse"):
                v = getattr(node, arm)
                call = ast.Call(ast.Name("__cov__", ast.Load()), [ast.Constant(mark(node, "body" if arm == "body" else "else")), v], [])
                setattr(node, arm, ast.copy_location(call, v))
            return node

    tree = ast.fix_missing_locations(Mark().visit(tree))
    return tree, blocks


def load(sources, open_builtins=False, branches=False):
    """{name: function}. Each source defines one function of that name; they share no globals. ``branches``: also
    {name: [mark, ...]}, the functions compiled with their branches marked."""
    out, blocks = {}, {}
    for name, src in sources.items():
        g = {"__builtins__": builtins.__dict__ if open_builtins else safe_builtins()}
        if branches:
            tree, blocks[name] = marked(src)
            g["__cov__"] = _cov
            exec(compile(tree, "<policy:" + name + ">", "exec"), g)   # noqa: S102 - the point of this module
        else:
            exec(compile(src, "<policy:" + name + ">", "exec"), g)    # noqa: S102 - the point of this module
        out[name] = g[name]
    return (out, blocks) if branches else out


class Tools:
    """What ``compact`` may call. ``ask(name, args)`` sends the request to the driver and returns its answer."""

    def __init__(self, ask):
        self._ask = ask

    def summarize(self, text, instruction, max_tokens):
        return self._ask("summarize", {"text": text, "instruction": instruction, "max_tokens": max_tokens})

    def count_tokens(self, text):
        return self._ask("count_tokens", {"text": text})

    def spawn(self, brief, carry, budget, max_steps, window=0, model="", instruction=""):
        """``handoff`` only: a sub-agent's result text. ``budget``: its cost limit; ``max_steps``, ``window``: its
        step and window limits (0: the configured maximum); ``model``: '' or one of state["models"]["subagent_models"].
        ``instruction`` (2026-12-03): a text of the function's own that is placed before the brief, worded generally
        (the rules of a summary instruction). The driver refuses it anywhere else."""
        return self._ask("spawn", {"brief": brief, "carry": carry, "budget": budget, "max_steps": max_steps,
                                   "window": window, "model": model, "instruction": instruction})


def call(fn, name, args, ask):
    """Run one function on plain data; returns (value, scratch)."""
    state = args["state"]
    if name in ("compact", "handoff"):                       # remind and decide take the state only
        value = fn(args["messages"], state, Tools(ask))
    elif name == "observe":
        value = fn(args["output"], state)
    else:
        value = fn(state)
    return value, state.get("scratch")


def _main():
    out, inp = sys.stdout, sys.stdin

    def send(obj):
        out.write(json.dumps(obj) + "\n")
        out.flush()

    def ask(name, args):
        send({"op": "tool", "name": name, "args": args})
        ans = json.loads(inp.readline())
        if ans.get("op") != "tool_result":
            raise ToolError(str(ans.get("text") or "refused"))
        return ans.get("value")

    fns = {}
    branches = False
    for line in inp:
        try:
            msg = json.loads(line)
            if msg["op"] == "load":
                if msg.get("memory_mb"):
                    import resource
                    lim = int(msg["memory_mb"]) * 1024 * 1024
                    resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
                branches = bool(msg.get("branches"))
                if branches:
                    fns, blocks = load(msg["sources"], bool(msg.get("open_builtins")), True)
                    send({"op": "loaded", "blocks": blocks})
                else:
                    fns = load(msg["sources"], bool(msg.get("open_builtins")))
                    send({"op": "loaded"})
            elif msg["op"] == "call":
                HITS.clear()
                value, scratch = call(fns[msg["fn"]], msg["fn"], msg["args"], ask)
                send({"op": "result", "value": value, "scratch": scratch, **({"hit": sorted(HITS)} if branches else {})})
        except MemoryError:
            send({"op": "error", "kind": "memory", "text": "memory limit"})
            return 3
        except ToolError as e:
            send({"op": "error", "kind": "tool", "text": str(e)[:300], **({"hit": sorted(HITS)} if branches else {})})
        except BaseException as e:  # noqa: BLE001 - reported to the driver, which falls back
            try:
                send({"op": "error", "kind": "exception", "text": (type(e).__name__ + ": " + str(e))[:300], **({"hit": sorted(HITS)} if branches else {})})
            except BaseException:  # noqa: BLE001 - e.g. a value that is not JSON
                send({"op": "error", "kind": "exception", "text": type(e).__name__})
    return 0


if __name__ == "__main__":
    sys.exit(_main())
