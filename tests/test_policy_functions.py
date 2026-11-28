"""The policy functions' checks that need no sandbox (the full set: scripts/positive_control_policy.py)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from survival import policy_ast as AST  # noqa: E402
from survival import policy_child as CHILD  # noqa: E402

OK = 'def decide(state):\n    s = state["scratch"]\n    s["n"] = s.get("n", 0) + 1\n    if state["context"] >= 0.8:\n        return "compact"\n    return "none"\n'


def test_whitelist_accepts_plain_code():
    assert AST.check(OK, "decide") == []


def test_whitelist_refuses():
    for body in ("import os", "x = open('f')", "x = __import__('os')", "x = getattr(state, 'a')", "x = eval('1')",
                 "x = state.__class__", "x = '{0.__class__}'.format(state)", "x = 5000", "global y", "x = ().__class__"):
        src = f'def decide(state):\n    {body}\n    return "none"\n'
        assert AST.check(src, "decide"), body
    assert AST.check('def decide(state):\n    try:\n        pass\n    except Exception:\n        pass\n', "decide")
    assert AST.check('def decide(state, x):\n    return "none"\n', "decide")
    assert AST.check(OK, "handoff")


def test_builtin_table_is_the_listed_one():
    assert set(CHILD.SAFE_BUILTINS) == {"len", "min", "max", "sum", "sorted", "range", "enumerate", "zip", "any", "all", "abs",
                                        "round", "int", "float", "str", "list", "dict", "tuple", "set", "bool", "reversed", "isinstance"}
    fn = CHILD.load({"decide": OK})["decide"]
    st = {"context": 0.9, "scratch": {}}
    assert fn(st) == "compact" and st["scratch"] == {"n": 1}


def test_functions_share_no_globals():
    fns = CHILD.load({"decide": 'def decide(state):\n    return remind(state)\n', "remind": 'def remind(state):\n    return "x"\n'})
    try:
        fns["decide"]({})
        assert False
    except NameError:
        pass
