"""Unit tests of the local stack's parts that need no sandbox and no model (budgets, checks, parsing, reference)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from survival.lh import bcp as BCP  # noqa: E402
from survival.lh import policy as POL  # noqa: E402
from survival.lh import reference as REF  # noqa: E402
from survival.lh.budget import BatchBudget, Budget, BudgetError  # noqa: E402
from survival.lh.judge import verdict  # noqa: E402
from survival.lh.session import parse_action  # noqa: E402


def test_budget_never_over_its_limit():
    top = Budget("session", 100)
    sub = Budget("sub", 60, top)
    assert sub.reserve(60) and not sub.reserve(1) and top.left() == 40
    sub.settle(60, 10)
    assert (sub.used, top.used, sub.left()) == (10, 10, 50)
    assert top.reserve(90) and not sub.reserve(1)          # the level above is full: the level below is refused
    top.settle(90, 90)
    assert top.used == 100 and top.left() == 0 and sub.left() == 0
    with pytest.raises(BudgetError):
        top.settle(0, 1)


def test_budget_refused_reservation_leaves_nothing_behind():
    top = Budget("session", 50)
    sub = Budget("sub", 500, top)
    assert not sub.reserve(60)
    assert sub.reserved == 0 and top.reserved == 0


def test_batch_budget_is_one_file(tmp_path):
    a = BatchBudget(tmp_path / "b.json", 100, holder="a")
    b = BatchBudget(tmp_path / "b.json", holder="b")
    assert a.reserve(70) and not b.reserve(40) and b.reserve(30)
    a.settle(70, 20)
    b.settle(30, 30)
    assert json.loads((tmp_path / "b.json").read_text())["used"] == 50 and a.left() == b.left() == 50
    with pytest.raises(BudgetError):
        BatchBudget(tmp_path / "b.json", 200)              # the limit of a batch is set once


def test_parse_action_takes_the_earliest():
    assert parse_action("I will look.\nsearch alder twin") == ("command", "search alder twin")
    assert parse_action("FINAL ANSWER: amber") == ("answer", "amber")
    assert parse_action("search x\nFINAL ANSWER: y")[0] == "command"
    assert parse_action("no action here") is None
    assert parse_action("```bash\ncat f\n```") is None and parse_action("```bash\ncat f\n```", shell=True) == ("command", "cat f")


def test_check_observe():
    out = "line one\nline two\nline three\nline four"
    assert POL.check_observe(out, out) == (out, "")
    assert POL.check_observe(out, "line one\n" + POL.OMIT + "\nline four")[1] == ""
    assert POL.check_observe(out, "line four\n" + POL.OMIT + "\nline one")[0] is None      # out of order
    assert POL.check_observe(out, out + "\nmade up")[0] is None
    assert POL.check_observe(out, 3)[0] is None


def test_new_functions_pass_the_syntax_check_and_bad_ones_do_not():
    for d in ("fold_only", "handoff_only", "both_fixed", "both_evolved"):
        assert set(POL.load_dir(ROOT / "configs" / "lh_policies" / d)) == set(POL.FUNCTIONS)
    assert POL.function_problems("handoff", "def handoff(messages, state, tools):\n    import os\n    return messages\n")
    assert POL.function_problems("compact", 'def compact(messages, state, tools):\n    r = tools.spawn("a", "", 5, 5)\n    return messages\n')
    assert POL.function_problems("decide", 'def decide(state):\n    return "handoff" if state["free_tokens"] < 5000 else "none"\n')
    assert POL.fixed_sources()["compact"] == (ROOT / "configs" / "cb_policy_pi0" / "compact.py").read_text()


def test_split_rule_is_a_function_of_the_id():
    shares = {"evolve": 0.2, "dev": 0.2, "test": 0.6}
    ids = [f"q{i}" for i in range(2000)]
    first = [BCP.split_of(i, "salt", shares) for i in ids]
    assert first == [BCP.split_of(i, "salt", shares) for i in ids]
    assert first != [BCP.split_of(i, "other salt", shares) for i in ids]
    n = {s: first.count(s) for s in BCP.SPLITS}
    assert abs(n["evolve"] - 400) < 80 and abs(n["dev"] - 400) < 80 and abs(n["test"] - 1200) < 100


def test_reference_points():
    tiers = {"a": {100: 0, 300: 1}, "b": {100: 1}, "c": {600: 1}}
    assert REF.equal_split(["a", "b", "c"], 900, tiers) == 2
    assert REF.hindsight_best(["a", "b", "c"], 1000, tiers) == 3
    assert REF.hindsight_best(["a", "b", "c"], 400, tiers) == 2
    assert REF.hindsight_best(["a", "b", "c"], 50, tiers) == 0


def test_verdict():
    assert verdict("reasoning: ...\ncorrect: yes") is True and verdict("correct: no\nconfidence: 80") is False
    assert verdict("**correct**: maybe") is None
