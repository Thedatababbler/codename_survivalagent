"""Reference points for a chain of questions under one budget (decision 12 of 2026-12-02; interface and record
only, no experiment yet).

Input: for each question, what it scored when run alone at several budget levels (``tiers``: {question id: {budget:
1 or 0}}, read from judged single-question runs with ``read_tiers``). From that, for a chain and a session budget:

- ``equal_split``: every question gets the same share of the budget and scores what it scored alone at the highest
  level that share pays for;
- ``hindsight_best``: the best total any fixed allocation of levels could have reached within the budget.

Both ignore what a shared context carries from one question to the next; they are yardsticks, not predictions.
"""

from __future__ import annotations

import json
from pathlib import Path


def read_tiers(runs: dict[int, Path]) -> dict[str, dict[int, int]]:
    """{budget: run directory of single-question sessions judged at that budget} -> tiers."""
    out: dict[str, dict[int, int]] = {}
    for budget, run in runs.items():
        for j in sorted(Path(run).glob("*/judged.json")):
            for q in json.loads(j.read_text(encoding="utf-8"))["questions"]:
                out.setdefault(q["id"], {})[int(budget)] = int(bool(q["correct"]))
    return out


def equal_split(ids: list[str], budget: int, tiers: dict[str, dict[int, int]]) -> int:
    share = budget // max(1, len(ids))
    total = 0
    for q in ids:
        levels = [b for b in tiers.get(q, {}) if b <= share]
        total += tiers[q][max(levels)] if levels else 0
    return total


def hindsight_best(ids: list[str], budget: int, tiers: dict[str, dict[int, int]]) -> int:
    """A knapsack over (question, level): at most one level per question, the levels' budgets sum to at most ``budget``."""
    best = {0: 0}                                   # tokens committed -> best score
    for q in ids:
        nxt = dict(best)                            # the question gets nothing
        for b, score in tiers.get(q, {}).items():
            for used, s in best.items():
                if used + b <= budget and nxt.get(used + b, -1) < s + score:
                    nxt[used + b] = s + score
        best = nxt
    return max(best.values())
