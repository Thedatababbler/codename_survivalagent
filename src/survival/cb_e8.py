"""Evolution e8: can the evolution find a combination of folding and handing off by itself, with no rule written
by hand (user decision 2026-12-06; docs/survival_local_handoff.md section 17, docs/CONTEXTBENCH.md section 31.17).

The loop is e7's: the same two selection tasks, the same three hard limits, the same two gates and the same
spending check. What differs:

- the first parent is pi_0 on the unified interface (``configs/cb_skills_pi0``): ``handoff`` and ``observe`` are the
  empty functions and ``decide`` never asks for a handoff. Handing off is allowed in every run;
- its baseline is measured anew (two runs of every instance, nothing taken over) and there is no start range;
- the parent's run of the spending check is made when the first candidate reaches that check, not before;
- failed handoffs are recorded and stop nothing (in e7 they were the candidates' own doing);
- **what the evolver may not read.** Nothing of what was written or found before about using the two actions
  together: the fixed handoff rule and its wording, the code and the results of the fixed groups, e6's g01, any
  proposal of e7, e4's g03. The evolver's input is built only from the interface description, the current parent's
  functions, the figures of the parent's own runs in e8 and e8's own earlier proposals -- and every request is
  checked before it is sent (``leaks``): a line of one of those sources that is neither pi_0's nor the evolver's own
  work in e8, or one of the names of those groups, and the request is not sent.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from survival import cb_e6 as E6
from survival import cb_e7 as E7

FUNCTIONS = E7.FUNCTIONS
TASKS = E7.TASKS
SETTINGS: dict[str, Any] = {**E7.SETTINGS, "start_low": 0.0, "start_high": 1.0, "spend_baseline": False, "max_tokens": 30_000_000}
MIN_LINE = 30                          # a shorter line (``return "none"``) says nothing about where it came from
WORDS = ("cb_skills_", "cb_handoff_rule", "handoff_only", "fold_only", "fixed rule", "fixed group")
SUFFIXES = (".py", ".md", ".txt")


class Leak(RuntimeError):
    """A request to the evolver holds something it may not read. Nothing was sent."""


def check_settings(s: dict[str, Any]) -> None:
    E7.check_settings(s)
    if any("none_mean" in x for x in s["tasks"].values()):
        raise ValueError("e8's settings hold no result of a fixed group (none_mean): the reference lines are for the reports only")
    if s.get("spend_baseline"):
        raise ValueError("e8 makes the parent's run of the spending check when a candidate reaches it")


def lines_of(text: str) -> set[str]:
    """The lines of a text that can be recognised: stripped, at least ``MIN_LINE`` characters, with a letter."""
    return {ln.strip() for ln in text.splitlines() if len(ln.strip()) >= MIN_LINE and re.search(r"[A-Za-z]", ln)}


def files_of(sources: Iterable[Path]) -> list[Path]:
    out = []
    for p in sources:
        p = Path(p)
        out += [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file() and f.suffix in SUFFIXES)
    return out


def fingerprints(forbidden: Iterable[Path], allowed: Iterable[Path]) -> set[str]:
    """The recognisable lines of the forbidden sources that stand in none of the allowed ones."""
    take = lambda ps: set().union(*[lines_of(f.read_text(encoding="utf-8", errors="replace")) for f in files_of(ps)] or [set()])  # noqa: E731
    return take(forbidden) - take(allowed)


def leaks(text: str, prints: set[str], words: Iterable[str] = WORDS) -> list[str]:
    """What of the forbidden material stands in ``text``: its lines (as whole lines) and the names."""
    mine = {ln.strip() for ln in text.splitlines()}
    low = text.lower()
    return sorted(mine & prints) + [f"the name `{w}`" for w in words if w.lower() in low]


class E8(E7.E7):
    def __init__(self, out: Path, *, forbidden: list[Path], allowed: list[Path], complete: E6.Complete, settings: dict[str, Any], **kw: Any):
        """``forbidden``: files and directories the evolver may read nothing of; every one must be there. ``allowed``:
        pi_0's own files (a line pi_0 shares with a later version is pi_0's)."""
        missing = [str(p) for p in forbidden if not Path(p).exists()]
        if missing or not forbidden:
            raise ValueError("e8 cannot check its requests without the material it may not show: missing " + (", ".join(missing) or "the list"))
        self.forbidden, self.allowed = [Path(p) for p in forbidden], [Path(p) for p in allowed]
        self.asked = complete
        s = {**SETTINGS, **settings}
        check_settings(s)
        super().__init__(out, complete=self.guarded, settings=s, **kw)
        if self.state.get("adopted"):
            raise ValueError("e8 takes over no run made before it")

    def prints(self) -> set[str]:
        """Read anew before every request: what the evolver wrote in e8 is its own, also when a line of it happens to
        stand in an earlier version."""
        own = [*sorted((self.out / "combos").glob("g*")), *sorted((self.out / "generations").glob("*/evolver_reply_*.txt"))]     # not p0: the first parent is given
        return fingerprints(self.forbidden, [*self.allowed, *(p for p in own if p.exists())])

    def guarded(self, msgs: list[dict], **kw: Any) -> tuple[str, int, int]:
        # what the evolver answered earlier in this same exchange is its own work too (it is saved only after the
        # exchange): e8's g04 was stopped by a line of its own first answer that also stands in a proposal of e7
        own = set().union(*[lines_of(str(m.get("content", ""))) for m in msgs if m.get("role") == "assistant"] or [set()])
        bad = leaks("\n".join(str(m.get("content", "")) for m in msgs if m.get("role") != "assistant"), self.prints() - own)
        if bad:
            self.state["stopped"] = f"a request to the evolver held {len(bad)} piece(s) of what it may not read; it was not sent"
            self.save()
            raise Leak(self.state["stopped"] + ": " + "; ".join(x[:80] for x in bad[:5]))
        return self.asked(msgs, **kw)

    def baseline(self, adopt: dict[str, list[dict[str, Any]]] | None = None) -> dict[str, Any]:  # type: ignore[override]
        if adopt:
            raise ValueError("e8 takes over no run made before it")
        return super().baseline(None)

    def stop_reason(self, figs: list[dict[str, Any]], expected: int) -> str:
        """e7's reasons without the one on failed handoffs (the last that is looked at): those are only recorded."""
        why = super().stop_reason(figs, expected)
        return "" if "handoffs failed (more than half)" in why else why
