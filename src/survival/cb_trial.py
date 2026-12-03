"""A trial run of a candidate's functions before they are written (user decision 2026-12-03).

What it closes: the checks before a function is written read its text only (syntax tree, wording). A function that
passes them can still fail the checks on what it returns at every call of a run -- e6's g05 kept a truth value in
``scratch``, 108 of its 195 calls fell back to pi_0, and three runs were spent on a candidate that was never run.

What it does: each rewritten function is called once on each of some recorded calls of earlier runs -- the state and,
for ``compact`` / ``handoff``, the context, as ``survival.cb_policy.Policy`` kept them in ``policy_samples.jsonl`` of
a run directory -- in the same sandboxed process a run uses (agent user, no network, no directory), and what it
returns goes through the same checks as in a run. No model is called and nothing is spent: ``tools.summarize``
answers with a fixed text, ``tools.spawn`` with a fixed result; the rules on their arguments (number of calls,
``max_tokens``, the wording of the instruction, the lines of a brief) are the run's. ``scratch`` starts empty for each
recorded run and is carried from one of its calls to the next, as in a run.

A function that fails is not written: the problem goes back to the evolver as any other problem of a proposal (the
one return of a generation). The evolver is told which function, which check, and how many of the calls failed; of
an exception only its type -- never a text that could carry a piece of a context.

The samples hold contexts of runs: they stay in the run directories, are never copied, and are not for an evolver.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from survival import cb as CB
from survival import cb_policy as POLICY

STUB_SUMMARY = ("(trial run) No model was called for this summary.\n"
                "This text stands in for the reply of the summary call; it has two lines.")
STUB_RESULT = POLICY.RESULT_MARK + "\n(trial run) No sub-agent was started; this text stands in for its result."
PER_RUN = {"decide": 60, "remind": 12, "compact": 4, "observe": 2, "handoff": 2}    # calls tried of one recorded run
MAX_RUNS = 3
WORK = Path(__file__).resolve().parents[2] / "outputs" / "cb_trial"     # the working directories of the trial's processes
# checks whose words are the program's own and may be shown; of anything else only the kind
OWN_WORDS = ("scratch", "type", "tool", "timeout", "crash", "output", "load", "no_spawn", "rule", "budget", "memory")


def load(run_dirs: list[Path], max_runs: int = MAX_RUNS) -> list[dict[str, list[dict[str, Any]]]]:
    """The samples of at most ``max_runs`` run directories that have any: one {function: [calls in order]} per run.
    ``handoff`` is tried on what ``compact`` was given (the same arguments)."""
    out = []
    for d in run_dirs:
        f = Path(d) / POLICY.SAMPLES
        if not f.is_file():
            continue
        per: dict[str, list[dict[str, Any]]] = {n: [] for n in POLICY.ALL}
        for line in f.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("fn") in per:
                per[row["fn"]].append(row)
        per["handoff"] = list(per["compact"])
        if any(per.values()):
            out.append(per)
        if len(out) >= max_runs:
            break
    return out


class _Summarizer:
    """``tools.summarize`` without a model."""

    def ask(self, user: str, system: str, max_tokens: int) -> tuple[str, int, int, list[dict], int]:
        return STUB_SUMMARY, 0, 0, [{"reply": STUB_SUMMARY, "problem": ""}], len(user)

    def write(self, row: dict) -> None:
        return None


def _spawner(brief: str, carry: str, budget: float, max_steps: int, window: int, model: str) -> str:
    return STUB_RESULT


def _one(pol: POLICY.Policy, fn: str, row: dict[str, Any]) -> str:
    """'' when the call passes the checks of a run, else 'kind: text'."""
    from survival.lh import policy as LH

    st = {**row["state"], "scratch": dict(pol.scratch)}
    try:
        if fn == "decide":
            a = pol._run("decide", {"state": st})
            if a not in POLICY.ACTIONS:
                raise POLICY.Failure("type", "not one of " + ", ".join(POLICY.ACTIONS))
        elif fn == "remind":
            _, reason = POLICY.check_remind(pol._run("remind", {"state": st}))
            if reason:
                raise POLICY.Failure(reason.split(":")[0], reason)
        elif fn == "observe":
            _, reason = LH.check_observe(row["output"], pol._run("observe", {"output": row["output"], "state": st}))
            if reason:
                raise POLICY.Failure(reason.split(":")[0], reason)
        else:
            messages = row["messages"]
            shown = POLICY.view(messages)
            window = int(st["window"])
            if fn == "compact":
                spent = {"p": 0, "c": 0, "summaries": [], "counts": 0}
                out = pol._run("compact", {"messages": shown, "state": {**st, "step_actions": ["compact"]}}, pol._tools(spent))
                _, reason = POLICY.check_compact(messages, shown, out, spent["summaries"], window, CB.count)
            else:
                spent = {"p": 0, "c": 0, "summaries": [], "counts": 0, "spawns": 0, "results": []}
                out = pol._run("handoff", {"messages": shown, "state": {**st, "step_actions": ["handoff"]}}, pol._tools(spent, shown))
                new, reason = LH.check_rewrite(messages, shown, out, spent["summaries"] + spent["results"], window, CB.count)
                if not reason and new is not None and not spent["spawns"]:
                    reason = "no_spawn: the context was rewritten without a sub-agent"
            if reason:
                raise POLICY.Failure(reason.split(":")[0], reason)
    except POLICY.Failure as f:
        kind = str(f.kind)
        if kind.startswith(OWN_WORDS):
            return f"{kind}: {f.text}" if f.text and not str(f.text).startswith(kind) else (str(f.text) or kind)
        return kind + (": " + str(f.text).split(":")[0] if kind == "exception" and f.text else "")
    return ""


def run(sources: dict[str, str], changed: list[str], samples: list[dict[str, list[dict[str, Any]]]], *,
        sandboxed: bool = True, work: Path | None = None) -> list[str]:
    """The problems of the trial, one line per function that failed (empty: all passed, or nothing to try on).
    ``sources``: the five functions of the candidate (the parent's, with the rewrites in place)."""
    if not samples or not changed:
        return []
    skills = {doc: SimpleNamespace(triggers=[], functions={n: sources[n] for n in POLICY.ALL if POLICY.HOME[n] == doc and n in sources})
              for doc in {POLICY.HOME[n] for n in POLICY.ALL}}
    problems: list[str] = []
    work = Path(work) if work is not None else WORK      # never a shared place such as /tmp
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="trial_", dir=str(work)) as tmp:
        for fn in changed:
            tried, failed, first = 0, 0, ""
            for per in samples:
                rows = per.get(fn) or []
                step = max(1, len(rows) // PER_RUN[fn]) if fn in ("compact", "handoff", "observe") else 1
                pol = POLICY.Policy(skills, instruction="", run_dir=Path(tmp), summarizer=_Summarizer(), spawner=_spawner,
                                    max_handoffs=8, sandboxed=sandboxed)
                pol._sample = lambda *a, **k: None       # a trial keeps no samples of its own
                try:
                    for row in rows[::step][:PER_RUN[fn]]:
                        tried += 1
                        bad = _one(pol, fn, row)
                        if bad:
                            failed += 1
                            first = first or bad
                finally:
                    pol.close()
            if failed:
                problems.append(f"{fn}: failed a trial run on recorded calls of earlier runs ({failed} of {tried} calls; "
                                f"the first: {first}). In a run each of these calls would have fallen back to the fixed function")
    return problems


def figures(sources: dict[str, str], changed: list[str], samples: list[dict[str, list[dict[str, Any]]]]) -> dict[str, int]:
    """How many recorded calls there are to try each changed function on."""
    return {fn: sum(len(per.get(fn) or []) for per in samples) for fn in changed}
