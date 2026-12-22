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

2026-12-10 (user decision; e9's g06): a ``handoff`` that rewrote the context without a sub-agent passed the trial
and fell back at each of its 70 calls of the runs. It acted only on what the parent's ``compact`` had left in
``scratch``, and the trial called it with an empty one. Two additions, both for a rewritten ``handoff``:

- on the recorded calls it is tried a second time with the ``scratch`` the run had at that call;
- when no recorded run holds a call of ``handoff`` (the parents so far never handed off), it is called on a
  made-up context (``synthetic``): the candidate's own ``compact`` first, on a context that grows, with a stand-in
  summarizer that answers with the marked lines of what it is given, then ``handoff`` with the scratch that
  leaves. A call that returns another context without having called ``tools.spawn`` fails the trial.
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
        per["handoff_recorded"] = list(per["handoff"])
        per["handoff"] = per["handoff"] or list(per["compact"])
        if any(v for k, v in per.items() if k != "handoff_recorded"):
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


def _one(pol: POLICY.Policy, fn: str, row: dict[str, Any], scratch: dict[str, Any] | None = None) -> str:
    """'' when the call passes the checks of a run, else 'kind: text'. ``scratch``: used in place of the trial's own."""
    from survival.lh import policy as LH

    st = {**row["state"], "scratch": dict(pol.scratch if scratch is None else scratch)}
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
        sandboxed: bool = True, work: Path | None = None, branches: bool = False) -> list[str]:
    """The problems of the trial, one line per function that failed (empty: all passed, or nothing to try on).
    ``sources``: the five functions of the candidate (the parent's, with the rewrites in place).

    ``branches`` (e11, user decision 2026-12-22): the functions run with their branches marked; a rewritten function
    with a block that no tried call executed is a problem as well (a side of a conditional expression that is a plain
    literal need not run, as in a run: ``survival.cb_e10.literal_arm``). A rewritten function with blocks and no
    recorded call to try it on is a problem too. Off: the trial is as before."""
    if not changed or (not samples and "handoff" not in changed and not branches):
        return []
    hits: dict[str, dict[str, int]] = {}
    tried_of: dict[str, int] = {}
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
                                    max_handoffs=8, sandboxed=sandboxed, **({"branches": True} if branches and sandboxed else {}))
                pol._sample = lambda *a, **k: None       # a trial keeps no samples of its own
                try:
                    for row in rows[::step][:PER_RUN[fn]]:
                        tried += 1
                        bad = _one(pol, fn, row)
                        if not bad and fn == "handoff" and isinstance(row["state"].get("scratch"), dict) and row["state"]["scratch"]:
                            bad = _one(pol, fn, row, scratch=row["state"]["scratch"])   # with what the run's functions had left
                        if bad:
                            failed += 1
                            first = first or bad
                finally:
                    for m, n in (getattr(pol, "branch_hits", {}) or {}).get(fn, {}).items():
                        hits.setdefault(fn, {})[m] = hits.get(fn, {}).get(m, 0) + int(n)
                    pol.close()
            tried_of[fn] = tried
            if failed:
                problems.append(f"{fn}: failed a trial run on recorded calls of earlier runs ({failed} of {tried} calls; "
                                f"the first: {first}). In a run each of these calls would have fallen back to the fixed function")
        if "handoff" in changed and not any(per.get("handoff_recorded") for per in samples) and not any(p.startswith("handoff:") for p in problems):
            tried, failed, first = synthetic(skills, Path(tmp), sandboxed)
            if failed:
                problems.append(f"handoff: failed a trial run on a made-up context ({failed} of {tried} calls; the first: {first}). "
                                f"In a run each of these calls would have fallen back")
    if branches:
        problems += unreached(sources, changed, hits, tried_of, problems)
    return problems


def unreached(sources: dict[str, str], changed: list[str], hits: dict[str, dict[str, int]], tried_of: dict[str, int],
              problems: list[str]) -> list[str]:
    """e11: per rewritten function that passed the checks, the blocks no tried call executed (plain-literal sides of a
    conditional expression left out)."""
    from survival import policy_child as CHILD
    from survival.cb_e10 import literal_arm

    out = []
    for fn in changed:
        if any(p.startswith(fn + ":") for p in problems):
            continue
        marks = CHILD.marked(sources[fn])[1]
        lines = sources[fn].splitlines()
        never = [m for m in marks if not (hits.get(fn) or {}).get(m) and not literal_arm(sources[fn], m)]
        if never and not tried_of.get(fn):
            out.append(f"{fn}: no recorded call of earlier runs to try it on, and it has blocks; they cannot be shown to run")
        elif never:
            out.append(f"{fn}: in a trial run on {tried_of[fn]} recorded calls of earlier runs these blocks were executed by no call: "
                       + "; ".join(f"{m} ({lines[int(m.split(':')[0]) - 1].strip()[:80]})" for m in never)
                       + ". A proposal is written only when every block of its rewritten functions runs in the trial")
    return out


# ------------------------------------------------------------------ a made-up context (2026-12-10)

MARK = "ENTRY-"     # the lines a made-up task asks to keep; the stand-in summarizer answers with them
SYNTHETIC_STATE = {"context": 0.8, "round_tokens": 0.3, "window": 30720, "free_tokens": 6000, "growth": [0.05, 0.05, 0.05, 0.05, 0.05],
                   "compactions": 0, "steps_since_compaction": None, "last_kept_first": None, "last_kept_resummary": None,
                   "just_rolled_back": False, "just_compacted": False, "summary_max_tokens": 7680, "folds_left": 8, "allow_fold": True,
                   "handoffs": 0, "handoffs_failed": 0, "allow_handoff": True, "handoffs_left": 8,
                   "prices": {}, "cost_used": 40000.0, "cost_left": 60000.0, "step_cost": 4000.0, "models": {},
                   "sub_max_steps": 12, "sub_max_window": 30720, "sub_max_budget": None}


class _Echo(_Summarizer):
    """A stand-in summarizer that answers with the marked lines of what it is given (a summary that agrees with its
    source: functions that compare the two see a summary they accept)."""

    def ask(self, user: str, system: str, max_tokens: int) -> tuple[str, int, int, list[dict], int]:
        text = "\n".join(ln for ln in user.splitlines() if ln.startswith(MARK)) or STUB_SUMMARY
        return text, 0, 0, [{"reply": text, "problem": ""}], len(user)


def synthetic_context(operations: int, answered: int | None = None) -> list[dict[str, Any]]:
    """A context of the made-up task: the system prompt, the task, ``operations`` operations each with marked lines
    among filler, the first ``answered`` of them answered (default: all but the last)."""
    answered = operations - 1 if answered is None else answered
    out: list[dict[str, Any]] = [
        {"role": "system", "content": "You carry out the operations you are sent, one at a time."},
        {"role": "user", "content": f"Each operation holds lines. Keep every line that starts with {MARK} exactly as it is; the rest is filler."}]
    for i in range(operations):
        lines = []
        for j in range(40):
            lines.append(f"{MARK}{i:03d}-{j:02d} value {(i * 7919 + j * 104729) % 100000:05d}" if j % 8 == 3
                         else f"filler line {j} of operation {i}: " + "lorem ipsum dolor sit amet " * 3)
        out.append({"role": "user", "content": "\n".join(lines), "extra": {POLICY.STREAM: {"operation": i}}})
        if i < answered:
            out.append({"role": "assistant", "content": f"Operation {i} done."})
    return out


def synthetic(skills: dict[str, Any], tmp: Path, sandboxed: bool) -> tuple[int, int, str]:
    """(calls of ``handoff`` tried, failed, the first failure). The candidate's ``compact`` and ``handoff`` share one
    scratch over a context that grows, under a cost limit and without one."""
    from survival.lh import policy as LH

    tried, failed, first = 0, 0, ""
    for limited in (True, False):
        pol = POLICY.Policy(skills, instruction="", run_dir=tmp, summarizer=_Echo(), spawner=_spawner, max_handoffs=8, sandboxed=sandboxed)
        pol._sample = lambda *a, **k: None
        base = {**SYNTHETIC_STATE, **({} if limited else {"cost_left": None})}
        try:
            for n in (6, 10, 14, 18):
                messages = synthetic_context(n)
                shown = POLICY.view(messages)
                st = {**base, "context": round(min(0.95, CB.count(messages) / base["window"]), 4)}
                try:                                    # the candidate's compact prepares the scratch; its own faults are not this check's
                    spent = {"p": 0, "c": 0, "summaries": [], "counts": 0}
                    pol._run("compact", {"messages": shown, "state": {**st, "step_actions": ["compact"], "scratch": dict(pol.scratch)}}, pol._tools(spent))
                except POLICY.Failure:
                    pass
                tried += 1
                reason = ""
                try:
                    spent = {"p": 0, "c": 0, "summaries": [], "counts": 0, "spawns": 0, "results": []}
                    out = pol._run("handoff", {"messages": shown, "state": {**st, "step_actions": ["handoff"], "scratch": dict(pol.scratch)}}, pol._tools(spent, shown))
                    new, reason = LH.check_rewrite(messages, shown, out, spent["summaries"] + spent["results"], int(st["window"]), CB.count)
                    if not reason and new is not None and not spent["spawns"]:
                        reason = "no_spawn: the context was rewritten without a sub-agent"
                except POLICY.Failure as f:
                    kind = str(f.kind)
                    reason = (f"{kind}: {f.text}" if kind.startswith(OWN_WORDS) else kind)
                if reason:
                    failed += 1
                    first = first or reason
        finally:
            pol.close()
    return tried, failed, first


def figures(sources: dict[str, str], changed: list[str], samples: list[dict[str, list[dict[str, Any]]]]) -> dict[str, int]:
    """How many recorded calls there are to try each changed function on."""
    return {fn: sum(len(per.get(fn) or []) for per in samples) for fn in changed}
