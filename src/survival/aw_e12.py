"""AgentWorld e12: evolving the team's coordination rules (user decision 2026-12-26; docs/AGENTWORLD.md section 9).

Tasks: the 15 evolution tasks of the split and one variant of each (``scripts/aw_variants.py``; number 100 + the
task's), 30 in all, each with a code T01-T30 (fixed shuffle, seed 1228) -- the only name the evolver sees. The test
tasks and all their variants stay sealed.

Combinations are the three functions of ``survival.aw_policy``; the first parent (``p0``) is pi_0's (complete ends
at once, no links, no notes), run as the group ``e12`` (pi_0's context management, broadcast chat). C of a task is the
mean program cost of pi_0's runs of it under the limit 1e9 (the main tasks: the baseline's runs where there are any,
otherwise two new runs; every variant: two new runs); these runs are also the first parent's figures. Every run of a
candidate has the cost limit 3 x C of its task.

A generation: the evolver (``gpt-6.2-sol``) sees the interface text, the history of the generations (per task code:
success, partial success, rounds, cost as a share of C, links and their tokens, stopped completes, notes; the failure
classes counted; the gates' outcome) and the parent's functions, and rewrites one or two of them. Before writing,
each rewritten function is checked (``aw_policy.function_problems``) and tried on recorded states of earlier runs
(values checked as in a run; a block of an if/elif/else, or a non-literal side of a conditional expression, that no
tried state executes returns the proposal); a proposal that fails returns once with the problems; failing again, the
generation is dropped before any run.

    gate 1  every task once: success rate more than 0.07 above the parent's, partial success not more than 0.03 below;
    gate 2  every task once more: over both runs, success rate still more than 0.05 above the parent's;
    cost    the mean over tasks of (the task's mean cost / C) at most 25% above the parent's;
    branches  a function that differs from pi_0's and has a block (not a literal side) no call of the candidate's runs
            executed: the generation is void.

Stops: 4 generations in a row that left the frontier as it was (void and dropped ones not counted), the token
allowance, 4 generations in a row dropped before any run, 2 in a row void after their runs.

The human control "pi_0 + verify before complete" (``pi0_verify``, 1e9, as in docs section 8) is completed on the 30
tasks (two runs of each task without one); it plays no part in the evolution and is never shown to the evolver.
"""

from __future__ import annotations

import json
import random
import re
import statistics as st
from pathlib import Path
from typing import Any, Callable

from survival import aw_policy as AWP

ROOT = Path(__file__).resolve().parents[2]
CODE_SEED = 1228
SETTINGS: dict[str, Any] = {"cost_factor": 3.0, "gate1_sr": 0.07, "gate1_psr_drop": 0.03, "gate2_sr": 0.05, "cost_slack": 0.25,
                            "patience": 4, "norun_patience": 4, "void_patience": 2, "max_tokens": 500_000_000,
                            "max_changed": 2, "c_runs": 2, "control_runs": 2, "big_limit": 1e9}


def task_ids(manifest: dict[str, Any]) -> list[int]:
    return sorted(manifest["evo"]) + sorted(100 + n for n in manifest["evo"])


def codes_for(tasks: list[int]) -> dict[int, str]:
    order = list(tasks)
    random.Random(CODE_SEED).shuffle(order)
    return {t: f"T{i + 1:02d}" for i, t in enumerate(order)}


def mean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# ---------------------------------------------------------------------------------------------- proposals

_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def parse_proposal(text: str) -> tuple[dict[str, str], list[str]]:
    out, problems = {}, []
    for code in _BLOCK.findall(text or ""):
        m = re.search(r"^def\s+(\w+)\s*\(", code, re.M)
        if not m:
            problems.append("a code block that defines no function")
            continue
        name = m.group(1)
        if name not in AWP.FUNCTIONS:
            problems.append(f"a code block defines {name!r}, not one of {', '.join(AWP.FUNCTIONS)}")
            continue
        if name in out:
            problems.append(f"two code blocks define {name}")
            continue
        out[name] = code.strip() + "\n"
    if not out and not problems:
        problems.append("no ```python code block with one of the functions")
    return out, problems


def literal_arm(src: str, mark: str) -> bool:
    from survival import cb_e10 as E10

    return E10.literal_arm(src, mark)


def unexecuted(sources: dict[str, str], hits: dict[str, dict[str, int]]) -> dict[str, list[str]]:
    """Per function: the blocks no call executed, literal sides of conditional expressions excepted."""
    out = {}
    for fn, h in hits.items():
        never = [m for m, n in h.items() if n == 0 and not literal_arm(sources[fn], m)]
        if never:
            lines = sources[fn].splitlines()
            out[fn] = [f"line {m.split(':')[0]} ({m.split(':')[2]}): {lines[int(m.split(':')[0]) - 1].strip()[:80]}" for m in never]
    return out


# ---------------------------------------------------------------------------------------------- the trial

def trial(sources: dict[str, str], changed: list[str], samples: list[dict[str, Any]], work: Path) -> tuple[list[str], dict[str, int]]:
    """Run each changed function on recorded states (sandboxed, branches marked). Problems: a call that fails or
    returns a value a run would refuse; a block (not a literal side) no tried state executes. ``on_complete`` is
    also tried on each recorded state with one and two earlier stops (``completes_stopped`` 1, 2; ``completes``
    raised alike): a parent that never stops a complete records none."""
    from survival import cb_policy as POLICY

    child = POLICY.Child({fn: sources[fn] for fn in changed}, work, branches=True)
    problems: list[str] = []
    tried: dict[str, int] = {}
    hits: dict[str, dict[str, int]] = {}
    try:
        child.start()
        for fn in changed:
            hits[fn] = {m: 0 for m in child.blocks.get(fn, [])}
            rows = [s for s in samples if s["fn"] == fn]
            if fn == "on_complete":                    # states recorded under a parent that never stops a complete:
                rows = rows + [{**s, "state": {**s["state"], "completes_stopped": s["state"].get("completes_stopped", 0) + k,
                                               "completes": s["state"].get("completes", 1) + k}}
                               for s in rows if s["state"].get("completes_stopped", 0) == 0 for k in range(1, AWP.MAX_INTERCEPTS)]
            tried[fn] = len(rows)
            bad: dict[str, int] = {}
            for s in rows:
                state = s["state"]
                try:
                    v, _ = child.call(fn, {"state": state}, None, timeout=AWP.TIMEOUT)
                except POLICY.Failure as f:
                    bad[f.kind] = bad.get(f.kind, 0) + 1
                    for m in child.hit:
                        hits[fn][m] = hits[fn].get(m, 0) + 1
                    continue
                for m in child.hit:
                    hits[fn][m] = hits[fn].get(m, 0) + 1
                if fn == "on_complete":
                    _, why = AWP.check_on_complete(v)
                elif fn == "remind_turn":
                    _, why = AWP.check_remind(v)
                else:
                    srcs = [json.dumps(state.get("observation"), indent=2)] + [str(a.get("result", "")) for a in state.get("actions", [])[-1:]] + \
                           ["\n".join(c.get("text", "") for c in state.get("chats", []))] + list(s.get("material") or [])
                    _, why = AWP.check_links(v, state.get("me", ""), state.get("team", []), srcs)
                if why:
                    bad[why] = bad.get(why, 0) + 1
            if not rows:
                problems.append(f"{fn}: no recorded state to try it on")
            for k, n in sorted(bad.items()):
                problems.append(f"{fn}: {n} of {len(rows)} tried states gave a value a run refuses ({k})")
    finally:
        child.stop()
    never = unexecuted(sources, hits)
    for fn, v in never.items():
        problems.append(f"{fn}: blocks no tried state executed: " + "; ".join(v))
    return problems, tried


# ---------------------------------------------------------------------------------------------- the interface

def interface_text(s: dict[str, Any]) -> str:
    return f"""You are the evolver of the coordination rules of a team of agents. Read this description; then rewrite one or
two of the rules (Python functions).

## The setting

A team of three agents (codes A1, A2, A3) plays a cooperative task in a shared game world. Each task has an
objective text (what the team must make, gather or defeat) and gives each agent a role, starting items and skill
levels. The agents are language models. Rounds go in a fixed order: in each round each agent still in the run takes
one action, a single tool call: move, gather from a resource, craft an item, attack a creature, equip an item,
transfer items to a teammate, send a chat message (every teammate reads it), sleep, or complete (the agent declares
its part finished and takes no further action). Before each action an agent sees its own observation (its
location, the resources, creatures and players around it, its own inventory and status), the chat lines so far and
its own earlier actions and their results. It does not see a teammate's inventory. A run ends when every agent has
completed, when the harness finds the task done (checked every 3 rounds from round 5; the agents are not told), or at
the round limit. Each task also limits each agent's action steps (sleep, chat and a stopped complete do not count).
At the end the task's own check decides success; partial success is the share of the task's checkpoints met.

## The three functions you may write

All three take one argument, ``state``, a dict, and return plain data:

- ``on_complete(state)`` is asked when an agent calls complete. ``None``: the agent ends. A text: the agent does not
  end; its tool result is the line ``{AWP.CHECK_MARK}`` followed by your text, and it acts on. At most
  {AWP.MAX_INTERCEPTS} stops per agent; after that complete ends it without asking. The text: at most
  {AWP.COMPLETE_MAX_CHARS} characters. ``state["claim"]`` holds the agent's own words with the complete call.
- ``connect(state)`` is asked before each model call of an agent (the sender). It returns a list (at most
  {AWP.LINKS_PER_CALL}) of ``{{"to": code, "text": excerpt}}``: each excerpt must be a verbatim piece of the sender's
  material -- its observation as shown to it (the JSON of ``state["observation"]`` with an indent of 2), the
  result of its last action, or the chat lines it has received -- at most {AWP.LINK_MAX_TOKENS} tokens each and
  {AWP.LINKS_MAX_TOKENS} per call; ``to`` a teammate's code (not its own). The receiver gets each excerpt with its
  next model call, as a message ``[Forwarded from teammate <code>]`` followed by the excerpt; that call's input
  tokens carry it (that is its cost).
- ``remind_turn(state)`` is asked before each model call of an agent: ``None``, or a text (at most
  {AWP.REMIND_MAX_CHARS} characters) added to that call only, as a message after the agent's history.

``state`` (the same for the three; ``claim`` only in on_complete):

    me               the agent's code, e.g. "A2"
    team             ["A1", "A2", "A3"]
    objective        the task's objective text
    observation      the agent's own observation, parsed: {{"location": {{"x", "y", ...}}, "mobs": [...],
                     "players": [...], "inventory": {{"items": [...], "equipped": [...]}}, "playerStatus": {{...}},
                     "trees": [...], "rocks": [...], "foraging": [...], "fishSpots": [...], "groundItems": [...], ...}}
    inventory        [{{"key", "name", "count"}}, ...]   its own items
    equipped         [key, ...]
    chats            [{{"from": code | "world" | "other", "text"}}, ...]   the chat lines it has received, in order
    actions          its last {AWP.ACTIONS_SHOWN} actions: [{{"tool", "args", "result"}}]   (results cut to {AWP.RESULT_CHARS} characters)
    actions_total    how many actions it has taken
    turn             its model call number (1, 2, ...)
    max_actions      the task's limit of action steps per agent
    cost_share       the share of the run's cost limit used so far by the whole team (0..1)
    completes        how often it has called complete (in on_complete: including this call)
    completes_stopped  how often on_complete stopped it

A call that fails (an exception, more than {AWP.TIMEOUT:.0f} seconds, a value of the wrong kind or form, a link that is
not a verbatim excerpt or goes to the sender itself) counts as the first parent's answer for that call (None, [] or
None); such calls are counted and shown to you. The functions run in a sandboxed process with no files and no network.

The code: one ``def`` per function with that exact name and the single parameter ``state``; plain Python: no import,
no class, no try, no with, no global, no lambda defaults; allowed builtins only: {", ".join(sorted(__import__("survival.policy_child", fromlist=["x"]).SAFE_BUILTINS))};
methods of str, list and dict only; integers at most 100 in size; at most 12,000 characters. The texts in your code
may not name the game's items, creatures, skills or the tasks' roles (they are generic rules for every task).

## How a new combination is judged

There are 30 tasks, T01-T30. C of a task is the mean cost of the first parent's runs of it with no cost limit
reached; every run of a new combination has the cost limit {s["cost_factor"]:g} x C. First the new combination runs every task
once: its success rate (the mean over tasks) must be more than {s["gate1_sr"]} above the parent's, and its partial success
not more than {s["gate1_psr_drop"]} below. Then it runs every task once more: over both runs its success rate must still be more
than {s["gate2_sr"]} above the parent's. Then the mean over tasks of (the task's mean cost / C) may be at most
{s["cost_slack"]:.0%} above the parent's. Only then it becomes the parent.
Before a proposal is written, each rewritten function is run on recorded states of earlier runs (on_complete also on
each such state with one and with two earlier stops): a function that
gives a value a run would refuse, or that has a branch (a block of an if, elif or else, or a side of a conditional
expression) that none of those states executes, returns the proposal once. A function that differs from the first
parent's and has a branch that no call in the combination's own runs executes makes the generation void. A side of a
conditional expression that is a plain literal (None, True, False, a number, a string, an empty [], {{}} or ()) need
not run.

## Your answer

Rewrite one or two of the three functions. Give each in a fenced code block of its own (```python ... ```). A
function you do not give stays as the parent has it. You may add a short note in plain text.
"""


def figures_table(rows: list[dict[str, Any]], codes: dict[int, str], C: dict[int, float]) -> str:
    """Per task code: runs, success, partial success, rounds, cost / C, links (count, tokens), stopped completes, notes."""
    by: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(codes[r["task"]], []).append(r)
    out = ["task | runs | success | partial | rounds | cost/C | links | link tokens | completes stopped | notes | fallbacks"]
    for code in sorted(by):
        rs = by[code]
        c = C[rs[0]["task"]]
        f = lambda k: mean([float(r[k]) for r in rs if r.get(k) is not None])  # noqa: E731
        psr = f("psr")
        out.append(" | ".join([code, str(len(rs)), f"{f('success'):.2f}", "-" if psr is None else f"{psr:.2f}", f"{f('rounds'):.1f}",
                               f"{mean([r['cost'] / c for r in rs]):.2f}", f"{f('links'):.1f}", f"{f('link_tokens'):.0f}",
                               f"{f('intercepts'):.1f}", f"{f('reminders'):.1f}", f"{f('fallbacks'):.1f}"]))
    return "\n".join(out)


def summary(rows: list[dict[str, Any]], C: dict[int, float]) -> dict[str, Any]:
    """SR, PSR (over tasks with a value), mean rounds, mean cost/C; task means first."""
    by: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(r["task"], []).append(r)
    sr = mean([mean([float(r["success"]) for r in rs]) for rs in by.values()])
    psr = mean([mean([r["psr"] for r in rs if r.get("psr") is not None]) for rs in by.values()])
    return {"tasks": len(by), "runs": len(rows), "SR": None if sr is None else round(sr, 4), "PSR": None if psr is None else round(psr, 4),
            "rounds": round(mean([float(r["rounds"] or 0) for r in rows]) or 0, 2),
            "cost_share": None if not by else round(mean([mean([r["cost"] / C[t] for r in rs]) for t, rs in by.items()]), 4),
            "links": round(sum(r.get("links", 0) for r in rows) / max(1, len(rows)), 2),
            "link_tokens": round(sum(r.get("link_tokens", 0) for r in rows) / max(1, len(rows)), 1)}


def task_means(rows: list[dict[str, Any]], key: str) -> dict[int, float]:
    by: dict[int, list[float]] = {}
    for r in rows:
        if r.get(key) is not None:
            by.setdefault(r["task"], []).append(float(r[key]))
    return {t: sum(v) / len(v) for t, v in by.items()}


def gate_sr_psr(cand: list[dict[str, Any]], parent: list[dict[str, Any]]) -> dict[str, Any]:
    cs, ps = task_means(cand, "success"), task_means(parent, "success")
    cp, pp = task_means(cand, "psr"), task_means(parent, "psr")
    both = sorted(set(cp) & set(pp))
    sr_c, sr_p = mean(list(cs.values())), mean([ps[t] for t in cs if t in ps])
    psr_c, psr_p = mean([cp[t] for t in both]), mean([pp[t] for t in both])
    return {"sr": None if sr_c is None else round(sr_c, 4), "parent_sr": None if sr_p is None else round(sr_p, 4),
            "sr_diff": None if sr_c is None or sr_p is None else round(sr_c - sr_p, 4),
            "psr": None if psr_c is None else round(psr_c, 4), "parent_psr": None if psr_p is None else round(psr_p, 4),
            "psr_diff": None if psr_c is None or psr_p is None else round(psr_c - psr_p, 4), "psr_tasks": len(both)}


def sd(xs: list[float]) -> float:
    return st.stdev(xs) if len(xs) > 1 else 0.0
