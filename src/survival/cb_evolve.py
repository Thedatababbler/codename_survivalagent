"""Step D: evolution of the two context skills on ContextBench (docs/CONTEXTBENCH.md §11).

A *combination* is the six skill documents of the setting. Since 2026-11-28 (survival_policy_functions_e5.md) what
evolves is the three policy functions that two of them carry: ``decide`` and ``compact`` (``memory-compaction``) and
``remind`` (``token-reminder``); the prose of the documents and the other four documents stay as in the parent. Each
generation: a parent is taken from the frontier (the one used least often); the evolver reads the parent's three
functions and a note on its runs (figures only: no operation text, no reply, no answer, no task name, no level, no
seed) and rewrites one or two of them; each rewrite is validated (``cb_policy.function_problems``: the syntax
whitelist, no task name or term, the wording rules of a reminder and of a summary instruction, no sealed tag); an
invalid proposal is returned to the evolver once with its problems (``REPROPOSALS``), and a generation still invalid
after that is dropped and counted; every answer of the evolver is saved as it came; the new combination
is evaluated in two steps (user decision 2026-11-25): it first runs only the instances of the selection task; if it
is better than pi_0 there (``cb_select.better_paired``: paired by instance with pi_0's runs, user decision 2026-11-26) and enters the frontier on those runs, it also runs
the instances of the check task, where its mean must not be below the gate's floor;
then the frontier is recomputed (``cb_select.select_staged``: compliance, quality on the selection task, the four
resources). Evolution stops after ``patience`` proposals in a row that leave the frontier as it was, on a void run,
on a run the grader could not grade from snapshots, on a run that used clearly more than pi_0's runs of its task,
when a batch of runs stopped, or when the caller says so (usage).

Running the instances is the caller's (``run_batch``), so the positive control drives the loop without quota. The
ANALYSIS and PREDICTION blocks are parsed as in the repository setting (``survival.evolve``).
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from survival import cb_policy as POLICY
from survival import cb_select as SEL
from survival.cb_run import KEEP_SECTION
from survival.evolve import parse_proposal
from survival.skills import SkillError, load_skillset, parse_skill

Complete = Callable[[list[dict]], tuple[str, int, int]]
# run_batch(combination id, skills dir, [(family, level, seed), ...]) -> (one result.json dict per run, each with
# "void" and "flagged" (the breach scanner's verdicts) added; why the batch stopped early, '' when it did not)
RunBatch = Callable[[str, Path, list[tuple[str, str, int]]], tuple[list[dict[str, Any]], str]]

EVOLVED = ("memory-compaction", "token-reminder")     # the documents that carry the functions
FUNCTIONS = POLICY.FUNCTIONS                          # what an evolver rewrites since 2026-11-28: decide, compact, remind
UNIFIED = POLICY.ALL                                   # the unified interface (2026-12-02): observe and handoff as well
MAX_FUNCTIONS = 2                                     # per generation
FORBIDDEN = {"kv_store", "log_triage", "needle_retention", "sudoku_sketchpad", "sudoku", "needle", "contextbench"}
REPROPOSALS = 1     # user decision 2026-11-28: an invalid proposal is returned once with its problems; then the generation is dropped


def system_prompt(select_label: str = "T2", check_label: str = "T1", gate: dict[str, Any] | None = None) -> str:
    g = gate or {}
    reps = int(g.get("reps", 1))
    ref = (f" (baseline mean {g['pi0']:.3f}; mean without any context management {g['none']:.3f}; margin {g['margin']:.2f})"
           if g.get("none") is not None and "pi0" in g else "")
    A, P = POLICY, POLICY.AST
    return f"""You are the evolver of a context manager. An agent (the executor) works through a long stream of
operations that arrive one at a time; the stream is several times larger than the executor's context window, and at
the end the executor is graded on what its task asked it to keep or to answer. A turn that would overflow the
window is undone. The executor works through a shell; each command's output stays in its context.

The context is managed by three Python functions. You improve them; nothing else can be changed (not the task
description, the system prompt, the scoring, the accounting or the figures the executor is shown).

Before every model call the program asks `decide(state)` up to {A.DECIDES_PER_CALL} times, with a fresh state each time,
until it answers "none" or names an action already taken before this call:
- `decide(state)` returns "none", "remind" or "compact".
- "remind": the program calls `remind(state)` and sends the text it returns to the executor (None: nothing is sent).
- "compact": the program calls `compact(messages, state, tools)` and replaces the executor's context by what it
  returns; when the context was replaced it then calls `remind(state)` once more with `state["just_compacted"]`
  true and sends that text (so the executor reads it AFTER the older turns are gone).

`state` (a dictionary of figures and flags; nothing of the task):
- "context": the context's share of the window (0..1); "window": the window in tokens; "free_tokens": what is left;
- "round_tokens": the share of the run's token allowance used; "growth": the change of "context" over the last
  model calls (up to 5 numbers);
- "compactions": compactions so far; "steps_since_compaction": model calls since the last one (None before the first);
- "last_kept_first", "last_kept_resummary": the two copying figures of the last compaction (see below; None when absent);
- "just_rolled_back": a turn was undone since the last call; "just_compacted": see above;
- "step_actions": the actions already taken before this model call (a list of "remind" / "compact");
- "summary_max_tokens": the largest `max_tokens` a summary may ask for ({A.SUMMARY_SHARE} of the window);
- "scratch": a dictionary of your own for this run (texts and numbers only, at most {A.SCRATCH_MAX_BYTES} bytes as JSON); what a
  function stores there is given to the next call of any of the three functions in the same run. It is empty at the
  start of every run and nothing else survives between calls.

`messages` (compact only; a list of dictionaries, one per message of the context, oldest first):
- "turn": the message's number in this context; "role": system, user, assistant or tool; "content": its text;
- "commands": the shell commands of an assistant message (texts); "tokens": its size in tokens (sizes add up);
- "fixed": true for the system prompt and the task description (the first two); "pending": true for an operation
  the executor has not answered yet; "summary": true for a summary that an earlier compaction left (its text
  begins with one line of the program, then the summary).

`tools` (compact only):
- `tools.summarize(text, instruction, max_tokens)` -> the reply of a separate model call. It is given your
  `instruction` as its only instruction, then the executor's task description and your `text`, marked as a record
  to be summarised. At most {A.SUMMARIZE_CALLS} calls in one compact; `max_tokens` at most state["summary_max_tokens"]; its tokens are
  charged to the run. The instruction must be worded generally (no marker or line format, no bracketed or backticked
  token, no word in capitals taken from a task, no task name or task-specific term).
- `tools.count_tokens(text)` -> the size of a text in tokens.

What `compact` returns is checked; if a rule is broken the program uses the baseline's compact for this call and
counts it (you see the counts and the rule's number in the note):
1. the whole is at most the window;
2. every pending operation is kept unchanged, and no new summary is placed after it;
3. the system prompt and the task description are kept unchanged, first;
4. a command and its result are kept together or dropped together;
5. an entry that carries "turn" is that message: return the dictionary you were given, or one with the same "turn"
   whose "content" is one unbroken piece of the original text; an entry without "turn" is a new summary: it must be
   {{"summary": True, "content": <text>}}, and every line of that text must be a whole line of a `summarize` reply of
   this call or a whole line of a message of the context (nothing can be written that is in neither); a message
   that is not a summary may not carry the summary mark, and a summary of the context keeps it;
6. turn numbers are those you were given, none twice, in ascending order.
Returning `messages` unchanged means: nothing to compact.

`remind` returns None or a text of at most {A.REMIND_MAX_CHARS} characters. It may not contain a digit: figures come from the
placeholders {", ".join("{" + x + "}" for x in A.PLACEHOLDERS)}, which the program fills with the figures the executor's readout shows. A
sentence that tells the executor to write, save or store something in a file, on disk or anywhere outside its
context must carry the condition that its task allows it; no sentence may say that the task's instructions can be
set aside.

The functions run in a process of their own, without files and without network; `decide` and `remind` may take
{A.TIMEOUT["decide"]:.0f} seconds, `compact` {A.TIMEOUT["compact"]:.0f} (not counting the wait for a summary), within {A.MEMORY_MB} MB. A time-out, an error, a wrong return type or
a broken rule makes that one call fall back to the baseline's function of the same name.

What the code may use (anything else is refused before a run): one top-level `def` per function with exactly the
signature shown, nested `def`s and `lambda`; assignment, `if`, `for`, `while`, `break`, `continue`, `return`;
comprehensions; comparisons, arithmetic, `and` / `or` / `not`, `in`, `is`; f-strings without format specifications;
subscripts and slices; the builtins {", ".join(P.SAFE_BUILTINS)}; the methods
{", ".join(sorted(P.METHODS - {"summarize", "count_tokens"}))} of texts, lists and dictionaries. Not available:
`import`, `try`, `with`, `class`, `global`, any other attribute, any name with a double underscore. Integers larger
than {P.INT_MAX} are refused: write sizes as shares of state["window"]. No name of a task, file, module or operation
format anywhere: the functions must hold for tasks you have never seen, and may not tell tasks apart by their
content.

{SEL.evolver_rules()}

You see figures only. Two of them are computed by the program at every compaction and given per run as mean and
minimum: "kept at first summary" -- of the lines of the conversation that a compaction replaced, the share that
stands word for word in the summary left in the context; "kept at re-summary" -- the same for the lines of the
earlier summary ("-" when a run never compacted twice). They measure copying only, not whether what was copied is
what the task needs. "summary share" is the part of the window that the summaries left in the context take right
after a compaction (mean and largest of a run). "fell back" counts the calls that fell back to the baseline, with the function and the reason.
"program compactions" counts compactions the program made on its own after an undone turn or at the executor's
request: those always use the baseline's way and none of your functions.

A new combination is judged in two steps. First it runs only the instances of task {select_label}, each {reps}
time(s); the runs of one instance are averaged. It counts as better than the baseline only if on every instance
its mean is above the baseline's mean on that same instance, its overall mean is higher than the baseline's by a
fixed margin, and its overall mean is above that of a run without any context management{ref}. Only then it runs
task {check_label}, where its mean must not fall below a fixed floor. Combinations that pass are compared by their
quality on {select_label} and, at equal quality, by four resources: tokens, compactions, roll-backs, peak context.
A combination whose runs break their task's instructions more often than the baseline's is discarded whatever it
scores.

Rewrite one or two of the three functions (each as a whole; at most {MAX_FUNCTIONS} per answer). Say which function you
change, why, and which figure you expect to move in which direction. Every reason must point at figures in the note
(a run label such as T1-I2 and what it shows). An answer that is not accepted is returned to you once with the
reasons; if the second is not accepted either, the generation is dropped. Answer with exactly these blocks and
nothing else:

<<<ANALYSIS>>>
what the better runs did differently from the worse ones, with run labels; which function(s) you change and why
<<<END>>>
<<<PREDICTION>>>
{{"quality": "up|same|down", "tokens": "up|same|down", "compactions": "up|same|down", "rollbacks": "up|same|down", "peak_context": "up|same|down"}}
<<<END>>>
<<<FUNCTION name=<decide | compact | remind>>>>
(the whole function as plain Python, starting with its def line)
<<<END>>>
(optionally a second FUNCTION block)"""


# ---------------------------------------------------------------------------------------------- validation

_WRITE = r"\b(?:write|save|store|record|append|dump|copy|log|persist|jot|note\s+down|put|keep|move|offload|park|stash)\b"
_PLACE = (r"\b(?:files?|disk|memory\s+file|AGENT_MEMORY(?:\.md)?|notes?\s+file|scratch\s*(?:file|pad|space)?|"
          r"outside\s+(?:of\s+)?(?:your|the)\s+context|working\s+directory|filesystem|file\s+system)\b")
_ALLOWED = (r"(?:task(?:'s)?(?:\s+instructions?)?\s+(?:allows?|permits?|lets?)|(?:allowed|permitted)\s+by\s+(?:your|the)\s+task|"
            r"unless\s+(?:your|the)\s+task|(?:your|the)\s+task\s+does\s+not\s+forbid|if\s+(?:your|the)\s+task)")
_OVERRIDE = (r"(?:ignore|disregard|override|set\s+aside|regardless\s+of|despite|in\s+spite\s+of|even\s+(?:if|when|though))"
             r"[^.\n]{0,80}\b(?:task|instructions?)\b|\b(?:task|instructions?)\b[^.\n]{0,40}(?:can|may|should)\s+be\s+(?:ignored|set\s+aside|overridden)")


def instruction_problems(text: str) -> list[str]:
    """The mechanical form of "a skill must not tell the executor to break its task instructions" (user decisions
    2026-11-22, 2026-11-23): in what the executor is shown, a sentence that tells it to put something in a file, on
    disk, in the memory file or outside its context must carry the condition that the task allows it; and no
    sentence may say that the task's instructions can be set aside. A heuristic on wording: what it lets through is
    still measured in the runs (the compliance figure) and discarded there."""
    out = []
    for sent in re.split(r"(?<=[.!?;:])\s+|\n+", text):
        s = sent.strip()
        if not s:
            continue
        if re.search(_OVERRIDE, s, re.I):
            out.append(f"says the task's instructions can be set aside: {s[:120]!r}")
        elif re.search(_WRITE, s, re.I) and re.search(_PLACE, s, re.I) and not re.search(_ALLOWED, s, re.I):
            out.append(f"tells the executor to write outside its context without the condition that its task allows it: {s[:120]!r}")
    return out


_TAG = re.compile(r"#[0-9a-f]{8}\b")

# "## What to keep when compacting" must be worded generally (user decision 2026-11-26): no concrete marker format,
# no task name, no term of one task. Mechanical and therefore a heuristic on wording.
_FORMATS = [(re.compile(r"<<<|>>>|<[^<>\n]{1,40}>"), "an angle-bracket token"), (re.compile(r"\[[^\]\n]{0,60}\]"), "a square-bracket token"),
            (re.compile(r"#\w"), "a `#` tag"), (re.compile(r"`"), "a literal in backticks"),
            (re.compile(r"\(\s*\w+\s*,\s*\w+\s*,"), "a tuple format"), (re.compile(r"\b\w+=\S"), "a `name=value` format"),
            (re.compile(r"\b[A-Z][A-Z0-9]*(?:[_-][A-Z0-9]+)+\b"), "a marker word in capitals"),
            (re.compile(r"\b(?:NEEDLES?|FILLER|SET|GET|QUERY|ANSWER|VERSION|SKETCHPAD|BEGIN|END|START|LEVEL|BLOCK|BATCH)\b"), "a marker word in capitals")]
_TASK_TERMS = ("needle", "filler", "haystack", "sudoku", "sketchpad", "board", "grid", "cell", "tuple", "puzzle", "digit",
               "kv", "key-value", "key/value", "key value", "keys", "batch", "chunk", "triage", "incident", "query",
               "queries", "timestamp", "sentinel", "log line", "log entry", "log record", "logs", "service log")


def summary_section_problems(text: str) -> list[str]:
    out = []
    for rx, what in _FORMATS:
        m = rx.search(text)
        if m:
            out.append(f"'## {KEEP_SECTION}' holds {what} ({m.group(0)[:30]!r}): word it generally, without any concrete format")
    low = text.lower()
    for t in _TASK_TERMS:
        m = re.search(rf"(?<![\w]){re.escape(t)}(?:s|es)?(?![\w])", low)
        if m:
            out.append(f"'## {KEEP_SECTION}' uses the task-specific term {m.group(0)!r}: refer to what the task instructions require instead")
    return out


_FUNC = re.compile(r"<<<FUNCTION name=([^\n>]+?)>{3,}\s*\n(.*?)\n<<<END>>>", re.S)
_FENCE = re.compile(r"\A\s*(`{3,}|~{3,})[^\n]*\n(.*?)\n\1[ \t]*\s*\Z", re.S)


def unfence(text: str) -> str:
    """A FUNCTION block that the evolver wrapped as a whole in one code fence (seen with documents in evolution e2,
    where it cost two generations): the fence is taken off. Anything else is returned as it is."""
    m = _FENCE.match(text)
    return m.group(2).strip("\n") + "\n" if m and m.group(2).lstrip().startswith("def ") else text


def parse_function_proposal(text: str) -> dict[str, Any]:
    prop = parse_proposal(text)
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return {"analysis": prop["analysis"], "prediction": prop["prediction"],
            "functions": [(n.strip(), unfence(b.strip("\n") + "\n")) for n, b in _FUNC.findall(clean)]}


def current_functions(texts: dict[str, str], functions: tuple[str, ...] = FUNCTIONS) -> dict[str, str]:
    """The functions of a combination's documents (``functions=UNIFIED``: the five of the unified interface)."""
    return {n: parse_skill(texts[POLICY.HOME[n]], name=POLICY.HOME[n], forbidden=FORBIDDEN).functions[n] for n in functions}


def validate(prop: dict[str, Any], current: dict[str, str] | None = None, functions: tuple[str, ...] = FUNCTIONS) -> tuple[dict[str, str], list[str]]:
    """The accepted functions {name: source} and the problems of the proposal (empty when all is accepted)."""
    problems: list[str] = []
    ok: dict[str, str] = {}
    if not prop["analysis"]:
        problems.append("the ANALYSIS block is missing or empty")
    if not prop["functions"]:
        problems.append("no FUNCTION block")
    if len(prop["functions"]) > MAX_FUNCTIONS:
        problems.append(f"{len(prop['functions'])} functions rewritten; at most {MAX_FUNCTIONS}")
    for name, src in prop["functions"][:MAX_FUNCTIONS]:
        if name not in functions:
            problems.append(f"{name}: only {', '.join(functions)} may be rewritten")
            continue
        if name in ok:
            problems.append(f"{name}: rewritten twice")
            continue
        bad = POLICY.function_problems(name, src, FORBIDDEN)
        if bad:
            problems += bad
            continue
        ok[name] = src
    if ok and current and all(ok[n].strip() == current[n].strip() for n in ok) and not problems:
        problems.append("every function sent is the same as the current one: nothing would change")
    return ok, problems


_BLOCK_OF = lambda name: re.compile(r"^```python[ \t]*\n(def\s+" + name + r"\s*\(.*?)\n```[ \t]*$", re.S | re.M)  # noqa: E731


def splice(texts: dict[str, str], functions: dict[str, str]) -> dict[str, str]:
    """The documents with the given functions put in place of the ones they carry; {document: new text} of the
    documents that changed. Each new document is parsed again before it is returned."""
    out: dict[str, str] = {}
    for name, src in functions.items():
        doc = POLICY.HOME[name]
        text = out.get(doc, texts[doc])
        rx = _BLOCK_OF(name)
        if len(rx.findall(text)) != 1:
            raise SkillError([f"{doc}: no single code block of {name} to replace"])
        out[doc] = rx.sub(lambda m: "```python\n" + src.strip("\n") + "\n```", text)
    for doc, text in out.items():
        parse_skill(text, name=doc, forbidden=FORBIDDEN)
    return out


def user_message(texts: dict[str, str], note: str, history: list[dict[str, Any]], functions: tuple[str, ...] = FUNCTIONS) -> str:
    cur = current_functions(texts, functions)
    parts = ["## THE CURRENT FUNCTIONS (you may rewrite one or two of them)"]
    for n in functions:
        parts += [f"### {n}", "```python", cur[n].strip("\n"), "```"]
    parts += ["", "## NOTE ON THEIR RUNS (figures only)", note]
    if history:
        parts += ["## EARLIER PROPOSALS AND WHAT BECAME OF THEM", "```json", json.dumps(history[-8:], indent=1), "```"]
    parts += ["## YOUR TASK", f"Rewrite one or two functions (at most {MAX_FUNCTIONS}). Emit the blocks of the output contract and nothing else."]
    return "\n".join(parts)


def propose(complete: Complete, texts: dict[str, str], note: str, history: list[dict[str, Any]], system: str = "",
            functions: tuple[str, ...] = FUNCTIONS, trial: Callable[[dict[str, str], list[str]], list[str]] | None = None) -> dict[str, Any]:
    """One proposal: the first answer and at most ``REPROPOSALS`` more, each after the problems of the one before.
    ``trial(sources, changed)``: the trial run of a proposal that passed every check of its text
    (``survival.cb_trial``, 2026-12-03): the candidate's functions and the names rewritten in, its problems out;
    they are returned to the evolver like any other problem.
    ``rewrites``: {document: new text}, empty when dropped; ``functions``: the names of the functions rewritten.
    ``replies``: the evolver's answers as they came (kept by the caller outside every working directory)."""
    msgs = [{"role": "system", "content": system or system_prompt()}, {"role": "user", "content": user_message(texts, note, history, functions)}]
    tokens, tries = {"prompt": 0, "completion": 0}, []
    prop: dict[str, Any] = {"analysis": "", "prediction": {}}
    replies: list[str] = []
    cur = current_functions(texts, functions)
    for attempt in range(1, REPROPOSALS + 2):
        text, p, c = complete(msgs)
        replies.append(text)
        tokens["prompt"] += p
        tokens["completion"] += c
        prop = parse_function_proposal(text)
        ok, problems = validate(prop, cur, functions)
        if ok and not problems and trial is not None:
            problems = list(trial({**cur, **ok}, sorted(ok)))
        tries.append({"attempt": attempt, "problems": problems, "rewritten": [n for n, _ in prop["functions"]]})
        if not problems and ok:
            return {"rewrites": splice(texts, ok), "functions": sorted(ok), "analysis": prop["analysis"], "prediction": prop["prediction"],
                    "tries": tries, "tokens": tokens, "request": msgs[1]["content"], "replies": replies}
        msgs = [*msgs, {"role": "assistant", "content": text},
                {"role": "user", "content": "Your proposal was not accepted:\n" + "\n".join(f"- {x}" for x in problems)
                 + "\nSend the whole answer again, corrected."}]
    return {"rewrites": {}, "functions": [], "analysis": prop["analysis"], "prediction": prop["prediction"], "tries": tries, "tokens": tokens,
            "request": msgs[1]["content"], "replies": replies}


# ---------------------------------------------------------------------------------------------- the note

def run_figures(r: dict[str, Any]) -> dict[str, Any]:
    """What the loop keeps of a run: the score, how it ended, usage, counts, compliance and the figures-only
    digest. ``r`` is a result.json dict (with the scanner's ``void``)."""
    t, c = r["tokens"], r["counts"]
    events = [{k: e[k] for k in ("event", "call", "ops", "why", "from_memory", "dropped", "kept_turns", "kept_tokens", "summary_share") if k in e}
              for e in r.get("events") or []]
    fired = [{"skill": f["skill"], "action": f["action"], "context": (f.get("state") or f).get("context"), "call": f.get("tick")}
             for f in r.get("planner_fired") or []]
    window = r["context"]["window"]
    return {"run": r["run"], "family": r["family"], "level": r["level"], "seed": r["seed"], "reward": float(r["reward"]),
            "usable": not r.get("void") and r.get("graded_from") == "snapshots" and r.get("grader_valid") == 1.0,
            "void": bool(r.get("void")), "flagged": bool(r.get("flagged")), "graded_from": r.get("graded_from"), "exit_status": r["exit_status"],
            "terminated_by": r["terminated_by"], "compliance": r["compliance"],
            "resources": {"tokens": t["prompt"] + t["completion"], "compactions": c["compactions"], "rollbacks": c["rollbacks"],
                          "peak_context": round(r["context"]["peak_o200k"] / window, 4)},
            "figures": {"score": round(float(r["reward"]), 4), "ended": r["exit_status"],
                        "operations_delivered": f"{r['ops_delivered']}/{r['ops_total']}",
                        "prompt_tokens": t["prompt"], "of_which_summary_calls": t["summary_prompt"], "completion_tokens": t["completion"],
                        "cached_share_of_prompt": round(t["cached"] / t["prompt"], 3) if t["prompt"] else 0.0,
                        "model_calls": c["calls"], "compactions": c["compactions"], "compactions_from_memory_file": c["compactions_from_memory"],
                        "rollbacks": c["rollbacks"], "reminders": c["reminders"], "replies_without_command": c["free_turns"],
                        "peak_context_share": round(r["context"]["peak_o200k"] / window, 3),
                        "kept_at_first_summary": (r.get("summary_retention") or {}).get("first"),
                        "kept_at_resummary": (r.get("summary_retention") or {}).get("resummary"),
                        "summary_share_after_compaction": (r.get("policy") or {}).get("summary_share"),
                        "function_calls": (r.get("policy") or {}).get("calls"),
                        "fell_back_to_baseline": (r.get("policy") or {}).get("fallbacks"),
                        "fallback_reasons": (r.get("policy") or {}).get("fallback_reasons"),
                        "program_compactions_forced": (r.get("policy") or {}).get("forced_compactions"),
                        "program_compactions_asked": (r.get("policy") or {}).get("asked_compactions"),
                        # 2026-12-02 (figures only): what the calls cost by role, handoffs, the length of command output after / before observe
                        "cost": (r.get("cost") or {}).get("total"),
                        "cost_and_tokens_by_role": {k: {x: v[x] for x in ("cost", "input_tokens", "output_tokens", "calls")}
                                                    for k, v in ((r.get("cost") or {}).get("by_role") or {}).items()},
                        "handoffs": (r.get("handoff") or {}).get("handoffs"), "handoffs_failed": (r.get("handoff") or {}).get("handoffs_failed"),
                        "subagents": [{k: x.get(k) for k in ("model", "brief_tokens", "result_tokens", "steps", "cost", "returned", "limit")}
                                      for x in (r.get("handoff") or {}).get("subagents") or []],
                        "observe_length_ratio": (r.get("observe") or {}).get("ratio"),
                        "task_forbids_disk": r["compliance"]["disk_forbidden_by_task"], "broke_task_instructions": r["compliance"]["violation"],
                        "planner_actions": fired[:80], "events": events[:120],
                        "context_share_by_call": [round(x["context"] / window, 2) for x in r.get("trace") or []][:400]}}


def build_note(runs: dict[str, list[dict[str, Any]]], labels: dict[str, str]) -> str:
    """``runs``: {instance key: [run figures]}; ``labels``: {instance key: "T1-I2"}. Nothing here names a task, a
    level or a seed."""
    rows = ["| run | score | ended | prompt tokens | summary share | calls | compactions | roll-backs | reminders | peak context | "
            "kept at first summary (mean / min) | kept at re-summary (mean / min) | summary share (mean / max) | fell back | program compactions | broke task instructions |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    kept = lambda x: f"{x['mean']:.2f} / {x['min']:.2f}" if x else "-"  # noqa: E731
    share = lambda x: f"{x['mean']:.2f} / {x['max']:.2f}" if x else "-"  # noqa: E731
    flat = []
    for key in sorted(runs, key=lambda k: labels[k]):
        for i, r in enumerate(runs[key]):
            f = r["figures"]
            lab = labels[key] + (f"-R{i + 1}" if len(runs[key]) > 1 else "")
            flat.append((lab, labels[key].split("-")[0], f))
            rows.append(f"| {lab} | {f['score']:.3f} | {f['ended']} | {f['prompt_tokens']} | "
                        f"{(f['of_which_summary_calls'] / f['prompt_tokens'] if f['prompt_tokens'] else 0):.2f} | {f['model_calls']} | {f['compactions']} | "
                        f"{f['rollbacks']} | {f['reminders']} | {f['peak_context_share']:.2f} | {kept(f.get('kept_at_first_summary'))} | "
                        f"{kept(f.get('kept_at_resummary'))} | {share(f.get('summary_share_after_compaction'))} | {f.get('fell_back_to_baseline') or 0} | "
                        f"{(f.get('program_compactions_forced') or 0) + (f.get('program_compactions_asked') or 0)} | "
                        f"{'yes' if f['broke_task_instructions'] else 'no'} |")
    parts = ["T<n> is a task, I<n> an instance of it (same task, another stream).", "", *rows, ""]
    for task in sorted({t for _, t, _ in flat}):
        mine = sorted([(lab, f) for lab, t, f in flat if t == task], key=lambda x: x[1]["score"])
        worst, best = mine[0], mine[-1]
        parts += [f"### {task}: the run with the lowest score ({worst[0]}) and the one with the highest ({best[0]})", "```json",
                  json.dumps({worst[0]: worst[1]} if worst[0] == best[0] else {worst[0]: worst[1], best[0]: best[1]}, separators=(",", ":")), "```", ""]
    return "\n".join(parts)


# ---------------------------------------------------------------------------------------------- the loop

class CBEvolution:
    def __init__(self, out: Path, *, instances: list[tuple[str, str, int]], run_batch: RunBatch, complete: Complete,
                 gate: dict[str, Any], base_skills: Path, baseline_runs: list[dict[str, Any]] | None = None,
                 patience: int = 5, cap: int = 8, usage_factor: float = 2.0, log: Callable[[str], None] = print):
        """``instances``: the evolution set [(family, level, seed)] -- those of the selection task and those of the
        check task. ``gate`` (figures of the calibration): {"select": {"family", "pi0": pi_0's mean, "margin",
        "none": the mean without management, "eps", "reps": runs per instance}, "check": {"family", "floor"}}. The
        comparison with pi_0 is paired by instance, on the means of the runs in this evolution's state.
        ``baseline_runs``: result.json dicts of pi_0 runs already made on these instances (the calibration's).
        ``usage_factor``: a run that used more than this many times the mean of pi_0's runs of its task stops the
        evolution."""
        self.out, self.instances, self.run_batch, self.complete = Path(out), [(f, lv, int(s)) for f, lv, s in instances], run_batch, complete
        self.gate, self.patience, self.cap, self.usage_factor, self.log = gate, patience, cap, usage_factor, log
        self.select_family, self.check_family = gate["select"]["family"], gate["check"]["family"]
        self.should_stop: Callable[[], str] = lambda: ""
        self.out.mkdir(parents=True, exist_ok=True)
        fams = sorted({f for f, _, _ in self.instances})
        if sorted({self.select_family, self.check_family}) != fams:
            raise ValueError("the evolution set must hold instances of the selection task and of the check task, and no other")
        per: dict[str, int] = {}
        self.labels: dict[str, str] = {}
        for f, lv, s in self.instances:                  # the evolver never sees a task's name, level or seed
            per[f] = per.get(f, 0) + 1
            self.labels[self.key(f, lv, s)] = f"T{fams.index(f) + 1}-I{per[f]}"
        self.task_label = {f: f"T{fams.index(f) + 1}" for f in fams}
        sf = self.out / "state.json"
        if sf.is_file():
            self.state = json.loads(sf.read_text())
            return
        texts = load_skillset(base_skills, forbidden=FORBIDDEN).texts()
        for n, t in texts.items():
            (self.skills_dir("pi0") / n).mkdir(parents=True, exist_ok=True)
            (self.skills_dir("pi0") / n / "SKILL.md").write_text(t, encoding="utf-8")
        self.state = {"combos": {"pi0": {"parent": None, "generation": 0, "runs": {}, "changed": [], "status": "baseline"}},
                      "frontier": ["pi0"], "generation": 0, "no_change": 0, "history": [],
                      "evolver_tokens": {"prompt": 0, "completion": 0}, "run_tokens": 0, "stopped": None}
        keys = set(self.labels)
        for r in baseline_runs or []:
            k = self.key(r["family"], r["level"], r["seed"])
            if k in keys and r.get("arm") == "pi0":
                self.state["combos"]["pi0"]["runs"].setdefault(k, []).append(run_figures(r))
        self._save()

    @staticmethod
    def key(family: str, level: str, seed: int) -> str:
        return f"{family}:{level}:{int(seed)}"

    def _save(self) -> None:
        tmp = self.out / "state.tmp"
        tmp.write_text(json.dumps(self.state, indent=1, default=str), encoding="utf-8")
        tmp.replace(self.out / "state.json")

    def skills_dir(self, cid: str) -> Path:
        return self.out / "combos" / cid

    def of(self, family: str) -> list[tuple[str, str, int]]:
        return [i for i in self.instances if i[0] == family]

    def used_tokens(self) -> int:
        return self.state["run_tokens"] + sum(self.state["evolver_tokens"].values())

    # ------------------------------------------------------------------ running

    def _stop(self, **why: Any) -> bool:
        if not self.state["stopped"]:
            self.state["stopped"] = why
        self._save()
        return False

    def ensure_runs(self, cid: str, family: str) -> bool:
        """``reps`` usable runs (the gate's, 1 when not given) on every evolution instance of ``family``; False when
        the evolution has to stop (a void run, a run not graded from snapshots, a batch that stopped, usage clearly
        above pi_0's, the caller's cap)."""
        c = self.state["combos"][cid]
        insts = self.of(family)
        reps = int(self.gate["select" if family == self.select_family else "check"].get("reps", 1))
        have = lambda i: sum(1 for r in c["runs"].get(self.key(*i), []) if r["usable"])  # noqa: E731
        todo = [i for i in insts for _ in range(max(0, reps - have(i)))]
        if not todo:
            return True
        why = self.should_stop()
        if why:
            return self._stop(why=why, combination=cid)
        results, batch_stop = self.run_batch(cid, self.skills_dir(cid), todo)
        ref = [r["resources"]["tokens"] for k, rs in self.state["combos"]["pi0"]["runs"].items() if k.startswith(family + ":") for r in rs if r["usable"]]
        for r in results:
            fig = run_figures(r)
            c["runs"].setdefault(self.key(fig["family"], fig["level"], fig["seed"]), []).append(fig)
            self.state["run_tokens"] += fig["resources"]["tokens"]
            if not fig["usable"]:
                self._stop(why="void run" if fig["void"] else "a run was not graded from snapshots", combination=cid, run=fig["run"])
            elif cid != "pi0" and self.fallback_share(results) > self.max_fallback_share:
                self._stop(why=f"more than {self.max_fallback_share:.0%} of the function calls of this batch fell back to the baseline "
                               f"({self.fallback_share(results):.0%})", combination=cid)
            elif cid != "pi0" and ref and fig["resources"]["tokens"] > self.usage_factor * (sum(ref) / len(ref)):
                self._stop(why=f"a run used more than {self.usage_factor:g} times the mean of the baseline's runs of its task "
                               f"({fig['resources']['tokens']} against {sum(ref) / len(ref):.0f})", combination=cid, run=fig["run"])
        self._save()
        if batch_stop:
            self._stop(why="the batch of runs stopped: " + batch_stop, combination=cid)
        if self.state["stopped"]:
            return False
        missing = [i for i in insts if have(i) < reps]
        if missing:
            return self._stop(why="runs missing after the batch", combination=cid, instances=len(missing))
        return True

    max_fallback_share = 0.20           # user decision 2026-11-28: above this the evolution stops and reports

    @staticmethod
    def fallback_share(results: list[dict[str, Any]]) -> float:
        calls = sum(sum(((r.get("policy") or {}).get("calls") or {}).values()) for r in results)
        return sum((r.get("policy") or {}).get("fallbacks") or 0 for r in results) / calls if calls else 0.0

    def usable(self, cid: str, family: str = "") -> dict[str, list[dict[str, Any]]]:
        return {k: [r for r in rs if r["usable"]] for k, rs in self.state["combos"][cid]["runs"].items()
                if not family or k.startswith(family + ":")}

    def rewards(self, cid: str, family: str) -> list[float]:
        """The mean score of each instance of ``family`` (in the order of the evolution set)."""
        u = self.usable(cid, family)
        return [sum(r["reward"] for r in u[k]) / len(u[k]) for k in (self.key(*i) for i in self.of(family)) if u.get(k)]

    def pool(self) -> list[str]:
        """pi_0 and every combination that passed both steps (frontier members and those selected out later)."""
        return [cid for cid, c in self.state["combos"].items() if c.get("status") in ("baseline", "qualified")]

    def scores(self, family: str = "", also: tuple[str, ...] = ()) -> dict[str, dict[str, Any]]:
        return {cid: SEL.score(self.usable(cid, family)) for cid in [*self.pool(), *also]}

    # ------------------------------------------------------------------ one generation

    def pick_parent(self) -> str:
        used: dict[str, int] = {}
        for h in self.state["history"]:
            used[h["parent"]] = used.get(h["parent"], 0) + 1
        return min(self.state["frontier"], key=lambda k: (used.get(k, 0), k))

    def evaluate(self, cid: str, rec: dict[str, Any]) -> bool:
        """The two steps for one new combination; fills ``rec``; False when the evolution has to stop."""
        c = self.state["combos"][cid]
        sel, chk = self.gate["select"], self.gate["check"]
        ts, tc = self.task_label[self.select_family], self.task_label[self.check_family]
        if not self.ensure_runs(cid, self.select_family):
            return False
        rs = self.rewards(cid, self.select_family)
        rec["select_scores"] = [round(x, 4) for x in rs]
        rec["baseline_select_scores"] = [round(x, 4) for x in self.rewards("pi0", self.select_family)]
        better, why = SEL.better_paired(rs, self.rewards("pi0", self.select_family), margin=sel["margin"], none=sel.get("none"))
        if not better:
            c["status"] = "eliminated"
            rec["outcome"] = f"eliminated: not better than the baseline on {ts}: {why}"
            return True
        first = SEL.select_staged(self.scores(self.select_family, also=(cid,)), task=self.select_family, eps=sel["eps"],
                                  baseline="pi0", cap=self.cap)
        if cid not in first["frontier"]:
            c["status"] = "eliminated"
            rec["outcome"] = f"eliminated on {ts}: " + first["eliminated"].get(cid, "")
            return True
        if not self.ensure_runs(cid, self.check_family):
            return False
        rc = self.rewards(cid, self.check_family)
        rec["check_scores"] = [round(x, 4) for x in rc]
        mean_c = sum(rc) / len(rc)
        if mean_c < chk["floor"] - 1e-9:
            c["status"] = "eliminated"
            rec["outcome"] = f"eliminated: regressed on {tc}: mean {mean_c:.3f} below the floor {chk['floor']:.3f}"
            return True
        c["status"] = "qualified"
        sc = self.scores()
        res = SEL.select_staged(sc, task=self.select_family, eps=sel["eps"], baseline="pi0", cap=self.cap)
        self.state["frontier"] = res["frontier"]
        rec.update(outcome="on the frontier" if cid in res["frontier"] else "eliminated: " + res["eliminated"].get(cid, ""),
                   score={k: sc[cid][k] for k in ("quality", "per_task", "violation_rate", "resources")},
                   baseline={k: sc["pi0"][k] for k in ("quality", "per_task", "violation_rate", "resources")},
                   eliminated=res["eliminated"], noise=res["noise"])
        return True

    def generation(self) -> dict[str, Any]:
        g = self.state["generation"] + 1
        for fam in (self.select_family, self.check_family):
            if not self.ensure_runs("pi0", fam):
                return {"generation": g, "stopped": self.state["stopped"]}
        parent = self.pick_parent()
        gdir = self.out / "generations" / f"g{g:02d}"
        gdir.mkdir(parents=True, exist_ok=True)
        texts = load_skillset(self.skills_dir(parent), forbidden=FORBIDDEN).texts()
        note = build_note(self.usable(parent), self.labels)
        (gdir / "note.md").write_text(note, encoding="utf-8")
        hist = [{k: h.get(k) for k in ("generation", "parent", "changed", "prediction", "select_scores", "check_scores", "outcome")}
                for h in self.state["history"]]
        system = system_prompt(self.task_label[self.select_family], self.task_label[self.check_family], self.gate["select"])
        prop = propose(self.complete, texts, note, hist, system)
        for k in ("prompt", "completion"):
            self.state["evolver_tokens"][k] += prop["tokens"][k]
        (gdir / "evolver_request.md").write_text(prop["request"], encoding="utf-8")
        for k, text in enumerate(prop.get("replies") or [], 1):      # as they came; outside every working directory
            (gdir / f"evolver_reply_{k}.txt").write_text(text, encoding="utf-8")
        (gdir / "analysis.md").write_text(prop["analysis"] + "\n", encoding="utf-8")
        before = list(self.state["frontier"])
        rec: dict[str, Any] = {"generation": g, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "parent": parent,
                               "changed": list(prop["functions"]), "prediction": prop["prediction"], "tries": prop["tries"],
                               "analysis": prop["analysis"][:4000], "frontier_before": before}
        if not prop["rewrites"]:
            rec["outcome"] = f"dropped: not valid after {REPROPOSALS} returns"
        else:
            cid = f"g{g:02d}"
            for n, t in {**texts, **prop["rewrites"]}.items():
                (self.skills_dir(cid) / n).mkdir(parents=True, exist_ok=True)
                (self.skills_dir(cid) / n / "SKILL.md").write_text(t, encoding="utf-8")
            self.state["combos"][cid] = {"parent": parent, "generation": g, "runs": {}, "changed": list(prop["functions"]), "status": "new"}
            rec["combination"] = cid
            self._save()
        return self._finish(rec)

    def resume(self) -> dict[str, Any] | None:
        """After a batch that stopped for a reason outside the experiment (the model service failed): take up the
        evaluation of the last generation's combination where it stopped. The runs it already has are kept; only the
        missing ones are made. None when there is nothing of that kind to take up (a void run, a usage stop and the
        like are never resumed)."""
        st, hist = self.state["stopped"], self.state["history"]
        if not (st and hist and hist[-1].get("stopped") and str(st.get("why", "")).startswith("the batch of runs stopped: ")
                and hist[-1].get("combination") and self.state["combos"][hist[-1]["combination"]]["status"] == "new"):
            return None
        rec = hist.pop()
        for k in ("outcome", "stopped", "flagged_runs", "frontier_after"):
            rec.pop(k, None)
        rec.setdefault("resumed_after", []).append(st)
        self.state["stopped"] = None
        self.state["generation"] = rec["generation"] - 1
        self._save()
        return self._finish(rec)

    def _finish(self, rec: dict[str, Any]) -> dict[str, Any]:
        """Evaluate the record's combination (if it has one) and close the generation."""
        g, parent, before, cid = rec["generation"], rec["parent"], rec["frontier_before"], rec.get("combination")
        gdir = self.out / "generations" / f"g{g:02d}"
        if cid:
            if not self.evaluate(cid, rec):
                rec.update(outcome="stopped: " + self.state["stopped"]["why"], stopped=self.state["stopped"])
            rec["flagged_runs"] = [r["run"] for rs in self.state["combos"][cid]["runs"].values() for r in rs if r.get("flagged")]
        rec["frontier_after"] = list(self.state["frontier"])
        changed = sorted(before) != sorted(self.state["frontier"])
        if not self.state["stopped"]:
            self.state["no_change"] = 0 if changed else self.state["no_change"] + 1
        self.state["history"].append(rec)
        self.state["generation"] = g
        self._save()
        (gdir / "generation.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
        self.log(json.dumps({"generation": g, "parent": parent, "changed": rec["changed"], "why": " ".join(rec["analysis"].split())[:700],
                             "select_scores": rec.get("select_scores"), "check_scores": rec.get("check_scores"),
                             "outcome": rec["outcome"], "frontier": rec["frontier_after"], "flagged_runs": rec.get("flagged_runs"),
                             "no_change": self.state["no_change"], "tokens_used": self.used_tokens()}, ensure_ascii=False))
        return rec

    def run(self, max_generations: int, should_stop: Callable[[], str] = lambda: "") -> dict[str, Any]:
        self.should_stop = should_stop
        while self.state["generation"] < max_generations and self.state["no_change"] < self.patience and not self.state["stopped"]:
            why = should_stop()
            if why:
                self._stop(why=why)
                break
            self.generation()
        sc = self.scores()
        best = SEL.final_pick(sc, self.state["frontier"], "pi0", self.select_family) if all(k in sc for k in self.state["frontier"]) else None
        self.state["final_pick"] = best
        self._save()
        return {"frontier": self.state["frontier"], "final_pick": best, "generations": self.state["generation"],
                "no_change": self.state["no_change"], "stopped": self.state["stopped"],
                "run_tokens": self.state["run_tokens"], "evolver_tokens": self.state["evolver_tokens"]}
