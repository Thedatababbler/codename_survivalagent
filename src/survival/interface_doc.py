"""What an evolver is told about the unified interface (user decision 2026-12-02, "给进化者的接口说明").

Mechanism and rules only: how a call is charged, the price list, when each function is called, the rules of a
sub-agent, the hard limits. No advice: nothing here says when handing off or compacting is the better choice, and
``advice_problems`` refuses a description (or an addition to it) that does. The figures in the text are read from
the run's configuration and price list, never written by hand.
"""

from __future__ import annotations

import re
from typing import Any

from survival.policy_ast import MAX_CHARS

SETTINGS = ("stream", "chain")      # the ContextBench setting; the local stack (questions, a chain of them)

# a sentence that tells the reader what is wise: a word of advice in a sentence that names one of the actions
_ADVICE = re.compile(r"\b(?:should|shouldn't|ought|recommend\w*|advis\w*|suggest\w*|prefer\w*|better|best|wise\w*|worth\w*|"
                     r"consider\w*|try\s+to|tip|ideal\w*|good\s+idea|rule\s+of\s+thumb|usually\s+pays|pays\s+off|avoid\w*|"
                     r"make\s+sure|be\s+careful|sensible|reasonable\s+to|aim\s+to|it\s+helps|helpful\s+to)\b", re.I)
_ACTION = re.compile(r"\b(?:hand(?:s|ed|ing)?[\s-]?off|handoff\w*|compact\w*|fold\w*|summar\w*|remind\w*|sub-?agent\w*|spawn\w*|"
                     r"observe\w*|give[\s_]up|budget\w*|cost\w*)\b", re.I)
_WHEN = re.compile(r"\b(?:when|whenever|once|as\s+soon\s+as|before|after|if)\b[^.;:\n]{0,80}\b(?:is\s+the\s+time\s+to|is\s+the\s+moment\s+to|"
                   r"it\s+is\s+time\s+to)\b", re.I)


def advice_problems(text: str) -> list[str]:
    """Sentences of ``text`` that read as advice on when or how to use the actions ('' list: facts only)."""
    out = []
    for sent in re.split(r"(?<=[.;:!?])\s+|\n{2,}|\n(?=[-*] )", text):
        s = " ".join(sent.split())
        if not s:
            continue
        m = _ADVICE.search(s)
        if (m and _ACTION.search(s)) or _WHEN.search(s):
            out.append(f"reads as advice ({(m.group(0) if m else 'time to')!r}): {s[:120]}")
    return out


def _prices(prices: dict[str, Any], unit: str) -> str:
    if not prices:
        return "(no price list in this run)"
    rows = [f"- `{m}`: input {v['input']}, output {v['output']}" for m, v in sorted(prices.items())]
    return "\n".join(rows) + (f"\nUnit: {unit}." if unit else "")


def text(setting: str, *, prices: dict[str, Any], unit: str = "", models: dict[str, Any] | None = None,
         limits: dict[str, Any] | None = None) -> str:
    """The description for an evolver of the given setting. ``prices``: {model: {"input", "output"}};
    ``models``: {"executor", "summary", "subagent", "subagent_models": {key: model}}; ``limits``: the figures of the
    run's configuration that the text states (``max_folds``, ``max_handoffs``, ``sub_max_steps``, ``sub_max_window``,
    ``sub_max_budget``, ``sub_budget_share``, ``result_max_tokens``, ``spawns_per_handoff``, ``summarize_calls``,
    ``summary_share``, ``decides_per_call``, ``cost_limit``)."""
    if setting not in SETTINGS:
        raise ValueError(setting)
    m, lim = dict(models or {}), dict(limits or {})
    g = lambda k, d="(set by the run)": lim.get(k, d)  # noqa: E731
    subs = m.get("subagent_models") or {}
    chain = setting == "chain"
    budget = (
        "Every level of budget is a hard limit in cost, checked before a call is made: a call whose input plus the "
        "smallest useful output does not fit what is left is not made. The levels are the sub-agent's own limit, the "
        "session's budget (one budget for all its questions), a safety cap, and the batch's cap. When the session's "
        "budget cannot hold the next call the session ends and the questions without a final answer are recorded as "
        "not answered." if chain else
        f"A run of this setting has a hard limit on cost ({g('cost_limit', 'none in this run')}). Every model call of the run -- the "
        "executor's, a summary's, a sub-agent's -- reserves its input and the largest reply it accepts before it is made; a call "
        "the limit does not hold is not made. A summary or a sub-agent that is refused this way fails that one action; it is "
        "written down and is not a fall-back. When the executor's next call does not fit, no further operation is delivered, "
        "the run ends there and is graded on its context as it is then: an operation that was never delivered scores nothing. "
        "The numbers of compactions and of handoffs of a run have hard limits of their own (below). The run also has a safety "
        "cap in tokens; a sub-agent's limit is never more than a set share of what is left under the limits.")
    give_up = ('- "give_up" (a session of several questions only): the open question is closed as not answered and the next one '
               "arrives; what is left of the budget stays for the later questions. With a single question it is written down "
               "and nothing happens.\n" if chain else "")
    return f"""## How a model call is charged

Every model call is charged by one rule, whoever makes it (the executor, a sub-agent, `tools.summarize`):

    cost = input tokens x the model's input price + output tokens x the model's output price

The token numbers are the program's own counts. There is no other rule for a handoff: the brief is part of the
sub-agent's context and is charged as its input on every one of its calls; the result that comes back is part of the
executor's context from then on and is charged as its input on every later call.

The price list of this experiment (fixed before it started; it does not change):
{_prices(prices, unit)}
Models: executor `{m.get('executor', '-')}`, summaries `{m.get('summary', '-')}`, sub-agent (default) `{m.get('subagent', '-')}`{
    '; `tools.spawn(model=...)` accepts ' + ', '.join(f'"{k}" (`{v}`)' for k, v in sorted(subs.items())) if subs else '; `tools.spawn` accepts no other model'}.

{budget}

## When each function is called

Before every model call of the executor the program asks `decide(state)` up to {g('decides_per_call', 3)} times, with a fresh state each
time, until it answers "none" or names an action already taken before this call.
- "remind": the program calls `remind(state)` and sends the text it returns to the executor (None: nothing is sent).
- "compact": the program calls `compact(messages, state, tools)` and replaces the executor's context by what it
  returns; when the context was replaced it calls `remind(state)` once more with `state["just_compacted"]` true.
- "handoff": the program calls `handoff(messages, state, tools)` and replaces the executor's context by what it
  returns. A call that returns the context unchanged without having started a sub-agent is not counted as a handoff
  and costs nothing. A call that started a sub-agent is counted (one handoff, whatever became of it) and what it
  spent stays spent; it has failed when the sub-agent failed or the context stays as it was. A result that breaks a
  rule changes nothing; the program then compacts with the baseline's `compact`. `handoff` may return a context
  other than the one it was given only in a call that has called `tools.spawn`; without that the whole call falls
  back. A rewrite that keeps only pieces of the original text and uses no sub-agent is a `compact`.
{give_up}- An action that the run does not allow, or whose count is used up (compactions: {g('max_folds')}; handoffs: {g('max_handoffs')}), is
  written down and nothing is managed before that call.
`observe(output, state)` is called on the output of every command of the executor before it enters the context. It
returns the output, or pieces of it in their order joined by the line `[... omitted ...]`; anything else is replaced
by the output as it was. It is not called on a sub-agent's output.

## The state

Figures and flags only; nothing of the task. Besides the figures of the context:
- "prices": the price list above; "models": the models above;
- "cost_used": the cost of the run so far, all roles together; "cost_left": what is left under the run's hard limit
  on cost, after what is reserved (None where the run has none); "budget_used_share" where there is a budget;
- "step_cost": about what the executor's next call costs: its context as it is now as input and the mean length of
  its replies so far as output. The executor's readout shows the same figure; a function cannot change it;
- "compactions" and "folds_left": the compactions done and those left under the run's limit; "allow_fold": false
  in a run without compaction;
- "handoffs", "handoffs_failed", "handoffs_left": the handoffs counted (those that started a sub-agent), those of
  them that failed, and those left under the run's limit; "allow_handoff": false in a run without sub-agents;
- "sub_max_steps", "sub_max_window", "sub_max_budget": the largest values `tools.spawn` is given.

## The tools

- `tools.summarize(text, instruction, max_tokens)` (`compact`, `handoff`): the reply of a separate model call, charged
  by the rule above. At most {g('summarize_calls', 4)} calls in one function call; `max_tokens` at most {g('summary_share', 0.25)} of the window.
- `tools.count_tokens(text)`: the size of a text in tokens.
- `tools.spawn(brief, carry, budget, max_steps, window, model, instruction)` (`handoff` only): runs a sub-agent and returns its
  result as a text. `instruction` (may be left out) is a text of the function's own, placed before the brief; it is
  held to the rules of a `summarize` instruction (worded generally). At most {g('spawns_per_handoff', 2)} calls in one `handoff`. Every line of `brief` and of `carry` must be a whole line
  of a message of the context or of a `summarize` reply of this call. The result begins with the line
  `[Sub-agent result]` and is at most {g('result_max_tokens')} tokens; it must be placed in the returned context as it is.

## The sub-agent

- It starts with its own system prompt, the brief and the carry; it sees nothing else of the executor's context.
- It has no compaction, no memory file, cannot start another agent, and its command output enters its context
  unchanged (cut at a fixed length).
- Its limits are the arguments of `tools.spawn`: `budget` (cost), `max_steps`, `window` (0: the largest allowed). None
  can exceed the configured largest value (steps {g('sub_max_steps')}, window {g('sub_max_window')}, cost {g('sub_max_budget')}) or
  {g('sub_budget_share')} of what is left.
- Before each of its steps the program checks whether one more step and a closing call still fit every limit. When
  one does not, the program tells it to reply with its conclusion at once; that closing call is reserved for.
- A sub-agent that ends without a conclusion has failed: a fixed note comes back in place of a result, and what it
  spent stays spent.
- It runs in a sandbox of its own under the same rules as the executor.
- Per sub-agent the record holds: the model, the length of the brief and of the result, the steps, the cost,
  whether it returned, and the limit it reached.

## What is checked

Every return value is checked. A time-out, an error, a wrong type or a broken rule makes that one call fall back to
the baseline's function of the same name (for `handoff`: to no handoff) and is counted with its reason.

The text of a function is at most {MAX_CHARS} characters; a longer one is not accepted."""
