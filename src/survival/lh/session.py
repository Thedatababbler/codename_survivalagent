"""One session of the local stack: an executor answers a chain of questions under one hard budget
(docs/survival_local_handoff.md 2.3, 2.4, 2.4b; decisions 4, 5, 12 of 2026-12-02; section 7: cost).

Budgets are in cost (``survival.cost``: tokens x the model's prices; with every price 1 a cost is a token count).
Every level -- sub-agent, session, safety cap, batch -- is a hard limit checked before a call is made.

A single question is a chain of one. The program, never a function, enforces:

- the window: before every call the context plus the smallest useful output must fit it; when it does not, the
  program folds with the fixed ``compact`` (when folding is allowed and folds are left) or drops the oldest turns;
- the budget: every model call (executor, sub-agent, summary) reserves on the session's budget before it is made
  (``survival.lh.backends.Client.call``); when the next call does not fit, the session ends and the questions that
  have no final answer are recorded as not answered;
- the switches of a control group: ``allow_fold`` / ``allow_handoff`` / ``max_folds`` / ``max_handoffs``. An action
  ``decide`` chooses that is not allowed is written down as a diagnostic and nothing is managed in that step;
- ``give_up`` (chain mode only): the open question is closed as not answered and the next one arrives;
- a sub-agent (section 7.2): no fold, no memory, no agent of its own, the fixed ``observe``; its own window, step
  and cost limits (``tools.spawn``'s arguments, never above the configured maxima and what is left). Near any of
  them the program asks it for its conclusion at once (one call, reserved for); when none comes the handoff has
  failed: a fixed note is returned and what was spent stays spent.

State is saved after every step (``state.json``); the ledger (``ledger.jsonl``) is the truth of what was spent. A
session that stopped on an upstream error, or was killed, is taken up from its last saved step: the budget is
restored from the ledger, so what the lost step spent stays booked and nothing is booked twice.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from survival import cost as COST
from survival.lh import policy as POL
from survival.lh.backends import BackendError, Client, Ledger, OutOfBudget, UpstreamError
from survival.lh.budget import Budget
from survival.lh.toolenv import ToolEnv

ROOT = Path(__file__).resolve().parents[3]
PROMPTS = ROOT / "configs" / "lh_prompts"
ANSWER = re.compile(r"^[ \t]*FINAL ANSWER[ \t]*:[ \t]*(.*)\Z", re.S | re.M)
COMMAND = re.compile(r"^[ \t`]*(search|open)[ \t]+([^\n`]+?)[ \t`]*$", re.M)
FENCE = re.compile(r"```(?:bash|sh)?[ \t]*\n(.*?)\n```", re.S)
OUTPUT_HEAD = "[output]"
WRAP = ("[limit] You are at your {limit} limit and cannot go on. Reply now with your conclusion and nothing else, in the "
        "form `FINAL ANSWER: <what you established, with the identifiers of your sources; say plainly what you could "
        "not establish>`.")
FAIL_NOTE = POL.CBP.LH_FAILED
SLACK = 64                               # tokens of framing around a step that the estimates do not itemise
FIRST_OUTPUT = 256                       # the output assumed for a step before any reply was seen
READOUT = re.compile(r"^\[resources: budget (\d+)% used \| context (\d+)% \| next step ~([0-9.]+)(?: \| [^\]]*)?\]$", re.M)
HINT = ("Your reply had no action. End your reply with exactly one of: `search <words>`, `open <docid> [part]`, "
        "`FINAL ANSWER: <answer>`.")


class Interrupted(RuntimeError):
    """The session stopped before its end and can be taken up again (an upstream error after every retry)."""


@dataclass
class Arm:
    name: str
    policy: str = ""
    allow_fold: bool = False
    allow_handoff: bool = False
    max_folds: int = 0
    max_handoffs: int = 0
    prior: str = ""                      # a file of advice written by a person, added to the system prompt ("人工先验")

    @classmethod
    def load(cls, path: Path | str) -> "Arm":
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        a = cls(**{k: d[k] for k in ("name", "policy", "allow_fold", "allow_handoff", "max_folds", "max_handoffs")}, prior=str(d.get("prior") or ""))
        if not a.policy and (a.allow_fold or a.allow_handoff):
            raise ValueError(f"{path}: a group that folds or hands off needs a policy")
        return a

    def prior_text(self) -> str:
        """The person's advice of this group ('' when the group has none). The text is the user's: an empty file
        means it was not given yet, and the group does not run."""
        if not self.prior:
            return ""
        f = ROOT / self.prior
        text = "\n".join(ln for ln in f.read_text(encoding="utf-8").splitlines() if not ln.startswith("<!--")).strip() if f.is_file() else ""
        if not text:
            raise ValueError(f"{f}: the advice of the group {self.name} has not been written yet (it is the user's to give)")
        return text


@dataclass
class Limits:
    window: int
    session_budget: float                # cost, in the unit of the price list (tokens when every price is 1)
    safety_cap: float
    max_steps_per_question: int = 60
    max_format_errors: int = 5
    sub_max_steps: int = 20              # the most steps tools.spawn may give
    sub_budget_share: float = 0.5        # the most of what is left that one sub-agent may be given
    sub_max_window: int = 0              # the largest window of a sub-agent (0: the executor's)
    sub_max_budget: float = 0.0          # the largest cost of one sub-agent (0: only the share above)
    result_max_tokens: int = 1200
    observe_max_tokens: int = 3000
    min_output_tokens: int = 64
    k: int = 5
    snippet_chars: int = 2000
    part_chars: int = 8000
    shell: bool = False

    @classmethod
    def load(cls, n_questions: int, path: Path | str | None = None, **over: Any) -> "Limits":
        d = yaml.safe_load(Path(path or ROOT / "configs" / "lh_run.yaml").read_text(encoding="utf-8"))
        r, s = {**d["run"], **{k: v for k, v in over.items() if k in d["run"]}}, {**d["search"], **{k: v for k, v in over.items() if k in d["search"]}}
        budget = float(r["session_budget"]) or float(r["task_budget"]) * n_questions
        return cls(window=int(r["window"]), session_budget=budget, safety_cap=float(r["safety_cap"]),
                   max_steps_per_question=int(r["max_steps_per_question"]), max_format_errors=int(r["max_format_errors"]),
                   sub_max_steps=int(r["sub_max_steps"]), sub_budget_share=float(r["sub_budget_share"]),
                   sub_max_window=int(r["sub_max_window"]), sub_max_budget=float(r["sub_max_budget"]),
                   result_max_tokens=int(r["result_max_tokens"]), observe_max_tokens=int(r["observe_max_tokens"]),
                   min_output_tokens=int(r["min_output_tokens"]), k=int(s["k"]), snippet_chars=int(s["snippet_chars"]),
                   part_chars=int(s["part_chars"]), shell=bool(s["shell"]))


def parse_action(text: str, shell: bool = False) -> tuple[str, str] | None:
    """("answer", text) | ("command", line) | None: the earliest action of a reply."""
    found: list[tuple[int, str, str]] = []
    m = ANSWER.search(text)
    if m:
        found.append((m.start(), "answer", m.group(1).strip()))
    m = COMMAND.search(text)
    if m:
        found.append((m.start(), "command", f"{m.group(1)} {m.group(2).strip()}"))
    if shell:
        m = FENCE.search(text)
        if m and m.group(1).strip():
            found.append((m.start(), "command", m.group(1).strip()))
    if not found:
        return None
    _, kind, value = min(found)
    return kind, value


class Agent:
    """What executor and sub-agent share: a context, a window, a budget, an environment, one model call per step."""

    role = "executor"

    def __init__(self, *, client: Client, budget: Budget, env: ToolEnv, lim: Limits, messages: list[dict[str, Any]],
                 window: int | None = None, role: str | None = None):
        self.client, self.budget, self.env, self.lim, self.messages = client, budget, env, lim, messages
        if role:
            self.role = role
        self.window = int(window or lim.window)
        self.counter = client.counter(self.role)
        self.truncations = self.dropped = 0
        self.steps = 0
        self.out_tokens = self.out_calls = 0
        self.events: list[dict[str, Any]] = []

    def count(self, messages: list[dict[str, Any]] | None = None) -> int:
        return self.counter.messages(self.messages if messages is None else messages)

    def share(self) -> float:
        return round(self.count() / self.window, 4)

    def room(self) -> int:
        """Output tokens the window still has room for after the context."""
        return self.window - self.count()

    def usual_output(self) -> int:
        """The output a step is expected to have: the mean of this agent's replies so far."""
        return round(self.out_tokens / self.out_calls) if self.out_calls else min(FIRST_OUTPUT, self.client.role(self.role).max_output_tokens)

    def step_cost(self, extra_input: int = 0) -> int:
        """About what the next step costs (scaled units): the context as it is now as input, the usual output. The
        figure of the functions' state and of the readout; they cannot change it. How close it is: the input part is
        off by what enters the context between this estimate and the call (the readout line itself, at most
        ``SLACK`` tokens, when nothing is managed in between); the output part by how far the next reply is from
        the mean of the replies so far."""
        return self.client.step_cost(self.role, self.count() + extra_input, self.usual_output())

    def readout(self) -> str:
        return ""

    def truncate(self) -> None:
        """Drop the oldest turns (never the first two messages, never the newest); when even that is not enough the
        newest message is cut to what fits."""
        before = len(self.messages)
        while self.room() < self.lim.min_output_tokens and len(self.messages) > 3:
            self.messages.pop(2)
        if self.room() < self.lim.min_output_tokens and len(self.messages) > 2:
            last = self.messages[-1]
            keep = self.counter.text(str(last["content"])) - (self.lim.min_output_tokens - self.room())
            self.messages[-1] = {**last, "content": self.counter.cut(str(last["content"]), max(0, keep))}
        if len(self.messages) != before or self.room() < self.lim.min_output_tokens:
            self.truncations += 1
            self.dropped += before - len(self.messages)
            self.events.append({"event": "truncation", "step": self.steps, "dropped": before - len(self.messages)})

    def fit(self) -> bool:
        """Make the context fit the window; False when it cannot."""
        if self.room() < self.lim.min_output_tokens:
            self.truncate()
        return self.room() >= self.lim.min_output_tokens

    def ask(self, meta: dict[str, Any]) -> str:
        r = self.client.role(self.role)
        text, _, n_out = self.client.call(self.role, self.messages, self.budget, max_output=min(r.max_output_tokens, self.room()),
                                          min_output=self.lim.min_output_tokens, meta=meta)
        self.out_tokens += n_out
        self.out_calls += 1
        self.messages.append({"role": "assistant", "content": text})
        return text

    def observe(self, output: str) -> str:
        return output

    def act(self, command: str) -> None:
        out = self.env.run(command)
        text = self.observe(str(out["output"]).rstrip() or "(no output)")
        if self.counter.text(text) > self.lim.observe_max_tokens:
            text = self.counter.cut(text, self.lim.observe_max_tokens) + "\n" + POL.OMIT
        self.messages.append({"role": "user", "content": f"{OUTPUT_HEAD}\n{text}"})
        line = self.readout()                 # the program's figures, after the output: no function touches them
        if line:
            self.messages[-1] = {"role": "user", "content": f"{OUTPUT_HEAD}\n{text}\n{line}"}


class SubAgent(Agent):
    """One level only: no policy, no ``decide``, no fold, no memory, the fixed ``observe``, and nothing through which
    it could start another agent. Its window, steps and cost are its own (``tools.spawn``). Before every step the
    program checks whether one more step and the closing call after it still fit each limit; when one does not, the
    closing call is made at once (``WRAP``). A sub-agent that ends without a conclusion has failed."""

    role = "subagent"
    depth = 1

    def __init__(self, *, max_steps: int, **kw: Any):
        super().__init__(**kw)
        self.max_steps = int(max_steps)
        self.end = ""                        # answered | steps | window | budget | format
        self.limit = ""                      # the limit that forced the closing call ('' when none did)
        self.returned = False

    def readout(self) -> str:
        pct = lambda x: f"{int(round(100 * min(1.0, x)))}%"  # noqa: E731
        return f"[resources: budget {pct(self.budget.share_used())} used | context {pct(self.count() / self.window)} | steps {self.steps}/{self.max_steps}]"

    def _wrap_tokens(self) -> int:
        return self.counter.messages([{"role": "user", "content": WRAP.format(limit="context window")}]) + self.lim.result_max_tokens

    def near(self) -> str:
        """The limit that one more ordinary step would put out of reach of the closing call ('' when none)."""
        if self.steps >= self.max_steps - 1:
            return "steps"
        r = self.client.role(self.role)
        grow = r.max_output_tokens + self.lim.observe_max_tokens + SLACK        # the most a step adds to the context
        if self.room() < grow + self._wrap_tokens():
            return "window"
        left = self.budget.left()
        n = self.count()
        if left is not None and left < (self.client.step_cost(self.role, n, r.max_output_tokens)
                                        + self.client.step_cost(self.role, n + grow + self._wrap_tokens(), self.lim.result_max_tokens)):
            return "budget"
        return ""

    def _close(self, limit: str, meta: dict[str, Any]) -> str | None:
        """The closing call. None: no conclusion came."""
        self.limit = self.end = limit
        self.messages.append({"role": "user", "content": WRAP.format(limit={"steps": "step", "window": "context window", "budget": "budget"}[limit])})
        if self.room() < self.lim.min_output_tokens:
            return None
        try:
            reply, _, _ = self.client.call(self.role, self.messages, self.budget, max_output=min(self.lim.result_max_tokens, self.room()),
                                           min_output=self.lim.min_output_tokens, meta={**meta, "sub_step": self.steps, "closing": limit})
        except OutOfBudget:
            return None
        self.steps += 1
        self.messages.append({"role": "assistant", "content": reply})
        action = parse_action(reply, self.lim.shell)
        if action is None or action[0] != "answer" or not action[1].strip():
            return None
        self.returned = True
        return action[1]

    def run(self, meta: dict[str, Any]) -> str | None:
        """The conclusion, or None when the handoff failed (``end`` says where it stopped)."""
        errors = 0
        while True:
            limit = self.near()
            if limit:
                return self._close(limit, meta)
            try:
                reply = self.ask({**meta, "sub_step": self.steps})
            except OutOfBudget:
                self.end = self.limit = "budget"
                return None
            self.steps += 1
            action = parse_action(reply, self.lim.shell)
            if action is None:
                errors += 1
                if errors >= self.lim.max_format_errors:
                    self.end = "format"
                    return None
                self.messages.append({"role": "user", "content": HINT})
                continue
            errors = 0
            if action[0] == "answer":
                self.end, self.returned = "answered", True
                return action[1]
            self.act(action[1])


class Session(Agent):
    """``questions``: [{"id", "text"}] in the order they are asked. ``out``: the session's directory."""

    role = "executor"
    depth = 0

    def __init__(self, questions: list[dict[str, str]], *, arm: Arm, lim: Limits, client: Client, out: Path, index: Path,
                 batch: Budget | None = None, sandboxed_policy: bool = True, policy_sources: dict[str, str] | None = None,
                 open_builtins: bool = False):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.arm, self.questions = arm, list(questions)
        self.safety = Budget("safety", COST.units(lim.safety_cap, "safety_cap"), batch)
        session = Budget("session", COST.units(lim.session_budget, "session_budget"), self.safety)
        self.index = Path(index)
        env = ToolEnv(work=self.out / "executor", role="executor", index=self.index, capture=self.out / "commands-executor.jsonl",
                      k=lim.k, snippet_chars=lim.snippet_chars, part_chars=lim.part_chars, shell=lim.shell)
        super().__init__(client=client, budget=session, env=env, lim=lim, messages=[])
        self.system = (PROMPTS / "system.md").read_text(encoding="utf-8").strip()
        prior = arm.prior_text()
        if prior:
            self.system += "\n\n## Advice on managing your resources\n\n" + prior
        self.system_sub = (PROMPTS / "system_sub.md").read_text(encoding="utf-8").strip()
        self.task = (PROMPTS / "task.md").read_text(encoding="utf-8").strip().format(total=len(self.questions))
        self.policy: POL.Policy | None = None
        if arm.policy or policy_sources is not None:
            src = policy_sources if policy_sources is not None else POL.load_dir(ROOT / arm.policy)
            self.policy = POL.Policy(src, run_dir=self.out, count=self.count_of, count_text=self.counter.text, window=lim.window,
                                     sandboxed=sandboxed_policy, open_builtins=open_builtins)
        self.qi = 0
        self.q_steps = self.q_errors = self.q_handoffs = 0
        self.q_start_used = self.q_start_tokens = 0
        self.folds = self.handoffs = self.handoffs_failed = self.reminders = 0
        self.observed = [0, 0]               # tokens of tool output before and after ``observe``
        self.records: list[dict[str, Any]] = []
        self.subs: list[dict[str, Any]] = []
        self.diagnostics: list[dict[str, Any]] = []
        self.end = ""
        self.lost_cost = 0
        for name in ("executor", *(("summary", "subagent") if self.policy is not None else ())):
            client.role(name)                 # every model of this session has a price before the first call
        self._upstream: UpstreamError | None = None
        self._broke = False
        self.state_path = self.out / "state.json"

    def count_of(self, messages: list[dict[str, Any]]) -> int:
        return self.counter.messages(messages)

    # ------------------------------------------------------------------ questions
    def _task_message(self) -> str:
        q = self.questions[self.qi]
        return f"{self.task}\n\n[Open question {self.qi + 1}/{len(self.questions)}]\n{q['text']}"

    def _deliver(self) -> None:
        if not self.messages:
            self.messages = [{"role": "system", "content": self.system}, {"role": "user", "content": self._task_message()}]
        else:
            self.messages[1] = {"role": "user", "content": self._task_message()}
            self.messages.append({"role": "user", "content": f"[Question {self.qi + 1}/{len(self.questions)}] The previous "
                                  f"question is closed. The open question is now:\n{self.questions[self.qi]['text']}"})
        self.q_steps = self.q_errors = self.q_handoffs = 0
        self.q_start_used, self.q_start_tokens = self.budget.used, self.client.tokens_used

    def _record(self, status: str, reason: str, answer: str) -> dict[str, Any]:
        q = self.questions[self.qi]
        return {"position": self.qi + 1, "id": q["id"], "status": status, "reason": reason, "answer": answer,
                "cost": COST.shown(self.budget.used - self.q_start_used), "cumulative_cost": COST.shown(self.budget.used),
                "tokens": self.client.tokens_used - self.q_start_tokens, "cumulative_tokens": self.client.tokens_used,
                "cumulative_share": round(self.budget.share_used(), 4), "folds": self.folds,
                "handoffs": self.handoffs, "context_share": self.share() if self.messages else 0.0, "steps": self.q_steps}

    def _close(self, status: str, reason: str = "", answer: str = "") -> None:
        self.records.append(self._record(status, reason, answer))
        self.qi += 1
        if self.qi < len(self.questions):
            self._deliver()

    # ------------------------------------------------------------------ what the functions see
    def models(self) -> dict[str, Any]:
        c = self.client
        names = {"executor": c.role("executor").model}
        if self.policy is not None:
            names.update({"summary": c.role("summary").model, "subagent": c.role("subagent").model})
        subs = {k: c.role(f"subagent:{k}").model for k in sorted(c.sub_models)} if self.arm.allow_handoff else {}
        return {**names, "subagent_models": subs}

    def state(self, done: list[str]) -> dict[str, Any]:
        """Figures and flags only; nothing of a question's content. Costs are in the unit of the price list."""
        used, w = self.count(), self.lim.window
        left = self.budget.left()
        share = lambda a, b: round(min(1.0, a / b), 4) if b else 1.0  # noqa: E731
        ms = self.models()
        priced = sorted({v for k, v in ms.items() if k != "subagent_models"} | set(ms["subagent_models"].values()))
        return {"context": round(used / w, 4), "window": w, "free_tokens": max(0, w - used),
                "summary_max_tokens": int(POL.SUMMARY_SHARE * w), "step_actions": list(done), "scratch": {},
                "compactions": self.folds, "handoffs": self.handoffs, "handoffs_this_question": self.q_handoffs,
                "handoffs_failed": self.handoffs_failed,
                "allow_fold": self.arm.allow_fold, "allow_handoff": self.arm.allow_handoff,
                "folds_left": max(0, self.arm.max_folds - self.folds) if self.arm.allow_fold else 0,
                "handoffs_left": max(0, self.arm.max_handoffs - self.handoffs) if self.arm.allow_handoff else 0,
                "folds_used_share": share(self.folds, self.arm.max_folds), "handoffs_used_share": share(self.handoffs, self.arm.max_handoffs),
                "budget_used_share": round(self.budget.share_used(), 4),
                "cost_used": COST.shown(self.budget.used), "cost_left": COST.shown(int(left)) if left is not None else None,
                "step_cost": COST.shown(self.step_cost()),
                "prices": self.client.prices.public(priced), "models": ms,
                "questions_done": self.qi, "questions_total": len(self.questions), "question_steps": self.q_steps,
                "sub_max_steps": self.lim.sub_max_steps, "sub_max_window": self.lim.sub_max_window or w,
                "sub_max_budget": self.lim.sub_max_budget or None, "just_compacted": False}

    def readout(self) -> str:
        """The executor's figures, written by the program after every tool output."""
        pct = lambda x: f"{int(round(100 * min(1.0, x)))}%"  # noqa: E731
        probe = "[resources: budget 100% used | context 100% | next step ~0000000000 | folds 000/000 | handoffs 000/000]"
        est = COST.shown(self.step_cost(extra_input=self.counter.text(probe)))
        est = int(round(est)) if est >= 100 else round(est, 2)
        return (f"[resources: budget {pct(self.budget.share_used())} used | context {pct(self.count() / self.lim.window)} | "
                f"next step ~{est} | folds {self.folds}/{self.arm.max_folds if self.arm.allow_fold else 0} | "
                f"handoffs {self.handoffs}/{self.arm.max_handoffs if self.arm.allow_handoff else 0}]")

    # ------------------------------------------------------------------ the tools of the functions
    def _summarize(self, system: str, user: str, max_tokens: int) -> str:
        try:
            text, _, _ = self.client.call("summary", [{"role": "system", "content": system}, {"role": "user", "content": user}],
                                          self.budget, max_output=max_tokens, min_output=self.lim.min_output_tokens,
                                          meta={"question": self.qi + 1, "step": self.steps, "for": "summary"})
        except OutOfBudget:
            self._broke = True
            raise POL.Failure("budget", "no budget for a summary") from None
        except UpstreamError as e:
            self._upstream = e
            raise POL.Failure("upstream", "the summary call failed") from None
        return text

    def _spawn(self, brief: str, carry: str, budget: float, max_steps: int, window: int = 0, model: str = "") -> str:
        """``tools.spawn``: one sub-agent. Its limits are the arguments, never above the configured maxima and what
        is left. One line per sub-agent goes to the ledger and to ``subs``."""
        if self.depth != 0:
            raise POL.Failure("tool", "spawn: a sub-agent cannot start another agent")
        role = f"subagent:{model}" if model else "subagent"
        try:
            r = self.client.role(role)
        except (BackendError, COST.PriceError) as e:
            raise POL.Failure("tool", f"spawn: {str(e)[:120]}") from None
        top_w = self.lim.sub_max_window or self.lim.window
        win = min(int(window) or top_w, top_w)
        left = self.budget.left() or 0
        try:
            asked = COST.units(round(float(budget), 4), "spawn: budget")
        except COST.PriceError as e:
            raise POL.Failure("tool", str(e)[:120]) from None
        limit = min(asked, int(self.lim.sub_budget_share * left))
        if self.lim.sub_max_budget:
            limit = min(limit, COST.units(self.lim.sub_max_budget, "sub_max_budget"))
        n = len(self.subs) + 1
        task = brief if not carry.strip() else f"{brief}\n\n[Carried over from the sender's context]\n{carry}"
        first = [{"role": "system", "content": self.system_sub}, {"role": "user", "content": task}]
        cnt = self.client.counter(role)
        n_first = cnt.messages(first)
        if limit < self.client.step_cost(role, n_first, self.lim.min_output_tokens) or win < n_first + self.lim.min_output_tokens:
            raise POL.Failure("budget", "spawn: the budget or the window given does not hold the brief and a reply")
        sub_budget = Budget(f"subagent:{n}", limit, self.budget)
        env = ToolEnv(work=self.out / f"subagent-{n:02d}", role=f"subagent-{n:02d}", index=self.index,
                      capture=self.out / f"commands-subagent-{n:02d}.jsonl", k=self.lim.k, snippet_chars=self.lim.snippet_chars,
                      part_chars=self.lim.part_chars, shell=self.lim.shell)
        sub = SubAgent(client=self.client, budget=sub_budget, env=env, lim=self.lim, messages=first, window=win, role=role,
                       max_steps=min(int(max_steps), self.lim.sub_max_steps))
        rec = {"n": n, "question": self.qi + 1, "step": self.steps, "model": r.model, "budget": COST.shown(limit), "window": win,
               "max_steps": sub.max_steps, "brief_tokens": cnt.text(task)}
        tok0 = self.client.tokens_used
        upstream: UpstreamError | None = None
        result: str | None = None
        try:
            result = sub.run({"question": self.qi + 1, "step": self.steps, "subagent": n})
        except UpstreamError as e:
            upstream, sub.end = e, "upstream"
        finally:
            env.close()
        text = FAIL_NOTE if result is None else self.counter.cut(result, self.lim.result_max_tokens)
        rec.update({"cost": COST.shown(sub_budget.used), "tokens": self.client.tokens_used - tok0, "steps": sub.steps,
                    "returned": sub.returned, "end": sub.end, "limit": sub.limit, "result_tokens": self.counter.text(text) if result is not None else 0,
                    "truncations": sub.truncations})
        self.subs.append(rec)
        self.client.ledger.write({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "event": "subagent", "role": "subagent", **rec})
        if upstream is not None:
            self._upstream = upstream
            raise POL.Failure("upstream", "a call of the sub-agent failed") from None
        if result is None:
            self.handoffs_failed += 1
            self.events.append({"event": "subagent_failed", "step": self.steps, "subagent": n, "end": sub.end})
        return POL.RESULT_MARK + "\n" + text

    # ------------------------------------------------------------------ fold, handoff
    def _rewrite(self, fn: str, program: bool = False) -> tuple[list[dict[str, Any]] | None, dict[str, Any]]:
        self._broke, self._upstream = False, None
        try:
            return self.policy.rewrite(fn, self.messages, self.state([fn]), self.steps, task=self._task_message(),
                                       summarize=self._summarize, spawn=self._spawn if fn == "handoff" else None, program=program)
        except POL.Failure as f:                       # the fixed compact could not run either (no budget, upstream)
            return None, {"failed": f.kind, "fallback": True, "spawns": 0, "summaries": [], "results": []}

    def _after(self) -> None:
        if self._upstream is not None:
            raise Interrupted(str(self._upstream))

    def fold(self, why: str, program: bool = False) -> bool:
        new, info = self._rewrite("compact", program=program)
        self._after()
        if new is None:
            return False
        self.messages = new
        self.folds += 1
        self.events.append({"event": "fold", "step": self.steps, "why": why, "by": "program" if program or info["fallback"] else "function",
                            "context_after": self.share()})
        return True

    def handoff(self) -> bool:
        before = len(self.subs)
        new, info = self._rewrite("handoff")
        spawned = len(self.subs) - before
        if spawned:
            self.handoffs += 1
            self.q_handoffs += 1
        self._after()
        if new is not None and not spawned:
            self.policy._fallback("handoff", "no_spawn", "the context was rewritten without a sub-agent", self.steps)
            new, info = None, {**info, "failed": "no_spawn"}
        if new is None:
            self.events.append({"event": "handoff_failed", "step": self.steps, "reason": info.get("failed") or "unchanged", "spawned": spawned})
            if info.get("failed") and self.arm.allow_fold and self.folds < self.arm.max_folds:
                self.fold("handoff failed", program=True)      # 2.3: no handoff, fold with the fixed compact
            return False
        self.messages = new
        self.events.append({"event": "handoff", "step": self.steps, "subagents": spawned, "context_after": self.share()})
        return True

    def manage(self) -> None:
        if self.policy is None:
            return
        done: list[str] = []
        for _ in range(POL.DECIDES_PER_CALL):
            a = self.policy.decide(self.state(done), self.steps)
            if a == "none" or a in done:
                return
            done.append(a)
            if a == "give_up":
                if len(self.questions) > 1:
                    self.events.append({"event": "give_up", "step": self.steps, "position": self.qi + 1})
                    self._close("unanswered", "gave_up")
                else:
                    self.diagnostics.append({"step": self.steps, "action": a, "why": "give_up is for a chain of questions"})
                return
            if a == "remind":
                self._remind(False)
                continue
            why = ""
            if a == "compact":
                why = "" if self.arm.allow_fold else "folding is not allowed"
                why = why or ("" if self.folds < self.arm.max_folds else "no fold left")
            else:
                why = "" if self.arm.allow_handoff else "handing off is not allowed"
                why = why or ("" if self.handoffs < self.arm.max_handoffs else "no handoff left")
            if why:
                self.diagnostics.append({"step": self.steps, "action": a, "why": why})
                return                                   # 2.4: nothing is managed in this step
            if a == "compact":
                if self.fold("decide"):
                    self._remind(True)
            else:
                self.handoff()

    def _remind(self, just_compacted: bool) -> None:
        """``remind``'s text to the executor (after "remind", and once after a fold the function chose)."""
        pct = lambda x: f"{int(round(100 * min(1.0, x)))}%"  # noqa: E731
        fill = {"ratio": pct(self.count() / self.lim.window), "compressions": str(self.folds), "round_tokens": pct(self.budget.share_used())}
        text = self.policy.remind({**self.state(["compact" if just_compacted else "remind"]), "just_compacted": just_compacted}, self.steps, fill)
        if text:
            self.messages.append({"role": "user", "content": "[planner] " + text})
            self.reminders += 1
            self.events.append({"event": "remind", "step": self.steps, "after_fold": just_compacted})

    def fit(self) -> bool:
        while self.room() < self.lim.min_output_tokens and self.policy is not None and self.arm.allow_fold and self.folds < self.arm.max_folds:
            if not self.fold("window", program=True):
                break
        return super().fit()

    def observe(self, output: str) -> str:
        text = output if self.policy is None else self.policy.observe(output, self.state([]), self.steps)
        self.observed[0] += self.counter.text(output)
        self.observed[1] += self.counter.text(text)
        return text

    # ------------------------------------------------------------------ the loop
    def step(self) -> None:
        if self.q_steps >= self.lim.max_steps_per_question:
            self._close("unanswered", "steps")
            return
        qi = self.qi
        self.manage()
        if self.qi != qi or self.qi >= len(self.questions):
            return
        if not self.fit():
            self._close("unanswered", "context")
            return
        reply = self.ask({"question": self.qi + 1, "step": self.steps})
        self.steps += 1
        self.q_steps += 1
        action = parse_action(reply, self.lim.shell)
        if action is None:
            self.q_errors += 1
            if self.q_errors >= self.lim.max_format_errors:
                self._close("unanswered", "format")
            else:
                self.messages.append({"role": "user", "content": HINT})
            return
        self.q_errors = 0
        if action[0] == "answer":
            self._close("answered", "", action[1])
        else:
            self.act(action[1])

    def run(self) -> dict[str, Any]:
        """Runs to the end of the chain or of the budget. Raises ``Interrupted`` when a call failed after every
        retry: the state of the last finished step is on disk."""
        if not self.messages and self.qi < len(self.questions):
            self._deliver()
            self.save()
        try:
            while self.qi < len(self.questions):
                try:
                    self.step()
                except OutOfBudget:
                    self.end = "budget"
                    break
                except UpstreamError as e:
                    raise Interrupted(str(e)) from None
                if self._broke and (self.budget.left() or 0) < self.count() + self.lim.min_output_tokens:
                    self.end = "budget"
                    break
                self.save()
            else:
                self.end = "finished"
            while self.qi < len(self.questions):          # what the budget did not reach
                self.records.append(self._record("unanswered", "budget", ""))
                self.qi += 1
                self.q_start_used, self.q_start_tokens, self.q_steps = self.budget.used, self.client.tokens_used, 0
            self.save()
            return self.result()
        finally:
            self.close()

    def close(self) -> None:
        if self.policy is not None:
            self.policy.close()
        self.env.close()

    # ------------------------------------------------------------------ saving, taking up again
    def save(self) -> None:
        st = {"qi": self.qi, "messages": self.messages, "records": self.records, "subs": self.subs, "events": self.events,
              "diagnostics": self.diagnostics, "folds": self.folds, "handoffs": self.handoffs, "steps": self.steps,
              "q_steps": self.q_steps, "q_errors": self.q_errors, "q_handoffs": self.q_handoffs, "q_start_used": self.q_start_used,
              "q_start_tokens": self.q_start_tokens, "handoffs_failed": self.handoffs_failed, "reminders": self.reminders,
              "observed": self.observed, "out_tokens": self.out_tokens, "out_calls": self.out_calls,
              "truncations": self.truncations, "dropped": self.dropped, "end": self.end, "used": self.budget.used,
              "tokens_used": self.client.tokens_used, "lost_cost": self.lost_cost, "prices": self.client.prices.sha256,
              "scratch": self.policy.scratch if self.policy else {}, "fixed_scratch": self.policy.fixed_scratch if self.policy else {},
              "policy_calls": self.policy.calls if self.policy else {}, "policy_fallbacks": self.policy.fallbacks if self.policy else [],
              "ids": [q["id"] for q in self.questions]}
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
        with open(tmp, "rb") as fh:
            os.fsync(fh.fileno())
        tmp.replace(self.state_path)

    def resume(self) -> bool:
        """Take the session up from ``state.json``; False when there is none. The budget is what the ledger says:
        what a lost step spent stays booked (``lost_cost``), nothing is booked twice."""
        if not self.state_path.is_file():
            return False
        st = json.loads(self.state_path.read_text(encoding="utf-8"))
        if st["ids"] != [q["id"] for q in self.questions]:
            raise ValueError(f"{self.state_path}: saved for another chain of questions")
        COST.same_list(str(st.get("prices") or ""), self.client.prices, str(self.state_path))
        for k in ("qi", "messages", "records", "subs", "events", "diagnostics", "folds", "handoffs", "steps", "q_steps", "q_errors",
                  "q_handoffs", "q_start_used", "q_start_tokens", "handoffs_failed", "reminders", "observed", "out_tokens", "out_calls",
                  "truncations", "dropped", "end"):
            setattr(self, k, st[k])
        if self.policy is not None:
            self.policy.scratch, self.policy.fixed_scratch = st["scratch"], st["fixed_scratch"]
            self.policy.calls.update(st["policy_calls"])
            self.policy.fallbacks = list(st["policy_fallbacks"])
        spent = self.client.ledger.total()
        self.lost_cost = int(st.get("lost_cost", 0)) + spent - int(st["used"])
        self.client.tokens_used = self.client.ledger.tokens()
        self.budget.restore(spent)
        self.safety.restore(spent)
        self.events.append({"event": "resumed", "step": self.steps, "lost_cost": COST.shown(spent - int(st["used"]))})
        return True

    def result(self) -> dict[str, Any]:
        rows = [r for r in self.client.ledger.rows() if r.get("event") in ("call", "call_failed")]
        tok_role: dict[str, int] = {}
        tok_model: dict[str, int] = {}
        cost_role: dict[str, int] = {}
        cost_model: dict[str, int] = {}
        for r in rows:
            n = int(r.get("input_tokens", 0)) + int(r.get("output_tokens", 0))
            for d, e, key in ((tok_role, n, r["role"]), (tok_model, n, r["model"]), (cost_role, int(r.get("cost_units", 0)), r["role"]),
                              (cost_model, int(r.get("cost_units", 0)), r["model"])):
                d[key] = d.get(key, 0) + e
        sh = lambda d: {k: COST.shown(v) for k, v in d.items()}  # noqa: E731
        return {"arm": asdict(self.arm), "limits": asdict(self.lim), "end": self.end, "questions": self.records,
                "cost": {"session": COST.shown(self.budget.used), "limit": COST.shown(self.budget.limit), "by_role": sh(cost_role),
                         "by_model": sh(cost_model), "lost_on_interrupt": COST.shown(self.lost_cost),
                         "subagents": round(sum(s["cost"] for s in self.subs), 4)},
                "tokens": {"session": sum(tok_role.values()), "by_role": tok_role, "by_model": tok_model,
                           "subagents": sum(s["tokens"] for s in self.subs)},
                "prices": self.client.prices.record(),
                "counts": {"steps": self.steps, "folds": self.folds, "handoffs": self.handoffs, "handoffs_failed": self.handoffs_failed,
                           "reminders": self.reminders, "subagents": len(self.subs),
                           "subagent_steps": sum(s["steps"] for s in self.subs), "subagents_returned": sum(1 for s in self.subs if s["returned"]),
                           "truncations": self.truncations, "calls": len([r for r in rows if r.get("event") == "call"]),
                           "failed_calls": len([r for r in rows if r.get("event") == "call_failed"])},
                "observe": {"tokens_before": self.observed[0], "tokens_after": self.observed[1],
                            "ratio": round(self.observed[1] / self.observed[0], 4) if self.observed[0] else None},
                "subagents": self.subs, "diagnostics": self.diagnostics, "events": self.events,
                "policy": self.policy.record() if self.policy else None,
                "roles": {n: r.public() for n, r in sorted(self.client._roles.items()) if not n.startswith("judge")},
                "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
