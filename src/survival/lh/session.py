"""One session of the local stack: an executor answers a chain of questions under one hard token budget
(docs/survival_local_handoff.md 2.3, 2.4, 2.4b; decisions 4, 5, 12 of 2026-12-02).

A single question is a chain of one. The program, never a function, enforces:

- the window: before every call the context plus the smallest useful output must fit it; when it does not, the
  program folds with the fixed ``compact`` (when folding is allowed and folds are left) or drops the oldest turns;
- the budget: every model call (executor, sub-agent, summary) reserves on the session's budget before it is made
  (``survival.lh.backends.Client.call``); when the next call does not fit, the session ends and the questions that
  have no final answer are recorded as not answered;
- the switches of a control group: ``allow_fold`` / ``allow_handoff`` / ``max_folds`` / ``max_handoffs``. An action
  ``decide`` chooses that is not allowed is written down as a diagnostic and nothing is managed in that step;
- ``give_up`` (chain mode only): the open question is closed as not answered and the next one arrives.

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

from survival.lh import policy as POL
from survival.lh.backends import Client, Ledger, OutOfBudget, UpstreamError
from survival.lh.budget import Budget
from survival.lh.toolenv import ToolEnv

ROOT = Path(__file__).resolve().parents[3]
PROMPTS = ROOT / "configs" / "lh_prompts"
ANSWER = re.compile(r"^[ \t]*FINAL ANSWER[ \t]*:[ \t]*(.*)\Z", re.S | re.M)
COMMAND = re.compile(r"^[ \t`]*(search|open)[ \t]+([^\n`]+?)[ \t`]*$", re.M)
FENCE = re.compile(r"```(?:bash|sh)?[ \t]*\n(.*?)\n```", re.S)
OUTPUT_HEAD = "[output]"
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

    @classmethod
    def load(cls, path: Path | str) -> "Arm":
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        a = cls(**{k: d[k] for k in ("name", "policy", "allow_fold", "allow_handoff", "max_folds", "max_handoffs")})
        if not a.policy and (a.allow_fold or a.allow_handoff):
            raise ValueError(f"{path}: a group that folds or hands off needs a policy")
        return a


@dataclass
class Limits:
    window: int
    session_token_budget: int
    safety_token_cap: int
    max_steps_per_question: int = 60
    max_format_errors: int = 5
    sub_max_steps: int = 20
    sub_token_share: float = 0.5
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
        budget = int(r["session_token_budget"]) or int(r["task_token_budget"]) * n_questions
        return cls(window=int(r["window"]), session_token_budget=budget, safety_token_cap=int(r["safety_token_cap"]),
                   max_steps_per_question=int(r["max_steps_per_question"]), max_format_errors=int(r["max_format_errors"]),
                   sub_max_steps=int(r["sub_max_steps"]), sub_token_share=float(r["sub_token_share"]),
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

    def __init__(self, *, client: Client, budget: Budget, env: ToolEnv, lim: Limits, messages: list[dict[str, Any]]):
        self.client, self.budget, self.env, self.lim, self.messages = client, budget, env, lim, messages
        self.counter = client.counter(self.role)
        self.truncations = self.dropped = 0
        self.steps = 0
        self.events: list[dict[str, Any]] = []

    def count(self, messages: list[dict[str, Any]] | None = None) -> int:
        return self.counter.messages(self.messages if messages is None else messages)

    def share(self) -> float:
        return round(self.count() / self.lim.window, 4)

    def room(self) -> int:
        """Output tokens the window still has room for after the context."""
        return self.lim.window - self.count()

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
        text, _, _ = self.client.call(self.role, self.messages, self.budget, max_output=min(r.max_output_tokens, self.room()),
                                      min_output=self.lim.min_output_tokens, meta=meta)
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


class SubAgent(Agent):
    """One level only: it has no policy, no ``decide``, and nothing through which it could start another agent."""

    role = "subagent"
    depth = 1

    def __init__(self, *, max_steps: int, fold: Any = None, **kw: Any):
        super().__init__(**kw)
        self.max_steps, self._fold = int(max_steps), fold
        self.end = ""
        self.returned = False

    def fit(self) -> bool:
        if self.room() < self.lim.min_output_tokens and self._fold is not None:
            self._fold(self)                      # the parent's program fold, counted on the session's fold pool
        return super().fit()

    def run(self, meta: dict[str, Any]) -> str:
        errors = 0
        while True:
            if self.steps >= self.max_steps:
                self.end = "steps"
                break
            if not self.fit():
                self.end = "context"
                break
            try:
                reply = self.ask({**meta, "sub_step": self.steps})
            except OutOfBudget:
                self.end = "budget"
                break
            self.steps += 1
            action = parse_action(reply, self.lim.shell)
            if action is None:
                errors += 1
                if errors >= self.lim.max_format_errors:
                    self.end = "format"
                    break
                self.messages.append({"role": "user", "content": HINT})
                continue
            errors = 0
            if action[0] == "answer":
                self.end, self.returned = "answered", True
                return action[1]
            self.act(action[1])
        return f"(the sub-agent did not report: it stopped at its {self.end} limit)"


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
        self.safety = Budget("safety", lim.safety_token_cap, batch)
        session = Budget("session", lim.session_token_budget, self.safety)
        self.index = Path(index)
        env = ToolEnv(work=self.out / "executor", role="executor", index=self.index, capture=self.out / "commands-executor.jsonl",
                      k=lim.k, snippet_chars=lim.snippet_chars, part_chars=lim.part_chars, shell=lim.shell)
        super().__init__(client=client, budget=session, env=env, lim=lim, messages=[])
        self.system = (PROMPTS / "system.md").read_text(encoding="utf-8").strip()
        self.system_sub = (PROMPTS / "system_sub.md").read_text(encoding="utf-8").strip()
        self.task = (PROMPTS / "task.md").read_text(encoding="utf-8").strip().format(total=len(self.questions))
        self.policy: POL.Policy | None = None
        if arm.policy or policy_sources is not None:
            src = policy_sources if policy_sources is not None else POL.load_dir(ROOT / arm.policy)
            self.policy = POL.Policy(src, run_dir=self.out, count=self.count_of, count_text=self.counter.text, window=lim.window,
                                     sandboxed=sandboxed_policy, open_builtins=open_builtins)
        self.qi = 0
        self.q_steps = self.q_errors = self.q_handoffs = 0
        self.q_start_used = 0
        self.folds = self.handoffs = 0
        self.records: list[dict[str, Any]] = []
        self.subs: list[dict[str, Any]] = []
        self.diagnostics: list[dict[str, Any]] = []
        self.end = ""
        self.lost_tokens = 0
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
        self.q_start_used = self.budget.used

    def _close(self, status: str, reason: str = "", answer: str = "") -> None:
        q = self.questions[self.qi]
        self.records.append({"position": self.qi + 1, "id": q["id"], "status": status, "reason": reason, "answer": answer,
                             "tokens": self.budget.used - self.q_start_used, "cumulative_tokens": self.budget.used,
                             "cumulative_share": round(self.budget.share_used(), 4), "folds": self.folds,
                             "handoffs": self.handoffs, "context_share": self.share() if self.messages else 0.0,
                             "steps": self.q_steps})
        self.qi += 1
        if self.qi < len(self.questions):
            self._deliver()

    # ------------------------------------------------------------------ what the functions see
    def state(self, done: list[str]) -> dict[str, Any]:
        """Figures and flags only; nothing of a question's content."""
        used, w = self.count(), self.lim.window
        left = self.budget.left()
        share = lambda a, b: round(min(1.0, a / b), 4) if b else 1.0  # noqa: E731
        return {"context": round(used / w, 4), "window": w, "free_tokens": max(0, w - used),
                "summary_max_tokens": int(POL.SUMMARY_SHARE * w), "step_actions": list(done), "scratch": {},
                "compactions": self.folds, "handoffs": self.handoffs, "handoffs_this_question": self.q_handoffs,
                "allow_fold": self.arm.allow_fold, "allow_handoff": self.arm.allow_handoff,
                "folds_left": max(0, self.arm.max_folds - self.folds) if self.arm.allow_fold else 0,
                "handoffs_left": max(0, self.arm.max_handoffs - self.handoffs) if self.arm.allow_handoff else 0,
                "folds_used_share": share(self.folds, self.arm.max_folds), "handoffs_used_share": share(self.handoffs, self.arm.max_handoffs),
                "budget_used_share": round(self.budget.share_used(), 4), "budget_left_tokens": int(left) if left is not None else 0,
                "questions_done": self.qi, "questions_total": len(self.questions), "question_steps": self.q_steps,
                "sub_max_steps": self.lim.sub_max_steps, "just_compacted": False}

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

    def _spawn(self, brief: str, carry: str, token_budget: int, max_steps: int) -> str:
        if self.depth != 0:
            raise POL.Failure("tool", "spawn: a sub-agent cannot start another agent")
        left = self.budget.left() or 0
        limit = min(int(token_budget), int(self.lim.sub_token_share * left))
        n = len(self.subs) + 1
        task = brief if not carry.strip() else f"{brief}\n\n[Carried over from the sender's context]\n{carry}"
        first = [{"role": "system", "content": self.system_sub}, {"role": "user", "content": task}]
        need = self.client.counter("subagent").messages(first) + self.lim.min_output_tokens
        if limit < need:
            raise POL.Failure("budget", "spawn: the budget given does not hold the brief and a reply")
        sub_budget = Budget(f"subagent:{n}", limit, self.budget)
        env = ToolEnv(work=self.out / f"subagent-{n:02d}", role=f"subagent-{n:02d}", index=self.index,
                      capture=self.out / f"commands-subagent-{n:02d}.jsonl", k=self.lim.k, snippet_chars=self.lim.snippet_chars,
                      part_chars=self.lim.part_chars, shell=self.lim.shell)
        sub = SubAgent(client=self.client, budget=sub_budget, env=env, lim=self.lim, messages=first,
                       max_steps=min(int(max_steps), self.lim.sub_max_steps), fold=self._sub_fold if self.policy else None)
        rec = {"n": n, "question": self.qi + 1, "step": self.steps, "token_budget": limit, "max_steps": sub.max_steps}
        try:
            result = sub.run({"question": self.qi + 1, "step": self.steps, "subagent": n})
        except UpstreamError as e:
            self._upstream = e
            self.subs.append({**rec, "tokens": sub_budget.used, "steps": sub.steps, "returned": False, "end": "upstream"})
            raise POL.Failure("upstream", "a call of the sub-agent failed") from None
        finally:
            env.close()
        self.subs.append({**rec, "tokens": sub_budget.used, "steps": sub.steps, "returned": sub.returned, "end": sub.end,
                          "truncations": sub.truncations})
        return POL.RESULT_MARK + "\n" + self.counter.cut(result, self.lim.result_max_tokens)

    def _sub_fold(self, sub: SubAgent) -> None:
        """A sub-agent's context is full: the program's fold on it, when this group may fold and folds are left."""
        if not (self.arm.allow_fold and self.folds < self.arm.max_folds):
            return
        try:
            new, _ = self.policy.rewrite("compact", sub.messages, self.state(["compact"]), self.steps, task=str(sub.messages[1]["content"]),
                                         summarize=self._summarize, program=True)
        except POL.Failure:
            return
        if new is not None:
            sub.messages = new
            self.folds += 1
            self.events.append({"event": "fold", "step": self.steps, "why": "sub-agent window", "by": "program"})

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
            self.fold("decide") if a == "compact" else self.handoff()

    def fit(self) -> bool:
        while self.room() < self.lim.min_output_tokens and self.policy is not None and self.arm.allow_fold and self.folds < self.arm.max_folds:
            if not self.fold("window", program=True):
                break
        return super().fit()

    def observe(self, output: str) -> str:
        return output if self.policy is None else self.policy.observe(output, self.state([]), self.steps)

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
                q = self.questions[self.qi]
                self.records.append({"position": self.qi + 1, "id": q["id"], "status": "unanswered", "reason": "budget", "answer": "",
                                     "tokens": self.budget.used - self.q_start_used, "cumulative_tokens": self.budget.used,
                                     "cumulative_share": round(self.budget.share_used(), 4), "folds": self.folds,
                                     "handoffs": self.handoffs, "context_share": self.share(), "steps": self.q_steps})
                self.qi += 1
                self.q_start_used, self.q_steps = self.budget.used, 0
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
              "truncations": self.truncations, "dropped": self.dropped, "end": self.end, "used": self.budget.used,
              "lost_tokens": self.lost_tokens,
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
        tokens a lost step spent stay booked (``lost_tokens``), none is booked twice."""
        if not self.state_path.is_file():
            return False
        st = json.loads(self.state_path.read_text(encoding="utf-8"))
        if st["ids"] != [q["id"] for q in self.questions]:
            raise ValueError(f"{self.state_path}: saved for another chain of questions")
        for k in ("qi", "messages", "records", "subs", "events", "diagnostics", "folds", "handoffs", "steps", "q_steps", "q_errors",
                  "q_handoffs", "q_start_used", "truncations", "dropped", "end"):
            setattr(self, k, st[k])
        if self.policy is not None:
            self.policy.scratch, self.policy.fixed_scratch = st["scratch"], st["fixed_scratch"]
            self.policy.calls.update(st["policy_calls"])
            self.policy.fallbacks = list(st["policy_fallbacks"])
        spent = self.client.ledger.total()
        self.lost_tokens = int(st.get("lost_tokens", 0)) + spent - int(st["used"])
        self.budget.restore(spent)
        self.safety.restore(spent)
        self.events.append({"event": "resumed", "step": self.steps, "lost_tokens": spent - int(st["used"])})
        return True

    def result(self) -> dict[str, Any]:
        rows = self.client.ledger.rows()
        by_role: dict[str, int] = {}
        for r in rows:
            by_role[r["role"]] = by_role.get(r["role"], 0) + int(r.get("input_tokens", 0)) + int(r.get("output_tokens", 0))
        return {"arm": asdict(self.arm), "limits": asdict(self.lim), "end": self.end, "questions": self.records,
                "tokens": {"session": self.budget.used, "limit": self.budget.limit, "by_role": by_role, "lost_on_interrupt": self.lost_tokens,
                           "subagents": sum(s["tokens"] for s in self.subs)},
                "counts": {"steps": self.steps, "folds": self.folds, "handoffs": self.handoffs, "subagents": len(self.subs),
                           "subagent_steps": sum(s["steps"] for s in self.subs), "subagents_returned": sum(1 for s in self.subs if s["returned"]),
                           "truncations": self.truncations, "calls": len([r for r in rows if r.get("event") == "call"]),
                           "failed_calls": len([r for r in rows if r.get("event") == "call_failed"])},
                "subagents": self.subs, "diagnostics": self.diagnostics, "events": self.events,
                "policy": self.policy.record() if self.policy else None,
                "roles": {n: self.client.role(n).public() for n in ("executor", "subagent", "summary") if n in self.client._roles},
                "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
