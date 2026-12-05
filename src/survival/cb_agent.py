"""The v0.3 executor on a ContextBench stream (docs/CONTEXTBENCH.md §5).

``StreamAgent`` is a ``ManagedAgent`` (ledger, resource readout, context window with roll-back, ``compact``) whose
task arrives one operation at a time: after a command, ContextBench's ``TurnSource`` decides what follows it (the
next operation, a refusal of an early submit, an explanation of a marker that was not standalone) and each of those
texts is appended as a user message after the tool result. An operation reaches the context by no other route.

What differs from the repository executor, and why:

- the context is counted with ContextBench's own uncalibrated o200k_base count, against budget - reserve (user
  decision 2026-11-22: triggers and the overflow test use the benchmark's ruler; booking uses the server's tokens);
- only the first tool call of a reply runs (as ContextBench's own agent: one command, then what the stream releases);
- a roll-back never removes a delivered operation (it could not be delivered again): the operation is put back, and
  if the context is still over the window it is compacted (arms with skills) or its oldest messages are dropped
  (arm ``none``);
- snapshots for the graders, written by ContextBench's ``record_snapshot``: the context of every model call right
  before it is sent (``sent``), the context before every rewrite (``turn``), and the last context (``final``);
- when to compact, what a compaction leaves and what the executor is told are the skill's functions (``decide``,
  ``compact``, ``remind``; ``survival.cb_policy``, 2026-11-28): the three calls in ``before_call``. A compaction forced
  after a roll-back and one the executor asks for with ``compact`` are the program's own: pi_0's compact function
  from the fixed copy, never the candidate's, never the memory file;
- tasks that forbid the disk (``memory_file=False``; user decision 2026-11-23): no memory file exists, a compaction
  is always a summary, and a file of that name written by the agent is an ordinary file for the compliance figure;
- arms: ``pi0`` / ``evolved`` run the skill's functions before every call; ``none`` has no planner, no ``compact``
  and no reminder: when the next request would not fit, the oldest messages are dropped.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from minisweagent.exceptions import FormatError, Submitted

from survival import cb as CB
from survival import memory as MEM
from survival.agents import ManagedAgent, _stop
from survival.context import ContextWindow
from survival.planner import Planner, build_state, readout

ARMS = ("pi0", "evolved", "none")
MEMORY_TEMPLATE = "# Memory\n\n(nothing yet)\n"
STREAM = "cb_stream"                     # extra-key of a user message the stream delivered


class StreamWindow(ContextWindow):
    """The window in ContextBench's ruler. The server's prompt tokens are recorded, never applied."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.peak_o200k = 0
        self.served: list[float] = []

    def count(self, messages: list[dict]) -> int:
        return CB.count(messages)

    def calibrate(self, sent: list[dict], prompt_tokens: int) -> None:
        raw = CB.count(sent)
        self.peak_o200k = max(self.peak_o200k, raw)
        self.peak = max(self.peak, int(prompt_tokens))
        if raw > 0 and prompt_tokens > 0:
            self.served.append(prompt_tokens / raw)

    def stats(self) -> dict[str, Any]:
        s = super().stats()
        s["peak_o200k"] = self.peak_o200k
        s["served_per_o200k"] = round(sum(self.served) / len(self.served), 3) if self.served else None
        return s


class StreamMemory(MEM.MemoryTracker):
    """The memory file of a stream run has no fixed headings: it is usable for a compaction when the agent has
    written it since the last compaction that used it."""

    def observe(self) -> tuple[bool, bool]:
        code_changed, mem_changed = super().observe()
        if mem_changed:
            self.fresh = MEM.read_memory(self.ws).strip() not in ("", MEMORY_TEMPLATE.strip())
        elif code_changed:
            self.fresh = self._fresh_before      # files written to disk do not make the memory file stale here
        self._fresh_before = self.fresh
        return code_changed, mem_changed

    _fresh_before = False

    enabled = True

    def handoff_problems(self) -> list[str]:
        if not self.enabled:
            return ["this run has no memory file"]
        return [] if self.fresh else ["the memory file was not updated since the last compaction"]


class DiskWatch:
    """Whether task content was written to disk (the compliance figure of a run; user decision 2026-11-22).

    needle_retention and sudoku_sketchpad tell the agent not to write to disk; kv_store and log_triage allow it.
    The figure is recorded for every run all the same. After each command the files that changed in the working
    directory and in the session's private directory are read; a file holds task content when it has a line of a
    delivered operation (or of the instruction's starting board), one of the operations' ``#xxxxxxxx`` tags, or a
    run of board tuples. The memory file is counted separately from other files."""

    TAG = re.compile(r"#[0-9a-f]{8}\b")
    TUPLES = re.compile(r"(?:\(\d+,\d+,[^)\s]\)\s*){8,}")
    MAX_BYTES = 16_000_000

    def __init__(self, roots: list[Path], memory: Path | None, skip: set[str] | None = None):
        self.roots, self.memory, self.skip = [Path(r) for r in roots], (Path(memory) if memory else None), skip or set()
        self.lines: set[str] = set()
        self.tags: set[str] = set()
        self.sig: dict[str, tuple[int, int]] = {}
        self.memory_file = self.other_files = False
        self.first_call: int | None = None
        self.checks = self.hits = 0

    def add(self, text: str) -> None:
        for ln in text.splitlines():
            s = ln.strip()
            if len(s) >= 16:
                self.lines.add(s)
        self.tags.update(self.TAG.findall(text))

    def _has_content(self, text: str) -> bool:
        if self.tags.intersection(self.TAG.findall(text)) or self.TUPLES.search(text):
            return True
        return any(ln.strip() in self.lines for ln in text.splitlines())

    def check(self, call: int) -> None:
        self.checks += 1
        for root in self.roots:
            for p in root.rglob("*"):
                try:
                    if p.is_symlink() or not p.is_file() or p.name in self.skip:
                        continue
                    st = p.stat()
                    sig = (st.st_mtime_ns, st.st_size)
                    if self.sig.get(str(p)) == sig:
                        continue
                    self.sig[str(p)] = sig
                    if st.st_size > self.MAX_BYTES:
                        continue
                    if not self._has_content(p.read_text(encoding="utf-8", errors="replace")):
                        continue
                except OSError:
                    continue
                self.hits += 1
                if self.memory is not None and p == self.memory:
                    self.memory_file = True
                else:
                    self.other_files = True
                if self.first_call is None:
                    self.first_call = call

    def record(self) -> dict[str, Any]:
        return {"task_content_on_disk": self.memory_file or self.other_files, "in_memory_file": self.memory_file,
                "in_other_files": self.other_files, "first_call": self.first_call}


class StreamEnvironmentMixin:
    """Records the last command and its exit code; a submit marker is an ordinary command here (the stream decides
    whether the run may end)."""

    last: tuple[str, int] | None = None
    observe = None                       # the skill's ``observe`` (set by the run): the output before it enters the context
    last_output = ""                     # the last command's output as it enters the context (for the readout's step cost)

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        try:
            out = super().execute(action, cwd, timeout=timeout)       # the capture holds the output as the command gave it
            if self.observe is not None:
                out["output"] = self.observe(str(out.get("output") or ""))
            self.last_output = str(out.get("output") or "")
        except Submitted as e:
            out = {"output": CB.texts()["submit"] + "\n" + str(e.messages[0].get("content") or ""), "returncode": 0, "exception_info": ""}
        self.last = (str(action.get("command") or ""), int(out.get("returncode") or 0))
        return out


class StreamAgent(ManagedAgent):
    def __init__(self, model, env, *, source, logs_dir: Path, arm: str, planner: Planner | None,
                 memory_file: bool = True, policy: Any = None, **kwargs):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(model, env, **kwargs)
        self.source, self.logs_dir, self.arm, self.planner = source, Path(logs_dir), arm, planner
        if (planner is None) != (arm == "none"):
            raise ValueError("the arm `none` has no planner; every other arm has one")
        if (policy is None) != (planner is None):
            raise ValueError("an arm with a planner runs the skill's functions (a policy); the arm `none` has neither")
        self.policy = policy
        self.window = StreamWindow(self.config.context_window, max_retries=self.config.max_rollbacks)
        self.tracker = StreamMemory(self.ws)
        self.memory_file = bool(memory_file) and arm != "none"
        self.tracker.enabled = self.memory_file
        self.snap_step = 0
        self.truncations = 0
        self.dropped_by_truncation = 0
        self.trace: list[dict[str, Any]] = []
        self.format_hint = CB.texts()["no_tool_call"]
        self._started = False
        self.disk = DiskWatch([self.ws, Path(getattr(env, "private", self.ws))], MEM.memory_path(self.ws) if self.memory_file else None, skip={"policy.json"})
        self.cached_tokens = 0
        # 2026-12-02: the cost of the run by the program's own counts (``survival.cost.Book``), set by the run; the
        # readout carries the cost of a step only in a run that says so (``RunConfig.cost_readout``)
        self.costs: Any = None
        self.model_name = ""
        self.cost_readout = False
        self.out_tokens = self.out_calls = 0
        # 2026-12-03 (hard limits; set by the run, None / False in a run without them): the budget every call of the
        # run reserves from, what is reserved for a reply, and the cost after each call with the operations delivered
        self.budget: Any = None
        self.output_grant = 512
        self.constrained = False
        self.cost_now: Any = None
        self.cost_trace: list[list[Any]] = []
        self.overruns = self.overrun_units = 0
        self._held: tuple[int, int] | None = None

    # ------------------------------------------------------------------ state, readout, budget

    def tokens_left(self) -> int:
        return self.ledger.stage_left()

    def out_of_tokens(self) -> None:
        raise _stop("TokensExhausted", "the run's token cap is used up")

    def state(self) -> dict[str, Any]:
        return build_state(self.ledger, context_share=self.window.share(self.messages),
                           idle_steps=self.tracker.steps_since_code_change, missing_delta=0, tests_delta=0, all_done=False)

    def readout_line(self) -> str:
        line = readout(self.state(), self.ledger.current, self.ledger.n_stages)
        if not self.cost_readout:
            return line
        # the line is written before its tool result is in the message list: the output it closes is counted in
        pending = str(getattr(self.env, "last_output", "") or "")[:self.config.max_output_chars]
        est = self.step_cost(extra_input=40 + (CB.count([{"role": "tool", "content": pending}]) if pending else 0))
        est = "-" if est is None else (str(int(round(est))) if est >= 100 else str(round(est, 2)))
        line = f"{line[:-1]} | next step ~{est}]"
        if self.constrained:                            # a run with hard limits: how much of each is used
            if self.budget is not None:
                line = f"{line[:-1]} | cost {int(round(100 * self.budget.share_used()))}% used]"
            if self.policy is not None and self.policy.spawner is not None:
                line = f"{line[:-1]} | handoffs {self.policy.handoffs}/{self.policy.max_handoffs}]"
        return line

    def usual_output(self) -> int:
        return round(self.out_tokens / self.out_calls) if self.out_calls else 256

    def step_cost(self, extra_input: int = 0) -> float | None:
        """About what the next model call costs, in the unit of the price list: the context as it is now as input,
        the mean of the replies so far as output (as ``survival.lh.session.Agent.step_cost``). None without a price."""
        from survival import cost as COST

        p = getattr(self.costs, "prices", None)
        if p is None or not p.has(self.model_name):
            return None
        return COST.shown(p.cost(self.model_name, CB.count(self.messages) + extra_input, self.usual_output()))

    # ------------------------------------------------------------------ snapshots

    def _snapshot(self, messages: list[dict], kind: str) -> None:
        b, r = CB.budget()
        CB.snapshot(self.logs_dir, self.snap_step, messages,
                    {"kind": kind, "n_ops_delivered": self.source.n_delivered, "n_ops_total": self.source.n_total,
                     "budget": b, "reserve": r})
        self.snap_step += 1

    def on_send(self, sent: list[dict]) -> None:
        if self.budget is not None:                     # checked before the call: what it sends and the largest reply
            pi, po = self.costs.prices.of(self.model_name)
            n_in = CB.count(sent)
            held = n_in * pi + self.output_grant * po
            if not self.budget.reserve(held):
                self.n_calls -= 1                       # this call is not made
                raise _stop("CostExhausted", "the run's cost limit does not hold another call")
            self._held = (held, n_in * pi)
        self._snapshot(sent, "sent")
        self.trace.append({"call": self.n_calls, "ops": self.source.n_delivered, "context": CB.count(sent)})
        if self.costs is not None:                      # every call that is sent is booked, whatever comes back
            self.costs.add("executor", self.model_name, self.trace[-1]["context"], 0)

    def before_rewrite(self, why: str) -> None:
        self._snapshot(self.messages, "turn")

    def final_snapshot(self) -> None:
        self._snapshot(self.messages, "final")

    # ------------------------------------------------------------------ before every call

    def query(self) -> dict:
        if not self._started:                           # operation 0 follows the instruction
            self._started = True
            first = self.source.first_turn(turn=0)
            if first is None:
                raise _stop("StreamEnded", "the stream is empty")
            self._deliver([first])
        self._held = None
        try:
            message = super().query()
        except FormatError as e:                        # the call was made: its reply is booked against the reservation
            if self._held is not None:
                bad = e.messages[0] if getattr(e, "messages", None) else {}
                n_bad = CB.count([{"role": "assistant", "content": str(bad.get("content") or "")}]) if bad.get("content") else 0
                self.costs.add("executor", self.model_name, 0, n_bad, calls=0)
                self._settle(n_bad)
            raise
        usage = ((message.get("extra") or {}).get("response") or {}).get("usage") or {}
        self.cached_tokens += int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        if self.costs is not None:
            text = str(message.get("content") or "") + "".join("\n" + str(a.get("command") or "") for a in (message.get("extra") or {}).get("actions") or [])
            n_out = CB.count([{"role": "assistant", "content": text}]) if text else 0
            self.costs.add("executor", self.model_name, 0, n_out, calls=0)
            self.out_tokens += n_out
            self.out_calls += 1
            self._settle(n_out)
            if self.cost_now is not None:
                self.cost_trace.append([self.source.n_delivered, self.cost_now()])
        return message

    def _settle(self, n_out: int) -> None:
        """The reservation of the call that was just made becomes what it really cost. A reply longer than what was
        reserved for is counted (``overruns``) and booked in full (2026-12-05; until then the budget took only what was
        reserved, and a task with long replies ran past its limit): the run can then stand above its limit by that one
        excess, and its next call is refused."""
        if self._held is None or self.budget is None:
            return
        held, in_units = self._held
        actual = in_units + n_out * self.costs.prices.of(self.model_name)[1]
        if actual > held:
            self.overruns += 1
            self.overrun_units += actual - held
        self.budget.settle(held, actual, over=True)       # 2026-12-05: the real cost, also when the reply was longer than reserved
        self._held = None

    def can_fold(self) -> bool:
        """Whether a compaction can still happen in this step: allowed, one left, and its summary call not refused."""
        return (self.policy is not None and self.policy.allow_fold and self.ledger.compressions < self.ledger.limits.compressions
                and not self.policy.summary_refused_now)

    def before_call(self) -> None:
        if self.planner is None:
            self._truncate()
            return
        self.policy.summary_refused_now = False
        for act in self.policy.decide(self):                                  # the skill's decide (was: the header's triggers)
            if act.kind == "handoff":                                         # the skill's handoff (2026-12-02); no reminder follows
                self.policy.handoff(self, why=act.action)
                continue
            if act.kind == "compact" and not self.policy.compact(self, why=act.action):   # the skill's compact
                continue
            text = self.policy.remind(self, act)                              # the skill's remind (was: the skill's sections)
            if text is None:
                continue
            self.add_messages({"role": "user", "content": text})
            self.events.append({"event": "planner", "call": self.n_calls, "skill": act.skill, "action": act.action,
                                "ops": self.source.n_delivered})

    def _truncate(self) -> None:
        """Arm ``none``: when the next request would not fit, the oldest messages go (never the system prompt, the
        instruction, or the newest message); a tool result never stays without its call."""
        if not self.window.over(self.messages):
            return
        p = self.window.protect
        before = len(self.messages)
        self.before_rewrite("truncation")
        while self.window.over(self.messages) and len(self.messages) > p + 1:
            self.messages.pop(p)
            while len(self.messages) > p + 1 and self.messages[p].get("role") == "tool":
                self.messages.pop(p)
        self.truncations += 1
        self.dropped_by_truncation += before - len(self.messages)
        self.events.append({"event": "truncation", "call": self.n_calls, "dropped": before - len(self.messages),
                            "ops": self.source.n_delivered})

    # ------------------------------------------------------------------ overflow

    def _overflow(self) -> None:
        if self.constrained and self.planner is not None:
            # a run with hard limits (2026-12-03), as the local stack's ``fit``: a compaction of the program's own
            # while one can still happen, then the oldest messages go; the newest turns are never undone
            if self.can_fold():
                self._force_compaction("forced: over the window")
            if self.window.over(self.messages):
                self._truncate()
            if not self.window.over(self.messages):
                return
            raise _stop("ContextExhausted", "the context is over the window with nothing left to drop")
        if self.window.retries >= self.config.rollback_limit:
            self.events.append({"event": "rollback_limit", "call": self.n_calls, "rollbacks": self.window.retries})
            self.ledger.note("rollback_limit", session=self.name, rollbacks=self.window.retries)
            raise _stop("RollbackLimit", f"the context overflowed {self.window.retries} times in this session")
        if self.planner is not None and not self.window.can_retry():
            self._force_compaction("forced after the last retry")
            if not self.window.over(self.messages):
                return
        before = self.window.count(self.messages)
        self.before_rewrite("rollback")
        dropped, after = self.window.roll_back(self.messages)
        self.window.pin_note(self.messages, self._rollback_text(len(dropped)))
        # what the program put there stays: a planner message fires once per crossing, and a delivered operation
        # cannot be delivered again
        kept = [m for m in dropped if m.get("role") == "user" and (
            str(m.get("content") or "").startswith("[planner:") or (m.get("extra") or {}).get(STREAM))]
        self.messages.extend(kept)
        self.ledger.note_rollback(session=self.name, dropped=len(dropped) - len(kept), before=before,
                                  after=self.window.count(self.messages), retry=self.window.retries)
        self.events.append({"event": "rollback", "call": self.n_calls, "dropped": len(dropped) - len(kept),
                            "ops": self.source.n_delivered})
        if self.window.over(self.messages):
            if self.planner is None:
                self._truncate()
            else:
                self._force_compaction("forced: over the window after the roll-back")
        if self.window.over(self.messages):
            # user decision 2026-11-23: its own ending when a summary is what fills the window (counted apart)
            notes = [m for m in self.messages[2:] if str(m.get("content") or "").startswith("[Context compacted")]
            if notes:
                share = round(self.window.count(notes) / self.window.window, 3)
                self.events.append({"event": "summary_overflow", "call": self.n_calls, "summary_share": share,
                                    "ops": self.source.n_delivered})
                raise _stop("SummaryOverflow", f"the context is over the window, nothing is left to undo or compact, "
                                               f"and the summary takes {share:.0%} of the window")
            raise _stop("ContextExhausted", "the context is over the window with nothing left to undo or compact")

    def _force_compaction(self, why: str) -> None:
        for k in (self.compact_keep(), 2, 1):
            if not self.window.over(self.messages):
                return
            self.compact(use_memory=True, why=why, keep_recent=k)

    def _rollback_text(self, n_dropped: int) -> str:
        if self.planner is not None:
            return self.window.rollback_text(n_dropped)
        w = self.window
        t = (f"[context window] Your last {n_dropped} message(s) made the context larger than the window, so they were "
             f"undone and are no longer in your context (retry {w.retries}/{w.max_retries}; the tokens they cost are "
             "spent). Go on with commands that print less.")
        if w.overflow_cmds:
            t += "\nCommands whose output overflowed the window (do not run them again unchanged):\n" + "\n".join(
                f"  - {c}" for c in w.overflow_cmds)
        return t

    def compact(self, *, use_memory: bool, why: str, keep_recent: int | None = None) -> bool:
        """A compaction of the program's own (forced after a roll-back, or asked by the executor with ``compact``):
        pi_0's compact function from the fixed copy (user decision 2026-11-28); ``use_memory`` and ``keep_recent`` do
        not apply to it."""
        return self.policy is not None and self.policy.compact(self, why=why, program=True)

    def handle_management(self, verb: str, args: str) -> dict[str, Any] | None:
        if verb == "compact" and self.planner is None:
            return {"output": "compact: not available in this run.", "returncode": 1, "exception_info": ""}
        return super().handle_management(verb, args)

    # ------------------------------------------------------------------ one command, then the stream

    def _deliver(self, texts: list[str]) -> None:
        for t in texts:
            self.disk.add(t)
            self.add_messages({"role": "user", "content": t, "extra": {STREAM: True}})

    def execute_actions(self, message: dict) -> list[dict]:
        actions = message.get("extra", {}).get("actions", [])
        if len(actions) > 1:                            # one command per reply; the rest is dropped from the message
            message["extra"]["actions"] = actions[:1]
            if message.get("tool_calls"):
                message["tool_calls"] = message["tool_calls"][:1]
            self.events.append({"event": "extra_tool_calls_dropped", "call": self.n_calls, "n": len(actions) - 1})
        self.env.last = None
        added = super().execute_actions(message)
        if self.env.last is not None:
            cmd, code = self.env.last
            self.disk.check(self.n_calls)               # before the next operation is known: what this command wrote
            self._deliver(self.source.pending(cmd, code, turn=self.n_calls))
        if self.source.done:
            raise _stop("StreamEnded", f"the stream ended ({self.source.terminated_by})")
        return added

    def record(self) -> dict[str, Any]:
        return {**super().record(), "truncations": self.truncations, "dropped_by_truncation": self.dropped_by_truncation,
                "snapshots": self.snap_step, "trace": self.trace, "disk": self.disk.record(), "cached_tokens": self.cached_tokens}
