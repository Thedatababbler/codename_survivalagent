"""Context policy as functions of the skill (survival_policy_functions_e5.md; user decisions 2026-11-28).

Three functions, written in the skill documents, replace the fixed trigger, the fixed compaction and the fixed
reminder of the ContextBench executor:

    decide(state) -> "none" | "remind" | "compact"          (memory-compaction)
    compact(messages, state, tools) -> list                  (memory-compaction)
    remind(state) -> str | None                              (token-reminder)

Since 2026-12-02 the interface is the one of the local stack (``survival.lh.policy``), two more functions:

    observe(output, state) -> output                         (memory-compaction)   a command's output before it enters the context
    handoff(messages, state, tools) -> list                  (subagent-handoff)    as compact, plus tools.spawn(...)

and ``decide`` may answer "handoff". A skill set that does not carry them runs the fixed ones, which do nothing
(``observe`` returns the output, ``handoff`` the messages), and a run that does not allow handing off
(``RunConfig.handoff``) writes a "handoff" of ``decide`` down as a diagnostic. With these two the run is what it
was before (the golden replay).

The harness only calls them, books what they spend, checks what they return and falls back:

- they run in a process of their own (``survival.policy_child``) behind the sandbox launcher: the agent user, no
  network, no readable or writable directory beyond the interpreter's own; data goes through a pipe;
- ``tools.summarize`` is the harness's summary call (record frame, one retry, the "unfit" check, the accounting of
  ``cb_run.make_summarizer``); at most ``SUMMARIZE_CALLS`` per ``compact``, output at most ``SUMMARY_SHARE`` of the
  window; ``tools.count_tokens`` is ContextBench's count;
- every return value is checked (``check_compact``, ``check_remind``); a time-out, a crash, a wrong type or a failed
  check makes this one call fall back to pi_0's function of the same name, from the fixed copy in
  ``configs/cb_policy_pi0`` (hash-locked, checked at the start of every run, run in the driver's own process), and is
  written to ``<run>/policy_log.jsonl``;
- the functions get no reference to scoring, accounting, readout, prompts or the sandbox.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import select
import subprocess
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from orchestra import site as SITE
from orchestra.sandbox import policy as SB
from orchestra.sandbox.landlock import Policy as LandlockPolicy
from survival import cb as CB
from survival import policy_ast as AST
from survival import policy_child as CHILD

ROOT = Path(__file__).resolve().parents[2]
FUNCTIONS = ("decide", "compact", "remind")
EXTRA = ("observe", "handoff")      # 2026-12-02: optional in a skill set; absent, the fixed copy (which does nothing) runs
ALL = FUNCTIONS + EXTRA
HOME = {"decide": "memory-compaction", "compact": "memory-compaction", "remind": "token-reminder",
        "observe": "memory-compaction", "handoff": "subagent-handoff"}                              # the document of each
ACTIONS = ("none", "remind", "compact", "handoff")
FIRED = {"remind": ("token-reminder", "remind"), "compact": ("memory-compaction", "framework_compaction"),
         "handoff": ("subagent-handoff", "handoff")}
EXTRA_METHODS = {"handoff": ("spawn",)}
SPAWNS_PER_HANDOFF = 2
RESULT_MARK = "[Sub-agent result]"   # as survival.lh.policy.RESULT_MARK (checked there)

# the fixed copy of pi_0's functions: the fallback of every failed call (user decision 2026-11-28, item 7)
PI0_DIR = ROOT / "configs" / "cb_policy_pi0"
PI0_SHA256 = {
    "decide": "9209701f902951eb09440067cb29923f75d2af58a4ad5a076c9cdebf2034bf9f",
    "compact": "70ac90f67c103128144142ae41a1fdb4aef0e57f8a4b38c9c9502a0c29e47c11",
    "remind": "905d32fb64d0ac730a70418f21ce4faede159753ab83e94d9a9dc7acc84ff0de",
    "observe": "0f7a8fb305aec23c94451b51648bd93b9a480331d845545e02fb3d4916ddaea1",
    "handoff": "c559eb634835a4b6e9c981e814686128472848102f1ebfbafd6af4c343b769c1",
}

DECIDES_PER_CALL = 3                # decide is asked at most this often before one model call; each action at most once
SAMPLES = "policy_samples.jsonl"     # the arguments of some calls of a run, for trial runs (survival.cb_trial)
SAMPLE_LIMIT = {"decide": 120, "remind": 40, "compact": 64, "observe": 4, "handoff": 0}
TIMEOUT = {"decide": 10.0, "remind": 10.0, "compact": 30.0, "observe": 10.0, "handoff": 30.0}   # seconds, not counting summaries and sub-agents
MEMORY_MB = 512
SUMMARIZE_CALLS = 4                 # per compact
SUMMARY_SHARE = 0.25                # of the window: the hard limit of one summary's length
COUNT_CALLS = 50_000                # per compact
REMIND_MAX_CHARS = 900
SCRATCH_MAX_BYTES = 4096
MAX_LINE = 16_000_000               # bytes of one message of the child
NOTE_HEAD = "[Context compacted: summary of your earlier work in this session]"
NOTE_MARK = "[Context compacted"
PLACEHOLDERS = ("ratio", "compressions", "round_tokens")
PYTHON = str(SITE.get_path("paths.python"))     # configs/site.yaml (2026-12-02)
TRACE_DIR: Path | None = None       # the positive control's system-call record (section 9.3): one strace file per process
LH_FAILED = "(the handoff failed: the sub-agent returned no conclusion)"   # as survival.lh.session.FAIL_NOTE (checked there)
STREAM = "cb_stream"                # as survival.cb_agent.STREAM (not imported: cb_agent imports this module)


class PolicyError(RuntimeError):
    """The run must not go on (the fixed copy does not match its hash, the functions are missing, no sandbox)."""


class Failure(Exception):
    """One call of a function failed; ``kind`` is a fixed word, ``text`` a short description without content."""

    def __init__(self, kind: str, text: str = ""):
        super().__init__(f"{kind}: {text}" if text else kind)
        self.kind, self.text = kind, text


@dataclass
class Act:
    kind: str            # "remind" | "compact"
    skill: str
    action: str          # the action name of the records (as the trigger actions were)


# ---------------------------------------------------------------------------------------------- sources

def pi0_sources() -> dict[str, str]:
    """The fixed copy, verified. Raises ``PolicyError`` when a file is missing or its hash is not the locked one."""
    out = {}
    for n in ALL:
        f = PI0_DIR / f"{n}.py"
        if not f.is_file():
            raise PolicyError(f"{f}: the fixed copy of pi_0's {n} is missing")
        data = f.read_bytes()
        got = hashlib.sha256(data).hexdigest()
        if got != PI0_SHA256[n]:
            raise PolicyError(f"{f}: sha256 {got[:16]} is not the locked {PI0_SHA256[n][:16]}; the run does not start")
        out[n] = data.decode("utf-8")
    return out


def functions_of(skills: Any) -> dict[str, str]:
    """The functions of a skill set: the three it must carry, and ``observe`` / ``handoff`` when it carries them.
    The documents that carry functions carry no trigger: ``decide`` replaces the header's rules."""
    out, problems = {}, []
    for n in ALL:
        sk = skills[HOME[n]]
        src = (getattr(sk, "functions", None) or {}).get(n)
        if src:
            out[n] = src
        elif n in FUNCTIONS:
            problems.append(f"{HOME[n]}: no function `{n}`")
    for doc in sorted({HOME[n] for n in out} | {HOME[n] for n in FUNCTIONS}):
        if skills[doc].triggers:
            problems.append(f"{doc}: a document with functions has no triggers (decide replaces them)")
    if problems:
        raise PolicyError("; ".join(problems))
    return out


# ---------------------------------------------------------------------------------------------- wording rules

_DIGIT = re.compile(r"\d")
_PLACE = re.compile(r"\{([^{}]*)\}")
PROSE_MIN = 40                      # a text of a function this long is read as wording, not as a separator


def remind_text_problems(text: str) -> list[str]:
    """What a reminder may not be: too long, a number written by the function, an unknown placeholder, a sentence
    that tells the executor to break its task's instructions, a tag of the kind the operations carry."""
    from survival import cb_evolve as EVO          # late: cb_evolve imports cb_run, which imports this module

    out = []
    if len(text) > REMIND_MAX_CHARS:
        out.append(f"the reminder is {len(text)} characters; at most {REMIND_MAX_CHARS}")
    for name in _PLACE.findall(text):
        if name not in PLACEHOLDERS:
            out.append(f"placeholder {{{name}}} is not one of {', '.join('{' + p + '}' for p in PLACEHOLDERS)}")
    bare = _PLACE.sub("", text)
    if "{" in bare or "}" in bare:
        out.append("a brace outside a placeholder")
    if _DIGIT.search(bare):
        out.append("the reminder holds a number: figures come from placeholders only")
    out += EVO.instruction_problems(bare)
    if EVO._TAG.search(text):
        out.append("holds a tag of the kind the operations carry")
    return out


def instruction_text_problems(text: str) -> list[str]:
    """The rules of a summary call's instruction (as the section it replaces): worded generally."""
    from survival import cb_evolve as EVO

    out = [p.replace(f"'## {EVO.KEEP_SECTION}'", "the summary instruction") for p in EVO.summary_section_problems(text)]
    if re.search(EVO._OVERRIDE, text, re.I):
        out.append("the summary instruction says the task's instructions can be set aside")
    if EVO._TAG.search(text):
        out.append("holds a tag of the kind the operations carry")
    return out


def function_problems(name: str, source: str, forbidden: set[str] | None = None) -> list[str]:
    """Everything a function is checked for before it is written into a skill: the syntax whitelist, then the
    wording of the texts it holds (no task name or term, no absolute amount; a reminder's text by the reminder
    rules, a long text of ``compact`` by the summary-instruction rules)."""
    from survival import cb_evolve as EVO
    from survival.skills import text_problems

    bad = AST.check(source, name, EXTRA_METHODS.get(name, ()))
    if bad:
        return bad
    forbidden = set(EVO.FORBIDDEN if forbidden is None else forbidden)
    out = []
    for ident in sorted(AST.identifiers(source)):
        parts = {ident.lower(), *ident.lower().split("_")}
        hit = sorted(parts & {f.lower() for f in forbidden})
        if hit:
            out.append(f"{name}: the name {ident!r} names a task ({hit[0]})")
    for lit in AST.literals(source):
        out += [f"{name}: {p}" for p in text_problems(lit, forbidden)]
        if EVO._TAG.search(lit):
            out.append(f"{name}: a text holds a tag of the kind the operations carry")
        if name == "remind":
            out += [f"{name}: {p}" for p in remind_text_problems(lit)]
        elif len(lit) >= PROSE_MIN and lit.strip() and NOTE_HEAD not in lit:
            out += [f"{name}: {p}" for p in instruction_text_problems(lit)]
        else:
            low = lit.lower()
            for t in EVO._TASK_TERMS:
                if re.search(rf"(?<![\w]){re.escape(t)}(?:s|es)?(?![\w])", low):
                    out.append(f"{name}: a text uses the task-specific term {t!r}")
    return list(dict.fromkeys(out))


# ---------------------------------------------------------------------------------------------- the view, the checks

def is_note(m: dict) -> bool:
    c = str(m.get("content") or "")
    return m.get("role") == "user" and (c.startswith(NOTE_MARK) or c.startswith(RESULT_MARK))


def view(messages: list[dict]) -> list[dict]:
    """What ``compact`` is given: plain data, one entry per message of the context. ``turn``: the message's number
    in this context; ``commands``: the commands of an assistant turn; ``tokens``: its size (ContextBench's count,
    additive); ``pending``: an operation the executor has not answered yet; ``fixed``: the system prompt or the
    task description; ``summary``: a summary an earlier compaction left."""
    wire = CB.wire(messages)
    last_assistant = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1)
    out = []
    for i, (m, w) in enumerate(zip(messages, wire)):
        out.append({"turn": i, "role": str(w.get("role") or ""), "content": str(w.get("content") or ""),
                    "commands": [str((tc.get("function") or {}).get("arguments", "")) for tc in w.get("tool_calls") or []],
                    "tokens": CB.count([m]),
                    "pending": i > last_assistant and bool((m.get("extra") or {}).get(STREAM)),
                    "fixed": i < 2, "summary": i >= 2 and is_note(m)})
    return out


def _lines(text: str) -> set[str]:
    return {ln for ln in str(text).split("\n") if ln.strip()}


def check_compact(original: list[dict], shown: list[dict], out: Any, summaries: list[str], window: int,
                  count: Callable[[list[dict]], int] = CB.count) -> tuple[list[dict] | None, str]:
    """(the new context, '') when ``out`` passes every rule; (None, '') when it is the context unchanged; else
    (None, which rule failed). ``original``: the executor's messages; ``shown``: their view; ``summaries``: what
    ``tools.summarize`` returned during this call. Rules (section 5; user decision 2026-11-28, item 9):

    1. the whole is at most the window;
    2. every pending operation is kept as it is, and nothing new is placed after it (what followed it in the
       context, a reminder of this step, may stay there);
    3. the system prompt and the task description are kept as they are, first;
    4. a command and its result are kept together or dropped together;
    5. an entry with ``turn`` is that message of the context: its text is the message's text or one unbroken piece
       of it, and its summary mark is the message's; an entry without ``turn`` is a new summary: it carries the
       summary mark, and every line of it is a whole line of a ``summarize`` reply of this call or of a message of
       the context;
    6. turn numbers are those of the context, none twice, in ascending order."""
    if not isinstance(out, list) or len(out) > len(shown) + 8:
        return None, "type: not a list of messages"
    known = set()
    for s in summaries:
        known |= _lines(s)
    source_lines: set[str] | None = None
    new: list[dict] = []
    kept: list[int] = []
    for item in out:
        if not isinstance(item, dict) or not isinstance(item.get("content"), str):
            return None, "type: an entry is not a message with a text"
        turn = item.get("turn")
        if turn is None:
            if item.get("summary") is not True:
                return None, "rule 5: an entry without a turn number is not marked as a summary"
            if not item["content"].strip():
                return None, "rule 5: an empty summary"
            if source_lines is None:
                source_lines = set()
                for v in shown:
                    source_lines |= _lines(v["content"])
            for ln in _lines(item["content"]):
                if ln not in known and ln not in source_lines:
                    return None, "rule 5: a summary holds a line that is neither a summarize reply's nor the context's"
            new.append({"role": "user", "content": NOTE_HEAD + "\n" + item["content"]})
            continue
        if isinstance(turn, bool) or not isinstance(turn, int) or not 0 <= turn < len(shown):
            return None, "rule 6: a turn number that is not in the context"
        if kept and turn <= kept[-1]:
            return None, "rule 6: turn numbers repeated or out of order"
        v, m = shown[turn], original[turn]
        if bool(item.get("summary", False)) != v["summary"]:
            return None, ("rule 5: a summary of the context lost its mark" if v["summary"]
                          else "rule 5: a message that is not a summary carries the summary mark")
        if item.get("role", v["role"]) != v["role"]:
            return None, "rule 5: a message changed its role"
        if item["content"] == v["content"]:
            new.append(m)
        elif v["fixed"] or v["pending"]:
            return None, ("rule 3: the system prompt or the task description was changed" if v["fixed"]
                          else "rule 2: a pending operation was changed")
        elif item["content"] and item["content"] in v["content"]:
            new.append({**m, "content": item["content"]})
        else:
            return None, "rule 5: a message's text is not a piece of the original"
        kept.append(turn)
    have = set(kept)
    if kept[:2] != [0, 1]:
        return None, "rule 3: the system prompt and the task description are not the first two messages"
    pending = [v["turn"] for v in shown if v["pending"]]
    if any(t not in have for t in pending):
        return None, "rule 2: a pending operation was dropped"
    if pending:                                         # nothing new after them: only what already followed them
        first = next(i for i, x in enumerate(out) if x.get("turn") == pending[0])
        if any(x.get("turn") is None for x in out[first:]):
            return None, "rule 2: a summary was placed after a pending operation"
    for i, m in enumerate(original):                    # rule 4, on the ids of real tool calls
        ids = {tc.get("id") for tc in m.get("tool_calls") or [] if tc.get("id")}
        if not ids:
            continue
        results = [j for j, r in enumerate(original) if r.get("role") == "tool" and r.get("tool_call_id") in ids]
        if any((j in have) != (i in have) for j in results):
            return None, "rule 4: a command and its result were separated"
    if kept == list(range(len(shown))) and len(new) == len(shown) and all(a is b for a, b in zip(new, original)):
        return None, ""                                 # nothing was compacted
    if count(new) > window:
        return None, "rule 1: the result is larger than the window"
    return new, ""


def check_remind(value: Any) -> tuple[str | None, str]:
    if value is None:
        return None, ""
    if not isinstance(value, str) or not value.strip():
        return None, "type: not a text or None"
    bad = remind_text_problems(value)
    return (None, "remind: " + bad[0][:80]) if bad else (value, "")


def check_scratch(scratch: Any) -> str:
    if not isinstance(scratch, dict):
        return "scratch: not a dictionary"
    for k, v in scratch.items():
        if not isinstance(k, str) or isinstance(v, bool) or not isinstance(v, (str, int, float)):
            return "scratch: only texts and numbers may be kept"
    if len(json.dumps(scratch).encode("utf-8")) > SCRATCH_MAX_BYTES:
        return f"scratch: more than {SCRATCH_MAX_BYTES} bytes"
    return ""


def record_text(instruction: str, text: str) -> str:
    """The user message of a summary call for a text the function put together: the same frame as
    ``cb_run.record_message`` (the agent's task, then the conversation to replace, marked as a record)."""
    from survival import cb_run as RUN

    return (f"{RUN.RECORD_HEAD}\n\n===== RECORD BEGIN =====\n\n# The agent's task\n\n{instruction}\n\n# The conversation to replace\n\n"
            + text + f"\n\n===== RECORD END =====\n\n{RUN.RECORD_TAIL}")


# ---------------------------------------------------------------------------------------------- the child process

def child_policy() -> LandlockPolicy:
    """No directory to read or write but the interpreter's own files and the network guard; no port."""
    real = os.path.realpath(PYTHON)
    lib = f"/usr/lib/python{'.'.join(real.rsplit('python', 1)[-1].split('.')[:2])}"
    read = [real, lib, "/usr/lib/x86_64-linux-gnu", "/lib64", "/etc/ld.so.cache", str(SB.ensure_netguard().parent)]
    return LandlockPolicy(read=[p for p in read if os.path.exists(p)], write=[], connect_ports=[], restrict_net=True,
                          restrict_fs=True, list_dirs=[])


class Child:
    """The sandboxed process of one run's functions. ``open_builtins`` and ``trace`` are for the checks of section 9
    only (the sandbox as the last line of defence; the system-call record)."""

    def __init__(self, sources: dict[str, str], work: Path, *, open_builtins: bool = False, trace: Path | None = None, branches: bool = False):
        """``branches`` (e10): the functions' branches are marked; ``blocks`` holds them after the start, ``hit`` the
        blocks the last call executed (also when it failed)."""
        from orchestra.sandbox.guard import assert_confined_launch

        self.sources, self.work, self.open_builtins, self.trace = dict(sources), Path(work), open_builtins, trace
        self.branches, self.blocks, self.hit = bool(branches), {}, []
        self.work.mkdir(parents=True, exist_ok=True)
        pol = SB.write_policy(child_policy(), self.work / "sandbox_policy.json")
        self.env = SB.launcher_env({"PATH": "/usr/bin:/bin", "LD_PRELOAD": str(SB.ensure_netguard()),
                                    "PYTHONDONTWRITEBYTECODE": "1", "LANG": "C.UTF-8"})
        code = Path(CHILD.__file__).read_text(encoding="utf-8")
        self.cmd = [*SB.launcher(pol), os.path.realpath(PYTHON), "-I", "-S", "-c", code]
        assert_confined_launch(self.cmd, self.env, role="policy function")
        self.proc: subprocess.Popen | None = None
        self.buf = b""
        self.starts = 0

    def start(self) -> None:
        self.stop()
        cmd = self.cmd if self.trace is None else ["strace", "-f", "-qq", "-o", str(self.trace), *self.cmd]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     cwd="/", env=self.env, close_fds=True)
        self.buf = b""
        self.starts += 1
        self._send({"op": "load", "sources": self.sources, "memory_mb": MEMORY_MB, "open_builtins": self.open_builtins,
                    **({"branches": True} if self.branches else {})})
        ans = self._read(time.monotonic() + 60)
        if ans.get("op") != "loaded":
            self.stop()
            raise Failure("load", str(ans.get("text") or ans.get("op"))[:200])
        if self.branches:
            self.blocks = {k: [str(x) for x in v] for k, v in (ans.get("blocks") or {}).items()}

    def stop(self) -> None:
        if self.proc is not None:
            try:
                self.proc.kill()
            except OSError:
                pass
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            for f in (self.proc.stdin, self.proc.stdout):
                try:
                    f.close()
                except OSError:
                    pass
            self.proc = None

    def _send(self, obj: dict) -> None:
        try:
            self.proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except (OSError, ValueError):
            raise Failure("crash", "the process is gone") from None

    def _read(self, deadline: float) -> dict:
        fd = self.proc.stdout.fileno()
        while b"\n" not in self.buf:
            left = deadline - time.monotonic()
            if left <= 0:
                raise Failure("timeout")
            ready, _, _ = select.select([fd], [], [], left)
            if not ready:
                raise Failure("timeout")
            chunk = os.read(fd, 1 << 16)
            if not chunk:
                code = self.proc.poll()
                raise Failure("crash", f"the process ended ({code})")
            self.buf += chunk
            if len(self.buf) > MAX_LINE:
                raise Failure("output", "more output than a message may hold")
        line, self.buf = self.buf.split(b"\n", 1)
        try:
            msg = json.loads(line)
        except ValueError:
            raise Failure("output", "not a message") from None
        if not isinstance(msg, dict):
            raise Failure("output", "not a message")
        return msg

    def call(self, fn: str, args: dict, tool: Callable[[str, dict], Any] | None = None, timeout: float = 10.0) -> tuple[Any, Any]:
        """(value, scratch). The clock stops while the driver serves a tool request. Any failure kills the process;
        the next call starts a new one."""
        if self.proc is None or self.proc.poll() is not None:
            self.start()
        self.hit = []
        try:
            self._send({"op": "call", "fn": fn, "args": args})
            left = timeout
            failed: Failure | None = None
            while True:
                t0 = time.monotonic()
                msg = self._read(t0 + left)
                left -= time.monotonic() - t0
                op = msg.get("op")
                if op == "tool":
                    try:
                        if failed is not None or tool is None:
                            raise failed or Failure("tool", "no tools in this call")
                        value = tool(str(msg.get("name")), msg.get("args") if isinstance(msg.get("args"), dict) else {})
                        self._send({"op": "tool_result", "value": value})
                    except Failure as f:                # sticky: whatever the function does next, the call has failed
                        failed = failed or f
                        self._send({"op": "tool_error", "text": f.kind})
                elif op == "result":
                    self.hit = [str(x) for x in msg.get("hit") or []] if self.branches else []
                    if failed is not None:
                        raise failed
                    return msg.get("value"), msg.get("scratch")
                elif op == "error":
                    self.hit = [str(x) for x in msg.get("hit") or []] if self.branches else []
                    if failed is not None:
                        raise failed
                    raise Failure(str(msg.get("kind") or "exception"), str(msg.get("text") or "")[:200])
                else:
                    raise Failure("output", "an unknown message")
        except Failure as f:
            self.stop()
            raise f


# ---------------------------------------------------------------------------------------------- the driver

class Policy:
    """One run's policy: the candidate's functions in the sandboxed process, the fixed pi_0 copy in this one."""

    def __init__(self, skills: Any, *, instruction: str, run_dir: Path, summarizer: Any = None,
                 kept: list[dict[str, float | None]] | None = None, sandboxed: bool = True,
                 open_builtins: bool = False, trace: Path | None = None, spawner: Any = None, max_handoffs: int = 0,
                 figures: Callable[[Any], dict[str, Any]] | None = None, rewrite_without_subagent: bool = False, branches: bool = False):
        """``spawner``: what runs a sub-agent (``survival.cb_sub.Spawner``); None in a run that does not hand off.
        ``figures(agent)``: the cost figures of the state (``survival.cb_run``); None in a run without a price list."""
        self.pi0_sources = pi0_sources()                 # verified against the lock at the start of every run
        self.sources = {**{n: self.pi0_sources[n] for n in EXTRA}, **functions_of(skills)}
        problems = [p for n in ALL for p in AST.check(self.sources[n], n, EXTRA_METHODS.get(n, ()))]
        if problems and not open_builtins:
            raise PolicyError("the skill's functions do not pass the syntax check: " + "; ".join(problems[:3]))
        self.pi0 = CHILD.load(self.pi0_sources)
        self.spawner, self.max_handoffs, self.figures = spawner, int(max_handoffs), figures
        # a diagnostic group only (user decision 2026-12-11): a ``handoff`` that starts no sub-agent may rewrite the
        # context, and such a rewrite is counted as a handoff. Not a setting of a policy that keeps the rules.
        self.rewrite_without_subagent = bool(rewrite_without_subagent)
        self.handoffs = self.handoffs_failed = 0
        self.diagnostics: list[dict[str, Any]] = []
        self.observed = [0, 0]                           # tokens of command output before and after ``observe``
        self.instruction, self.run_dir, self.summarizer, self.kept = instruction, Path(run_dir), summarizer, kept
        self.log = self.run_dir / "policy_log.jsonl"
        if trace is None and TRACE_DIR is not None:
            trace = Path(TRACE_DIR) / f"{self.run_dir.name}.strace"
        self.child = Child(self.sources, self.run_dir / "policy", open_builtins=open_builtins, trace=trace, branches=branches) if sandboxed else None
        self.branch_hits: dict[str, dict[str, int]] = {}  # e10: per function, the calls that executed each block
        self.local = None if sandboxed else CHILD.load(self.sources)
        self.scratch: dict[str, Any] = {}                # one per run, empty at its start
        self.handed: list[dict[str, Any]] = []           # one entry per handoff that started a sub-agent (2026-12-04)
        self._carried: dict[str, int] = {}
        self.pi0_scratch: dict[str, Any] = {}
        self.calls = {n: 0 for n in ALL}
        self.fallbacks: list[dict[str, Any]] = []
        self.summarize_calls = 0
        self.program_compactions = 0
        self.summary_shares: list[float] = []
        self.last_pair: dict[str, float | None] = {}
        self.last_compaction_call: int | None = None
        self.rollbacks_seen = 0
        self.rolled_back = False
        self.step_state: dict[str, Any] = {}
        self._instr_ok: dict[str, str] = {}
        # 2026-12-03 (hard limits, set by the run): whether compactions are allowed at all, whether the run has hard
        # limits, and whether a summary call of this step was refused by the cost limit
        self.allow_fold, self.constrained, self.summary_refused_now = True, False, False
        self._sampled = {n: 0 for n in ALL}             # the arguments of some calls, kept for trial runs (cb_trial)

    def _sample(self, fn: str, row: dict[str, Any]) -> None:
        """Keeps what a call of ``fn`` was given, in ``policy_samples.jsonl`` of the run directory: every ``decide``
        and ``remind`` up to a limit, the 1st, 2nd, 4th, 8th ... ``compact``, the first outputs of ``observe``. The file
        is read by nothing in a run; a later evolution tries a candidate's functions on it before they are written
        (``survival.cb_trial``, user decision 2026-12-03). It holds the context, so it is not for an evolver."""
        self._sampled[fn] += 1
        n = self._sampled[fn]
        if n > SAMPLE_LIMIT[fn] or (fn == "compact" and n & (n - 1)):
            return
        try:
            line = json.dumps({"fn": fn, "n": n, **row})
        except (TypeError, ValueError):
            return
        with (self.run_dir / SAMPLES).open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def close(self) -> None:
        if self.child is not None:
            self.child.stop()

    # ------------------------------------------------------------------ state

    def state(self, agent: Any, done: list[str], *, just_compacted: bool = False, scratch: dict | None = None) -> dict[str, Any]:
        """What a function sees of the run: figures and flags only."""
        st = agent.state()
        w = agent.window.window
        used = agent.window.count(agent.messages)
        tr = [t["context"] for t in agent.trace[-6:]]
        since = None if self.last_compaction_call is None else agent.n_calls - self.last_compaction_call
        lim = agent.ledger.limits.compressions
        return {"context": st["context"], "round_tokens": st["round_tokens"], "window": w, "free_tokens": max(0, w - used),
                "growth": [round((b - a) / w, 4) for a, b in zip(tr, tr[1:])],
                "compactions": agent.compactions, "steps_since_compaction": since,
                "last_kept_first": self.last_pair.get("first"), "last_kept_resummary": self.last_pair.get("resummary"),
                "just_rolled_back": self.rolled_back, "just_compacted": bool(just_compacted),
                "step_actions": list(done), "summary_max_tokens": int(SUMMARY_SHARE * w),
                # 2026-12-02: the counts of the two actions and, in a run with a price list, the cost figures
                "folds_left": max(0, lim - agent.ledger.compressions), "allow_fold": self.allow_fold,
                "handoffs": self.handoffs, "handoffs_failed": self.handoffs_failed, "allow_handoff": self.spawner is not None,
                "handoffs_left": max(0, self.max_handoffs - self.handoffs) if self.spawner is not None else 0,
                **(self.figures(agent) if self.figures is not None else {}),
                "scratch": dict(self.scratch if scratch is None else scratch)}

    # ------------------------------------------------------------------ one call, with the fallback

    def _note(self, row: dict[str, Any]) -> None:
        with self.log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **row}) + "\n")

    def _fallback(self, fn: str, agent: Any, kind: str, text: str = "") -> None:
        row = {"event": "fallback", "fn": fn, "reason": kind, "detail": text[:200], "call": getattr(agent, "n_calls", None)}
        self.fallbacks.append({k: row[k] for k in ("fn", "reason", "call")})
        self._note(row)

    def _run(self, fn: str, args: dict, tool: Callable[[str, dict], Any] | None = None) -> Any:
        """The candidate's function; raises ``Failure``. The scratch it returns is kept only when it passes."""
        self.calls[fn] += 1
        if self.child is not None:
            try:
                value, scratch = self.child.call(fn, args, tool, TIMEOUT[fn])
            finally:
                if self.child.branches:
                    got = self.branch_hits.setdefault(fn, {})
                    for k in self.child.hit:
                        got[k] = got.get(k, 0) + 1
        else:
            try:
                value, scratch = CHILD.call(self.local[fn], fn, json.loads(json.dumps(args)), tool or _no_tool)
            except Failure:
                raise
            except Exception as e:  # noqa: BLE001
                raise Failure("exception", type(e).__name__) from None
        bad = check_scratch(scratch)
        if bad:
            raise Failure("scratch", bad)
        self.scratch = scratch
        return value

    def _pi0(self, fn: str, args: dict, tool: Callable[[str, dict], Any] | None = None) -> Any:
        args = json.loads(json.dumps({**args, "state": {**args["state"], "scratch": self.pi0_scratch}}))
        value, scratch = CHILD.call(self.pi0[fn], fn, args, tool or _no_tool)
        self.pi0_scratch = scratch
        return value

    # ------------------------------------------------------------------ decide

    def decide(self, agent: Any) -> Iterator[Act]:
        """Before one model call: ``decide`` is asked up to ``DECIDES_PER_CALL`` times, the state fresh each time;
        it ends with "none" or with an action already taken in this step."""
        agent.planner.ticks += 1
        self.rolled_back = agent.window.retries > self.rollbacks_seen
        self.rollbacks_seen = agent.window.retries
        st0 = agent.state()
        self.step_state = {k: st0[k] for k in ("stage_tokens", "round_tokens", "context")}
        done: list[str] = []
        for _ in range(DECIDES_PER_CALL):
            st = self.state(agent, done)
            self._sample("decide", {"state": st})
            try:
                a = self._run("decide", {"state": st})
                if a not in ACTIONS:
                    raise Failure("type", "not one of " + ", ".join(ACTIONS))
            except Failure as f:
                self._fallback("decide", agent, f.kind, f.text)
                a = self._pi0("decide", {"state": st})
            if a == "none" or a in done:
                return
            done.append(a)
            if a == "compact" and self.constrained:      # as the local stack: an action the run does not allow is written down
                why = "" if self.allow_fold else "folding is not allowed"
                why = why or ("" if agent.ledger.compressions < agent.ledger.limits.compressions else "no fold left")
                if why:
                    self.diagnostics.append({"call": agent.n_calls, "action": a, "why": why})
                    self._note({"event": "diagnostic", "action": a, "why": why, "call": agent.n_calls})
                    return
            if a == "handoff":
                why = "" if self.spawner is not None else "handing off is not part of this run"
                why = why or ("" if self.handoffs < self.max_handoffs else "no handoff left")
                if why:                                  # written down; nothing is managed in this step
                    self.diagnostics.append({"call": agent.n_calls, "action": a, "why": why})
                    self._note({"event": "diagnostic", "action": a, "why": why, "call": agent.n_calls})
                    return
            skill, action = FIRED[a]
            agent.planner.fired.append({"tick": agent.planner.ticks, "skill": skill, "action": action, "when": "decide",
                                        "mode": "function", "state": dict(self.step_state), "stage": agent.ledger.current})
            yield Act(kind=a, skill=skill, action=action)

    # ------------------------------------------------------------------ compact

    def _tools(self, spent: dict[str, Any], shown: list[dict] | None = None) -> Callable[[str, dict], Any]:
        """``shown``: the view of the context, given by ``handoff`` only: with it ``tools.spawn`` exists."""
        from survival import cb_run as RUN

        cap = int(SUMMARY_SHARE * CB.usable())

        def spawn(args: dict) -> str:
            from survival.lh import policy as LH

            if shown is None or self.spawner is None:
                raise Failure("tool", "spawn: only handoff may start a sub-agent, in a run that allows it")
            brief, carry, tb, ms, win, model = LH.spawn_args(args)
            instr = LH.spawn_instruction(args, self._instr_ok)
            if spent["spawns"] >= SPAWNS_PER_HANDOFF:
                raise Failure("tool", f"spawn called more than {SPAWNS_PER_HANDOFF} times in one handoff")
            known: set[str] = set()
            for v in shown:
                known |= _lines(v["content"])
            for x in spent["summaries"]:
                known |= _lines(x)
            if any(ln not in known for ln in _lines(brief) | _lines(carry)):
                raise Failure("tool", "spawn: the brief or the carry holds a line that is neither the context's nor a summarize reply's")
            spent["spawns"] += 1
            spent.setdefault("carries", []).append(carry)
            result = self.spawner(LH.with_instruction(instr, brief), carry, tb, ms, win, model)
            spent["results"].append(result)
            return result

        def tool(name: str, args: dict) -> Any:
            if name == "spawn":
                return spawn(args)
            if name == "count_tokens":
                spent["counts"] += 1
                if spent["counts"] > COUNT_CALLS:
                    raise Failure("tool", "count_tokens called too often")
                if not isinstance(args.get("text"), str):
                    raise Failure("tool", "count_tokens: not a text")
                return RUN.text_tokens(args["text"])
            if name != "summarize":
                raise Failure("tool", "an unknown tool")
            text, instr, mt = args.get("text"), args.get("instruction"), args.get("max_tokens")
            if not isinstance(text, str) or not isinstance(instr, str) or isinstance(mt, bool) or not isinstance(mt, (int, float)):
                raise Failure("tool", "summarize: wrong arguments")
            if len(spent["summaries"]) >= SUMMARIZE_CALLS:
                raise Failure("tool", f"summarize called more than {SUMMARIZE_CALLS} times in one compact")
            if not 1 <= int(mt) <= cap:
                raise Failure("tool", "summarize: max_tokens over the limit")
            if instr not in self._instr_ok:
                bad = instruction_text_problems(instr)
                self._instr_ok[instr] = bad[0][:80] if bad else ""
            if self._instr_ok[instr] or not instr.strip():
                raise Failure("tool", "summarize: the instruction is not worded generally")
            reply, p, c, tries, chars = self.summarizer.ask(record_text(self.instruction, text), instr, int(mt))
            self.summarize_calls += 1
            spent["p"] += p
            spent["c"] += c
            spent["summaries"].append(reply)
            self.summarizer.write({"system": instr, "kind": "policy", "user_chars": chars, "tries": tries,
                                   "unfit": bool(tries[-1]["problem"]), "max_tokens": int(mt)})
            return reply
        return tool

    def compact(self, agent: Any, why: str, program: bool = False) -> bool:
        """The skill's ``compact`` on the executor's context; True when the context was replaced. What the function
        spent on summaries is charged whether or not its result is used. ``program``: a compaction of the program's
        own (forced after a roll-back, or asked by the executor with ``compact``): pi_0's compact from the fixed copy,
        never the candidate's (user decision 2026-11-28)."""
        from survival import cb_run as RUN

        if self.summarizer is None:
            return False
        if agent.ledger.compressions >= agent.ledger.limits.compressions:
            return agent.ledger.use_compression()       # refused and logged by the ledger; nothing is spent
        shown = view(agent.messages)
        st = self.state(agent, ["compact"])
        new, spent = None, {"p": 0, "c": 0, "summaries": [], "counts": 0}
        if not program:
            self._sample("compact", {"state": st, "messages": agent.messages})
        try:
            if program:
                raise Failure("program")
            out = self._run("compact", {"messages": shown, "state": st}, self._tools(spent))
            new, reason = check_compact(agent.messages, shown, out, spent["summaries"], agent.window.window, agent.window.count)
            if reason:
                raise Failure(reason.split(":")[0], reason)
        except Failure as f:
            if spent["p"] or spent["c"]:
                agent.ledger.charge(spent["p"], spent["c"], quota_id=agent.quota_id, what="compression")
            if f.kind == "cost_limit":                  # the cost limit refused a summary call: no compaction, no fall-back
                return self._no_summary(agent, why)
            if program:
                self.program_compactions += 1
            else:
                self._fallback("compact", agent, f.kind, f.text)
            spent = {"p": 0, "c": 0, "summaries": [], "counts": 0}
            try:
                out = self._pi0("compact", {"messages": shown, "state": st}, self._tools(spent))
            except Failure as f2:
                if f2.kind != "cost_limit":
                    raise
                if spent["p"] or spent["c"]:
                    agent.ledger.charge(spent["p"], spent["c"], quota_id=agent.quota_id, what="compression")
                return self._no_summary(agent, why)
            new, reason = check_compact(agent.messages, shown, out, spent["summaries"], 10**12, agent.window.count)
            if reason:
                raise PolicyError(f"the fixed pi_0 compact failed its own check ({reason})") from None
        if spent["p"] or spent["c"]:
            agent.ledger.charge(spent["p"], spent["c"], quota_id=agent.quota_id, what="compression")
        if new is None:
            return False
        if not agent.ledger.use_compression():
            return False
        old = agent.messages
        ids = {id(m) for m in new}
        gone = [m for i, m in enumerate(old) if i >= 2 and id(m) not in ids]
        previous = next((str(m.get("content") or "").split("\n", 1)[-1] for m in old[2:] if is_note(m)), None)
        summary = "\n\n".join(str(m["content"]).split("\n", 1)[-1] for m in new[2:] if is_note(m))
        pair = RUN.retention_pair(previous, [m for m in gone if not is_note(m)], summary)
        self.last_pair = pair
        if self.kept is not None:
            self.kept.append(pair)
        # how much of the window the summaries left in the context take (a diagnostic figure, user decision 2026-11-28)
        share = round(agent.window.count([m for m in new[2:] if is_note(m)]) / agent.window.window, 4)
        self.summary_shares.append(share)
        self.summarizer.write({"kind": "compaction", "replaced_messages": len(gone), "retention": pair, "summary_share": share,
                               "summary_chars": len(summary), "summarize_calls": len(spent["summaries"]), "program": bool(program)})
        agent.before_rewrite("compaction")
        agent.messages = new
        lead = 2
        while lead < len(new) and is_note(new[lead]):
            lead += 1
        agent.window.reset_prefix(lead)
        agent.compactions += 1
        agent.events.append({"event": "compaction", "call": agent.n_calls, "why": why, "from_memory": False,
                             "ops": agent.source.n_delivered,
                             "kept_turns": sum(1 for m in new[lead:] if m.get("role") == "assistant"),
                             "kept_tokens": agent.window.count(new[lead:])})
        agent.ledger.note("compaction_done", session=agent.name, why=why, from_memory=False)
        self.last_compaction_call = agent.n_calls
        return True

    def _no_summary(self, agent: Any, why: str) -> bool:
        """A compaction that the cost limit stopped: nothing changes; the step goes on without one."""
        self.summary_refused_now = True
        self.diagnostics.append({"call": agent.n_calls, "action": "compact", "why": "the cost limit does not hold the summary call"})
        self._note({"event": "diagnostic", "action": "compact", "why": "the cost limit does not hold the summary call", "call": agent.n_calls})
        return False

    # ------------------------------------------------------------------ observe, handoff (2026-12-02)

    def observe(self, agent: Any, output: str) -> str:
        """A command's output before it enters the context: pieces of it, in order, optionally joined by the
        omission mark; anything else falls back to the output as it is. The fixed function returns the output and
        is not run at all."""
        from survival import cb_run as RUN
        from survival.lh import policy as LH

        text = output
        if self._sampled["observe"] < SAMPLE_LIMIT["observe"]:
            self._sample("observe", {"state": self.state(agent, []), "output": output})
        if self.sources["observe"].strip() != self.pi0_sources["observe"].strip():
            try:
                text, reason = LH.check_observe(output, self._run("observe", {"output": output, "state": self.state(agent, [])}))
                if reason:
                    raise Failure(reason.split(":")[0], reason)
            except Failure as f:
                self._fallback("observe", agent, f.kind, f.text)
                text = output
        self.observed[0] += RUN.text_tokens(output)
        self.observed[1] += RUN.text_tokens(text)
        return text

    def handoff(self, agent: Any, why: str) -> bool:
        """The skill's ``handoff`` on the executor's context; True when the context was replaced. What it spent (its
        summaries, its sub-agents) is charged whatever becomes of its result. A handoff that fails -- a broken rule,
        a crash, a context rewritten without a sub-agent -- changes nothing, and the program compacts with pi_0's
        compact instead."""
        from survival.lh import policy as LH

        shown = view(agent.messages)
        st = self.state(agent, ["handoff"])
        spent = {"p": 0, "c": 0, "summaries": [], "counts": 0, "spawns": 0, "results": []}
        new, failed = None, ""
        try:
            out = self._run("handoff", {"messages": shown, "state": st}, self._tools(spent, shown))
            new, reason = LH.check_rewrite(agent.messages, shown, out, spent["summaries"] + spent["results"], agent.window.window, agent.window.count)
            if reason:
                raise Failure(reason.split(":")[0], reason)
            if new is not None and not spent["spawns"] and not self.rewrite_without_subagent:
                raise Failure("no_spawn", "the context was rewritten without a sub-agent")
        except Failure as f:
            if f.kind == "cost_limit":                  # the cost limit refused a call of the handoff: written down, not a fall-back
                self.diagnostics.append({"call": agent.n_calls, "action": "handoff", "why": "the cost limit does not hold it"})
                self._note({"event": "diagnostic", "action": "handoff", "why": "the cost limit does not hold it", "call": agent.n_calls})
            else:
                self._fallback("handoff", agent, f.kind, f.text)
            new, failed = None, f.kind
        if spent["p"] or spent["c"]:
            agent.ledger.charge(spent["p"], spent["c"], quota_id=agent.quota_id, what="compression")
        if spent["spawns"] or (self.rewrite_without_subagent and new is not None):   # counted only when a sub-agent was started (the diagnostic group: also a rewrite)
            self.handoffs += 1
            n_failed = sum(1 for r in spent["results"] if LH_FAILED in r) + (spent["spawns"] - len(spent["results"]))
            self.handoffs_failed += n_failed or (1 if new is None else 0)   # 2026-12-04: one that left the context as it was failed
            self.handed.append(self._handed(agent, spent, new))
        if new is None:
            agent.events.append({"event": "handoff_failed", "call": agent.n_calls, "reason": failed or "unchanged", "subagents": spent["spawns"],
                                 "ops": agent.source.n_delivered})
            if failed:
                self.compact(agent, why="handoff failed", program=True)
            return False
        agent.before_rewrite("handoff")
        agent.messages = new
        lead = 2
        while lead < len(new) and is_note(new[lead]):
            lead += 1
        agent.window.reset_prefix(lead)
        agent.events.append({"event": "handoff", "call": agent.n_calls, "why": why, "subagents": spent["spawns"], "ops": agent.source.n_delivered,
                             "kept_tokens": agent.window.count(new[lead:])})
        agent.ledger.note("handoff_done", session=agent.name, why=why, subagents=spent["spawns"])
        return True

    def _handed(self, agent: Any, spent: dict[str, Any], new: list[dict] | None) -> dict[str, Any]:
        """Figures of one handoff that started a sub-agent (2026-12-04): the size of what was carried, of what took
        its place, the lines of the result that are not lines of what was carried, whether the same text was carried
        before in this run."""
        import hashlib

        carries, results = spent.get("carries") or [], spent["results"]
        carry = "\n".join(carries)
        key = hashlib.sha256(carry.encode("utf-8")).hexdigest()
        self._carried[key] = self._carried.get(key, 0) + 1
        ids = {id(m) for m in agent.messages}
        src = _lines(carry)
        return {"call": agent.n_calls, "ops": agent.source.n_delivered, "carried_tokens": agent.window.count([{"role": "user", "content": carry}]),
                "placed_tokens": None if new is None else agent.window.count([m for m in new if id(m) not in ids]),
                "changed": new is not None, "times_carried": self._carried[key],
                "result_lines": sum(len(_lines(r)) - (1 if r.startswith(RESULT_MARK) else 0) for r in results),
                "lines_not_in_carried": sum(1 for r in results for ln in _lines(r) if ln not in src and ln != RESULT_MARK and LH_FAILED not in ln)}

    # ------------------------------------------------------------------ remind

    def remind(self, agent: Any, act: Act) -> str | None:
        """The text for the executor after ``decide`` said "remind", or after a compaction was done
        (``state["just_compacted"]``). The figures of a placeholder are the readout's."""
        st = self.state(agent, [act.kind], just_compacted=act.kind == "compact")
        self._sample("remind", {"state": st})
        try:
            text, reason = check_remind(self._run("remind", {"state": st}))
            if reason:
                raise Failure(reason.split(":")[0], reason)
        except Failure as f:
            self._fallback("remind", agent, f.kind, f.text)
            text, reason = check_remind(self._pi0("remind", {"state": st}))
            if reason:
                raise PolicyError(f"the fixed pi_0 remind failed its own check ({reason})") from None
        if text is None:
            return None
        rs = agent.state()
        pct = lambda x: f"{int(round(100 * x))}%"  # noqa: E731
        fill = {"ratio": pct(rs["context"]), "compressions": str(rs["compressions"]), "round_tokens": pct(rs["round_tokens"])}
        return f"[planner: {act.skill}] " + _PLACE.sub(lambda m: fill[m.group(1)], text)

    # ------------------------------------------------------------------ the record

    def record(self) -> dict[str, Any]:
        """Figures and fixed words only (an evolver may read them)."""
        reasons: dict[str, int] = {}
        for f in self.fallbacks:
            key = f"{f['fn']}: {f['reason']}"
            reasons[key] = reasons.get(key, 0) + 1
        sh = self.summary_shares
        return {"calls": dict(self.calls), "fallbacks": len(self.fallbacks), "fallback_reasons": reasons,
                "summary_share": {"n": len(sh), "mean": round(sum(sh) / len(sh), 4), "max": max(sh)} if sh else None,
                "summarize_calls": self.summarize_calls, "process_starts": self.child.starts if self.child is not None else 0}

    def record_branches(self) -> dict[str, Any]:
        """e10: per function of the skill, every marked block with the number of calls that executed it (0: never), and
        the source line it begins on. Only in a run whose branches are marked."""
        if self.child is None or not self.child.branches:
            return {}
        out = {}
        for fn in ALL:                                   # the marks as the process makes them (parsed here, nothing run)
            marks = self.child.blocks.get(fn) or CHILD.marked(self.sources[fn])[1]
            lines = self.sources[fn].splitlines()
            hits = self.branch_hits.get(fn, {})
            out[fn] = {m: {"calls": hits.get(m, 0), "line": lines[int(m.split(":")[0]) - 1].strip()[:120]} for m in marks}
        return out

    def record_new(self) -> dict[str, Any]:
        """The figures of the two functions of 2026-12-02 (kept apart from ``record``, which the golden replay compares)."""
        o = self.observed
        return {"handoffs": self.handoffs, "handoffs_failed": self.handoffs_failed, "handoff_allowed": self.spawner is not None,
                "handed": list(self.handed), "scratch_numbers": {k: v for k, v in self.scratch.items() if isinstance(v, (int, float)) and not isinstance(v, bool)},
                "max_handoffs": self.max_handoffs, "diagnostics": list(self.diagnostics),
                "subagents": list(getattr(self.spawner, "subs", []) or []),
                "observe": {"tokens_before": o[0], "tokens_after": o[1], "ratio": round(o[1] / o[0], 4) if o[0] else None}}


def _no_tool(name: str, args: dict) -> Any:
    raise Failure("tool", "no tools in this call")
