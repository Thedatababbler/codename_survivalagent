"""AgentWorld e12: the team's coordination as three functions (user decision 2026-12-26; docs/AGENTWORLD.md section 9).

    on_complete(state) -> None | str      an agent calls ``complete``: None lets it end; a text stops it, and the agent
                                          gets the text (after the fixed line ``[COMPLETION CHECK]``) as the tool's
                                          result. At most ``MAX_INTERCEPTS`` per agent; after that ``complete`` ends it
                                          without asking the function.
    connect(state) -> [{"to": code, "text": str}, ...]
                                          before an agent's model call: pieces of what this agent can see, each a
                                          verbatim excerpt of its material (its observation as shown to it, the result
                                          of its last action, the chat lines it has received), forwarded to teammates.
                                          A teammate gets them with its next model call, as a user message; its input
                                          tokens carry them (that is their cost). Each link is recorded (from, to,
                                          tokens).
    remind_turn(state) -> None | str      a text added to this agent's model call, as a user message (this call only).

``state`` (plain data; the same for the three, plus ``claim`` for on_complete): the agent's code and its teammates'
codes (A1, A2, A3), the objective text of the task, its own observation as parsed data (``observation``: location,
nearby resources and creatures, players, its inventory and status) and its inventory as a list, the chat lines it
has received (sender's code, text), its own actions so far (tool, arguments, result; the last ones), its turn
number, its action steps used and allowed, the share of the run's cost limit used, how often it called complete
and how often that was stopped. Nothing from a checker, the sealed side or the early-stop check is in it.

The functions run in the sandboxed function process of ``survival.cb_policy.Child`` (the agent user, no network, no
readable directory; ``survival.policy_ast``'s whitelist; ``survival.policy_child``'s safe builtins), with their
branches marked. A call that fails (time-out, crash, a value of the wrong kind, a check below) falls back to pi_0's
answer for that call (``None`` / ``[]`` / ``None``) and is written to the run's ``aw_policy_log.jsonl``.
pi_0's three functions are the fixed copy in ``configs/aw_policy_pi0`` (hash-locked below).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from survival import cb as CB
from survival import cb_policy as POLICY
from survival import policy_ast as AST

ROOT = Path(__file__).resolve().parents[2]
FUNCTIONS = ("on_complete", "connect", "remind_turn")
PI0_DIR = ROOT / "configs" / "aw_policy_pi0"
PI0_SHA256 = {"on_complete": "52341f07ee3c7fb374e98dfb199e420dd4bdda81b4cecdcb21398782634bd136",
              "connect": "c388f8cbe4b6659f1e3dc21c28081704dc45f64522d346bd7162de77bba19b01",
              "remind_turn": "952e62a12f5bc6011e2889fc582099f379b09b9759d09e8538d0da45de50f3db"}
PI0_VALUE = {"on_complete": None, "connect": [], "remind_turn": None}
CHECK_MARK = "[COMPLETION CHECK]"          # as aw_agentside.aw_agent.CHECK_MARK
LINK_HEAD = "[Forwarded from teammate {code}]"
REMIND_HEAD = "[Note]"
MAX_INTERCEPTS = 3                          # per agent; then complete ends it without asking the function
COMPLETE_MAX_CHARS = 1500
REMIND_MAX_CHARS = 900
LINKS_PER_CALL = 3
LINK_MAX_TOKENS = 600                       # one link
LINKS_MAX_TOKENS = 1000                     # all links of one call
ACTIONS_SHOWN = 12                          # the agent's last actions in the state
RESULT_CHARS = 400                          # of each action's result in the state
TIMEOUT = 10.0
SAMPLE_LIMIT = {"on_complete": 12, "connect": 33, "remind_turn": 33}
SAMPLE_TURNS = {1, 2, 3, 5, 8, 12, 17, 23, 30, 38, 47}   # spread over a run, so that late situations are tried too
SAMPLES = "aw_policy_samples.jsonl"         # states of some calls of a run, for trial runs (holds game content: not in git, not for the evolver)
OBS_HEAD = "=== CURRENT ENVIRONMENT OBSERVATION ==="
OBS_END = "=== END OBSERVATION ==="
CHAT_HEAD, CHAT_END = "=== CHAT HISTORY ===", "=== END CHAT HISTORY ==="
_CHAT_LINE = re.compile(r"^\[[^\]]*\]\s*([^:]+):\s?(.*)$")
_TAG = re.compile(r"#[0-9a-f]{8}\b")


class AwPolicyError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------- sources, checks

def pi0_sources() -> dict[str, str]:
    out = {}
    for fn in FUNCTIONS:
        src = (PI0_DIR / f"{fn}.py").read_text(encoding="utf-8")
        if hashlib.sha256(src.encode()).hexdigest() != PI0_SHA256[fn]:
            raise AwPolicyError(f"the fixed copy of pi_0's {fn} does not match its hash")
        out[fn] = src
    return out


def load_dir(d: Path) -> dict[str, str]:
    """A combination: one file per function (``<name>.py``); a missing file is pi_0's function."""
    base = pi0_sources()
    for fn in FUNCTIONS:
        f = Path(d) / f"{fn}.py"
        if f.is_file():
            base[fn] = f.read_text(encoding="utf-8")
    return base


STOP_WORDS = {"a", "an", "of", "the", "in", "and", "or", "to", "with", "s", "best", "day", "key", "man", "life", "play", "pro",
              "side", "slot", "old", "big", "mini", "card", "book", "tier", "shot", "star", "item", "items", "agent", "agents",
              "team", "task", "objective", "complete", "message", "chat", "inventory", "count", "round", "turn", "action",
              "result", "observation", "player", "players", "level", "skill", "skills", "status", "own", "you", "your",
              # the game's mechanics and the tools' own words (the interface text uses them)
              "cooperative", "craft", "crafting", "creature", "creatures", "foraging", "resource", "resources", "string",
              "gather", "harvest", "attack", "equip", "transfer", "move", "sleep", "food", "pack", "deep", "odd", "boy",
              "girl", "lady", "wife", "hunt", "material", "materials", "tool", "tools"}


def vocabulary(game_data: Path, task_files: list[Path]) -> set[str]:
    """The words a function's texts may not hold: every item and creature key of the game and the words of their
    names, the words of the evolution tasks' names and of their agents' user names (STOP_WORDS excepted)."""
    import yaml

    words: set[str] = set()
    for f in ("items.json", "mobs.json", "npcs.json"):
        p = Path(game_data) / f
        if not p.is_file():
            continue
        for k, v in json.loads(p.read_text()).items():
            words.add(k.lower())
            if isinstance(v, dict) and isinstance(v.get("name"), str):
                words.update(re.findall(r"[a-z]+", v["name"].lower()))
    for f in task_files:
        d = yaml.safe_load(Path(f).read_text()) or {}
        t = d.get("task") or {}
        words.update(re.findall(r"[a-z]+", str(t.get("name", "")).lower()))
        for k, v in d.items():
            if re.fullmatch(r"agent_\d+", str(k)) and isinstance(v, dict):
                words.update(re.findall(r"[a-z]+", str(v.get("username", "")).lower()))
                words.update(w.lower() for w in (v.get("skill_levels") or {}))
    return {w for w in words if len(w) >= 3 and w not in STOP_WORDS and not w.isdigit()}


def name_terms(game_data: Path, task_files: list[Path], skills_source: Path | None = None) -> set[str]:
    """The names a function's texts may not hold (2026-12-27 user decision, docs/AGENTWORLD.md section 9.4): each one
    a complete name of the game or of the tasks, lowercased, its words joined by one space. A one-word name is a term
    by itself; a name of several words is a term only as the whole phrase, so a word that is merely part of a name
    ('another' of 'Another Village Girl') is not one. Sources: the keys and names of items, creatures and characters,
    the game's skills, the warp places of the map, the evolution tasks' names, their agents' user names and skills.
    One-word names in STOP_WORDS (the game's mechanics words the interface itself uses) and shorter than 3 letters are
    left out, as before."""
    import yaml

    names: set[str] = set()

    def add(s: str) -> None:
        words = re.findall(r"[a-z0-9]+", str(s).lower())
        if words:
            names.add(" ".join(words))

    gd = Path(game_data)
    for f in ("items.json", "mobs.json", "npcs.json"):
        p = gd / f
        if not p.is_file():
            continue
        for k, v in json.loads(p.read_text()).items():
            add(k)
            if isinstance(v, dict) and isinstance(v.get("name"), str):
                add(v["name"])
    world = gd / "map" / "world.json"
    if world.is_file():
        for a in (json.loads(world.read_text()).get("areas") or {}).get("warps") or []:
            if isinstance(a, dict) and a.get("name"):
                add(a["name"])
    if skills_source is not None and Path(skills_source).is_file():
        m = re.search(r"enum Skills \{([^}]*)\}", Path(skills_source).read_text())
        for s in re.findall(r"^\s*([A-Za-z]+)\s*,?", m.group(1) if m else "", re.M):
            add(s)
    for f in task_files:
        d = yaml.safe_load(Path(f).read_text()) or {}
        add((d.get("task") or {}).get("name", ""))
        for k, v in d.items():
            if re.fullmatch(r"agent_\d+", str(k)) and isinstance(v, dict):
                add(v.get("username", ""))
                for s in v.get("skill_levels") or {}:
                    add(s)
    out = set()
    for n in names:
        if " " not in n and (len(n) < 3 or n in STOP_WORDS or n.isdigit()):
            continue
        out.add(n)
    return out


def _term_pattern(term: str) -> str:
    words = term.split(" ")
    last = words[-1]
    tail = rf"(?:{re.escape(last)}(?:s|es)?|{re.escape(last[:-1])}ies)" if last.endswith("y") and len(last) > 2 else rf"{re.escape(last)}(?:s|es)?"
    body = r"[^a-z0-9]+".join([re.escape(w) for w in words[:-1]] + [tail])
    return rf"(?<![a-z0-9]){body}(?![a-z0-9])"


def function_problems(name: str, source: str, forbidden: set[str]) -> list[str]:
    """Before a function is written: the syntax whitelist, then the texts it holds (no task term, no tag)."""
    if name not in FUNCTIONS:
        return [f"{name!r} is not one of {', '.join(FUNCTIONS)}"]
    bad = AST.check(source, name)
    if bad:
        return bad
    out = []
    for ident in sorted(AST.identifiers(source)):
        spaced = " ".join(p for p in ident.lower().split("_") if p)
        hit = sorted(w for w in forbidden if w == ident.lower() or re.search(_term_pattern(w), spaced))
        if hit:
            out.append(f"{name}: the name {ident!r} uses a task term ({hit[0]})")
    for lit in AST.literals(source):
        low = lit.lower()
        for w in sorted(forbidden):
            if re.search(_term_pattern(w), low):
                out.append(f"{name}: a text uses a task term ({w!r})")
                break
        if _TAG.search(lit):
            out.append(f"{name}: a text holds a tag of the kind the harness uses")
        if CHECK_MARK in lit or "[Forwarded from" in lit:
            out.append(f"{name}: a text holds one of the harness's own marks")
    return list(dict.fromkeys(out))


# ---------------------------------------------------------------------------------------------- the state

def split_system(system: str) -> tuple[str, dict | None, str]:
    """(observation block text as shown, its parsed data or None, chat block text) of an agent's system message."""
    obs_text, obs = "", None
    i = system.find(OBS_HEAD)
    if i >= 0:
        j = system.find(OBS_END, i)
        obs_text = system[i + len(OBS_HEAD): j if j >= 0 else len(system)].strip()
        k = obs_text.find("{")
        if k >= 0:
            try:
                obs = json.loads(obs_text[k:])
            except ValueError:
                obs = None
    chat = ""
    a = system.find(CHAT_HEAD)
    if a >= 0:
        b = system.find(CHAT_END, a)
        chat = system[a + len(CHAT_HEAD): b if b >= 0 else len(system)].strip()
    return obs_text, obs, chat


def parse_observation(text: str) -> dict | None:
    k = (text or "").find("{")
    if k < 0:
        return None
    try:
        return json.loads(text[k:])
    except ValueError:
        return None


def inventory_of(obs: dict | None) -> tuple[list[dict], list[str]]:
    inv = (obs or {}).get("inventory") or {}
    items = [{"key": str(i.get("key")), "name": str(i.get("name") or i.get("key")), "count": int(i.get("count") or 1)}
             for i in inv.get("items") or [] if isinstance(i, dict)]
    worn = [str(e.get("key") or e.get("name")) for e in inv.get("equipped") or [] if isinstance(e, dict)]
    return items, worn


def chats_of(chat_block: str, codes: dict[str, str]) -> list[dict]:
    """The chat lines an agent has received: sender's code (``world`` for the game's own lines, ``other`` for a name
    that is not a teammate's), the text."""
    low = {u.lower(): c for u, c in codes.items()}
    out = []
    for ln in chat_block.splitlines():
        m = _CHAT_LINE.match(ln.strip())
        if not m:
            continue
        who, text = m.group(1).strip(), m.group(2)
        code = "world" if who.upper() == "WORLD" else low.get(who.lower(), "other")
        out.append({"from": code, "text": text})
    return out


def actions_of(messages: list[dict]) -> list[dict]:
    """The agent's own actions from its history: tool, arguments, result (the tool message that answers it)."""
    res = {m.get("tool_call_id"): str(m.get("content") or "") for m in messages if m.get("role") == "tool"}
    out = []
    for m in messages:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            f = tc.get("function") or {}
            try:
                args = json.loads(f.get("arguments") or "{}")
            except ValueError:
                args = {}
            out.append({"tool": str(f.get("name")), "args": args if isinstance(args, dict) else {},
                        "result": res.get(tc.get("id"), "")[:RESULT_CHARS]})
    return out


def material(obs_text: str, last_result: str, chat_block: str) -> list[str]:
    """What a link's text must be a verbatim excerpt of."""
    return [x for x in (obs_text, last_result, chat_block) if x]


# ---------------------------------------------------------------------------------------------- checks of values

def check_on_complete(v: Any) -> tuple[str | None, str]:
    if v is None:
        return None, ""
    if not isinstance(v, str):
        return None, "type"
    if not v.strip():
        return None, "empty"
    if len(v) > COMPLETE_MAX_CHARS:
        return None, "too_long"
    return v, ""


def check_remind(v: Any) -> tuple[str | None, str]:
    if v is None:
        return None, ""
    if not isinstance(v, str):
        return None, "type"
    if not v.strip():
        return None, ""
    if len(v) > REMIND_MAX_CHARS:
        return None, "too_long"
    return v, ""


def check_links(v: Any, me: str, team: list[str], sources: list[str]) -> tuple[list[dict], str]:
    if v is None:
        return [], ""
    if not isinstance(v, list):
        return [], "type"
    if len(v) > LINKS_PER_CALL:
        return [], "too_many"
    out, total = [], 0
    for x in v:
        if not isinstance(x, dict) or set(x) - {"to", "text"} or not isinstance(x.get("to"), str) or not isinstance(x.get("text"), str):
            return [], "type"
        if x["to"] not in team or x["to"] == me:
            return [], "recipient"
        t = x["text"]
        if not t.strip():
            return [], "empty"
        if not any(t in s for s in sources):
            return [], "not_verbatim"
        n = CB.count([{"role": "user", "content": t}])
        if n > LINK_MAX_TOKENS:
            return [], "too_long"
        total += n
        out.append({"to": x["to"], "text": t, "tokens": n})
    if total > LINKS_MAX_TOKENS:
        return [], "too_long"
    return out, ""


# ---------------------------------------------------------------------------------------------- one run's functions

class AwPolicy:
    """One run's three functions in the sandboxed process; pi_0's values on any failure."""

    def __init__(self, sources: dict[str, str], run_dir: Path, *, sandboxed: bool = True):
        self.pi0 = pi0_sources()
        self.sources = {fn: sources.get(fn, self.pi0[fn]) for fn in FUNCTIONS}
        self.dir = Path(run_dir)
        self.is_pi0 = {fn: self.sources[fn] == self.pi0[fn] for fn in FUNCTIONS}
        self.calls = {fn: 0 for fn in FUNCTIONS}
        self.fallbacks: list[dict] = []
        self.hits: dict[str, dict[str, int]] = {fn: {} for fn in FUNCTIONS}
        self.samples = {fn: 0 for fn in FUNCTIONS}
        self.child = POLICY.Child(self.sources, self.dir / "aw_policy_proc", branches=True) if sandboxed else None
        self._local = None

    def close(self) -> None:
        if self.child is not None:
            self.child.stop()

    def _log(self, row: dict) -> None:
        with (self.dir / "aw_policy_log.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def _sample(self, fn: str, state: dict) -> None:
        """A call's state is kept when its turn is one of SAMPLE_TURNS (on_complete: every call), up to the limit."""
        if self.samples[fn] >= SAMPLE_LIMIT[fn] or (fn != "on_complete" and state.get("turn") not in SAMPLE_TURNS):
            return
        self.samples[fn] += 1
        with (self.dir / SAMPLES).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"fn": fn, "state": state}, ensure_ascii=False) + "\n")

    def _raw(self, fn: str, state: dict) -> Any:
        if self.child is None:                       # the positive control's unsandboxed path only
            if self._local is None:
                from survival import policy_child as CHILD

                self._local = CHILD.load(self.sources)
            return self._local[fn](state)
        value, _ = self.child.call(fn, {"state": state}, None, timeout=TIMEOUT)
        for m in self.child.hit:
            self.hits[fn][m] = self.hits[fn].get(m, 0) + 1
        return value

    def call(self, fn: str, state: dict, check: Any) -> Any:
        """``check(value) -> (accepted value, failure word)``."""
        self.calls[fn] += 1
        self._sample(fn, state)
        try:
            v = self._raw(fn, state)
        except POLICY.Failure as f:
            if self.child is not None:
                for m in self.child.hit:
                    self.hits[fn][m] = self.hits[fn].get(m, 0) + 1
            self.fallbacks.append({"fn": fn, "kind": f.kind})
            self._log({"fn": fn, "fallback": f.kind, "text": f.text[:200]})
            return PI0_VALUE[fn]
        except Exception as e:                        # the unsandboxed path
            self.fallbacks.append({"fn": fn, "kind": "exception"})
            self._log({"fn": fn, "fallback": "exception", "text": type(e).__name__})
            return PI0_VALUE[fn]
        out, why = check(v)
        if why:
            self.fallbacks.append({"fn": fn, "kind": why})
            self._log({"fn": fn, "fallback": why})
            return PI0_VALUE[fn]
        return out

    def branches(self) -> dict[str, dict[str, Any]]:
        """Per function that differs from pi_0's: every marked block and how many calls executed it."""
        from survival import policy_child as CHILD

        out = {}
        for fn in FUNCTIONS:
            if self.is_pi0[fn]:
                continue
            marks = (self.child.blocks.get(fn) if self.child is not None and self.child.blocks else None) or CHILD.marked(self.sources[fn])[1]
            out[fn] = {m: self.hits[fn].get(m, 0) for m in marks}
        return out

    def record(self) -> dict[str, Any]:
        kinds: dict[str, int] = {}
        for f in self.fallbacks:
            k = f"{f['fn']}:{f['kind']}"
            kinds[k] = kinds.get(k, 0) + 1
        return {"calls": dict(self.calls), "fallbacks": len(self.fallbacks), "fallback_kinds": kinds,
                "branches": self.branches(), "pi0": dict(self.is_pi0)}
