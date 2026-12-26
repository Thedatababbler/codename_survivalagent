"""AgentWorld: the run's relay on the driver side (user decision 2026-12-25; docs/AGENTWORLD.md section 5).

The agent-side runner (``aw_agentside``) makes every model call, every chat message and every early-stop check through
this relay, on a loopback port of the run's own (outside every port other confined processes may reach). The relay:

- keeps each agent's context: the upstream runner keeps its full history and sends it with every call; the relay
  appends what is new to the agent's own context, takes the system message (rebuilt by upstream every turn: the
  observation and the chat history) as it comes, and lets the group's management act on the rest;
- group ``none``: nothing is managed. A call that does not fit the window (32,768 tokens less the 2,048 reserved for
  the reply, as ContextBench; tool definitions counted) is not made: that agent stops (``over_window``), the others
  go on;
- group ``pi0``: ContextBench's pi_0 functions (``decide``, ``compact``, ``remind``, from ``configs/cb_skills_pi0``) on
  each agent's own context, through ``survival.cb_policy.Policy`` unchanged (its sandboxed function process, its
  checks, its fall-back); one Policy per agent. The system message and the task message are the two fixed messages;
  a reminder is a user message; a summary call is booked like any call. Over the window after ``decide``: one
  compaction of the program's own (pi_0's ``compact``), then, if still over, the agent stops;
- the cost: one hard limit for the whole team (every agent's calls and the summary calls), reserved before each call
  by the program's own count (input + the largest reply asked for) and settled with the real count; a call the limit
  does not hold is not made and that agent's turn is skipped. Each call is also recorded with the service's token
  counts;
- forwards the call to the model service under the service rule (``survival.service``: unavailable, connection
  error, timeout are tried again, up to 8 more times); the service's key stays here;
- routes chat: every message sent is recorded; the route decides who may read it (``broadcast``: every agent, as
  upstream). The chat history an agent reads is filtered to what the route lets it see;
- has the early-stop checks made on the sealed side (``survival.aw_score``) and answers only stop / go on;
- e12 (2026-12-26, docs/AGENTWORLD.md section 9), only when ``coord`` is given: the team's three functions of
  ``survival.aw_policy``. Before an agent's call, ``connect`` (verbatim excerpts of what this agent sees, to
  teammates: queued, delivered with the receiver's next call as a user message, recorded in ``links.jsonl``) and
  ``remind_turn`` (a user message for this call only); the links queued for this agent are added to this call. When
  an agent calls ``complete``, the agent side asks ``/complete``: ``on_complete`` decides whether it ends.
"""

from __future__ import annotations

import hmac
import gzip
import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from survival import cb as CB
from survival import cost as COST
from survival import service as SERVICE

WINDOW = 32768
RESERVE = 2048                      # the reply's share of the window, as ContextBench (configs/contextbench.yaml)
MAX_TOKENS = RESERVE                # what each executor call asks for at most (upstream's OpenAI agent asks for none)
CHAT_BLOCK = ("=== CHAT HISTORY ===", "=== END CHAT HISTORY ===")
WIRE_KEYS = ("role", "content", "tool_calls", "tool_call_id", "name")


def usable() -> int:
    return WINDOW - RESERVE


def text_tokens(text: str) -> int:
    return CB.count([{"role": "user", "content": text}]) if text else 0


class _Window:
    def __init__(self, tools_tokens: Callable[[], int]):
        self.window, self.retries, self._tools = usable(), 0, tools_tokens

    def count(self, messages: list[dict]) -> int:
        return CB.count([{k: m[k] for k in WIRE_KEYS if k in m} for m in messages]) + self._tools()

    def share(self, messages: list[dict]) -> float:
        return self.count(messages) / self.window

    def reset_prefix(self, lead: int) -> None:
        pass


class _Ledger:
    """What survival.cb_policy.Policy books on: compactions (no limit of their own here) and the summary calls'
    service counts. The cost of a summary call is booked by the relay's own ``complete``."""

    def __init__(self, sink: Callable[[dict], None]):
        self.compressions, self.current = 0, 0
        self.limits = SimpleNamespace(compressions=10 ** 9)
        self._sink = sink

    def use_compression(self) -> bool:
        self.compressions += 1
        return True

    def charge(self, prompt_tokens: int, completion_tokens: int = 0, *, quota_id: str | None = None, what: str = "call") -> None:
        self._sink({"event": "policy_charge", "what": what, "prompt_tokens": int(prompt_tokens), "completion_tokens": int(completion_tokens)})

    def note(self, *a: Any, **k: Any) -> None:
        pass


class AgentContext:
    """One agent's context as the model sees it, and what survival.cb_policy.Policy reads of an agent."""

    def __init__(self, name: str, relay: "Relay"):
        self.name, self.relay = name, relay
        self.messages: list[dict] = []
        self.seen = 0                                   # how many of the runner's history messages are taken in
        self.n_calls = 0
        self.compactions = 0
        self.events: list[dict] = []
        self.quota_id = None
        self.planner = SimpleNamespace(ticks=0, fired=[])
        self.tools_json = "[]"
        self._tools_tok = 0
        self.window = _Window(lambda: self._tools_tok)
        self.ledger = _Ledger(lambda row: relay.log("policy", {"agent": name, **row}))
        self.trace: list[dict] = []
        self.source = SimpleNamespace(n_delivered=0)
        self.stopped: str | None = None
        self.policy: Any = None

    def set_tools(self, tools: list) -> None:
        j = json.dumps(tools, sort_keys=True)
        if j != self.tools_json:
            self.tools_json, self._tools_tok = j, text_tokens(j)

    def take(self, raw: list[dict]) -> None:
        """The runner's full history: the new messages are appended, the system message is replaced."""
        if not raw or raw[0].get("role") != "system":
            raise ValueError("the history does not start with the system message")
        if not self.messages:
            self.messages = [dict(m) for m in raw]
        else:
            if len(raw) < self.seen:
                raise ValueError("the runner's history got shorter")
            self.messages[0] = dict(raw[0])
            self.messages.extend(dict(m) for m in raw[self.seen:])
        self.seen = len(raw)
        self.source.n_delivered = self.n_calls

    def state(self) -> dict[str, Any]:
        share = self.relay.cost_share()
        return {"context": self.window.share(self.messages), "round_tokens": share, "stage_tokens": share,
                "compressions": self.ledger.compressions}

    def step_cost(self) -> float:
        pi, po = self.relay.prices.of(self.relay.model)
        return float(COST.shown(self.window.count(self.messages) * pi + MAX_TOKENS * po))

    def before_rewrite(self, kind: str) -> None:
        pass


class Relay:
    def __init__(self, *, run: str, record_dir: Path, token: str, model: str, prices: COST.Prices, cost_limit: float,
                 group: str, base_url: str, api_key: str, check: Callable[[dict], bool], route: str = "broadcast",
                 skills: Any = None, instruction: str = "", summary_prompt: str = "", send: Callable[[dict], dict] | None = None,
                 coord: dict[str, Any] | None = None):
        """``coord`` (e12): {"sources": {fn: code}, "codes": {user name: A1..}, "objective": text, "max_actions": n,
        "sandboxed": bool (default True)}."""
        if group not in ("none", "pi0"):
            raise ValueError(f"unknown group {group!r}")
        if group == "pi0" and skills is None:
            raise ValueError("group pi0 needs the pi_0 skill set")
        if not cost_limit > 0:
            raise ValueError("a run needs a cost limit (a number; a large one where the run is not to be limited)")
        self.run, self.dir, self.token, self.model, self.prices = run, Path(record_dir), token, model, prices
        self.group, self.route, self.skills, self.instruction, self.summary_prompt = group, route, skills, instruction, summary_prompt
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._key = api_key
        self._check = check
        self._send = send or self._http
        from survival.lh.budget import Budget

        self.budget = Budget("run", COST.units(cost_limit, "cost_limit"))
        self.book = COST.Book(prices)
        self.lock = threading.RLock()
        self.agents: dict[str, AgentContext] = {}
        self._tools_seen: dict[str, str] = {}
        self.counts = {"calls": 0, "over_window": 0, "skipped": 0, "lost_calls": 0, "multi_tool_calls": 0, "chats": 0,
                       "chat_views": 0, "checks": 0, "stops": 0, "summary_calls": 0, "overruns": 0}
        self.server: ThreadingHTTPServer | None = None
        self.dir.mkdir(parents=True, exist_ok=True)
        self.coord = coord
        self.inbox: dict[str, list[dict]] = {}
        self.intercepts: dict[str, int] = {}
        self.completes: dict[str, int] = {}
        self.link_rows: list[dict] = []
        self.aw_policy = None
        if coord is not None:
            if group != "pi0":
                raise ValueError("the team's functions run with pi_0's context management only")
            from survival import aw_policy as AWP

            self.aw_policy = AWP.AwPolicy(dict(coord["sources"]), self.dir, sandboxed=bool(coord.get("sandboxed", True)))
            self.codes = {str(u): str(c) for u, c in coord["codes"].items()}
            self.counts.update({"links": 0, "link_tokens": 0, "links_delivered": 0, "reminders": 0, "reminder_tokens": 0,
                                "completes": 0, "complete_intercepted": 0})

    def _service(self, role: str, request: dict) -> dict:
        """``survival.service.call``'s rule (same errors, same waits), with this run's own record of the failed tries:
        several runs' relays share one process, and the service module's record path is one per process."""
        waits = SERVICE.WAITS
        for i in range(len(waits) + 1):
            try:
                return self._send(request)
            except Exception as e:
                if not SERVICE.transient(e):
                    raise
                last = i == len(waits)
                self.log("service_retries", {"role": role, "error": type(e).__name__,
                                             "status": getattr(e, "status_code", None) or getattr(e, "code", None),
                                             "attempt": i + 1, "gave_up": last})
                if last:
                    raise
                time.sleep(waits[i])
        raise AssertionError("unreachable")

    # ------------------------------------------------------------------ records

    def log(self, kind: str, row: dict) -> None:
        with (self.dir / f"{kind}.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"t": round(time.time(), 3), **row}, default=str) + "\n")

    def cost_share(self) -> float:
        return float(self.budget.share_used())

    # ------------------------------------------------------------------ the model service

    def _http(self, request: dict) -> dict:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(self.url, data=json.dumps(request).encode("utf-8"), method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + self._key})
        with opener.open(req, timeout=600) as r:
            return json.loads(r.read().decode("utf-8"))

    def complete(self, msgs: list[dict], **kw: Any) -> tuple[str, int, int]:
        """A summary call (survival.cb_run.make_summarizer's ``complete``): no tools; reserved and booked like any call."""
        n_in = CB.count(msgs)
        pi, po = self.prices.of(self.model)
        mt = int(kw.get("max_tokens") or int(0.25 * usable()))
        held = n_in * pi + mt * po
        if not self.budget.reserve(held):
            from survival import cb_policy as POLICY

            raise POLICY.Failure("cost_limit", "the run's cost limit does not hold this summary call")
        try:
            resp = self._service("summary", {"model": self.model, "messages": msgs, "max_tokens": mt})
        except BaseException:
            self.budget.settle(held, n_in * pi)
            raise
        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        text = str(msg.get("content") or "")
        n_out = text_tokens(text)
        actual = n_in * pi + n_out * po
        if actual > held:
            self.counts["overruns"] += 1
        self.budget.settle(held, actual, over=True)
        self.book.add("summary", self.model, n_in, n_out)
        u = resp.get("usage") or {}
        self.counts["summary_calls"] += 1
        self.log("calls", {"kind": "summary", "n_in": n_in, "n_out": n_out, "units": actual,
                           "server_in": u.get("prompt_tokens"), "server_out": u.get("completion_tokens"), "usage": u})
        return text, int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)

    # ------------------------------------------------------------------ one agent call

    def _context(self, name: str) -> AgentContext:
        if name not in self.agents:
            ctx = AgentContext(name, self)
            if self.group == "pi0":
                from survival import cb_policy as POLICY
                from survival.cb_run import make_summarizer

                d = self.dir / "policy" / name
                d.mkdir(parents=True, exist_ok=True)
                kept: list[dict] = []
                summ = make_summarizer(self.complete, self.instruction, self.summary_prompt, d / "summaries.jsonl", {}, kept)
                ctx.policy = POLICY.Policy(self.skills, instruction=self.instruction, run_dir=d, summarizer=summ, kept=kept,
                                           figures=lambda a: self._figures(a))
                ctx.policy.constrained = True
            self.agents[name] = ctx
        return self.agents[name]

    def _figures(self, a: AgentContext) -> dict[str, Any]:
        out = {"prices": self.prices.public([self.model]), "cost_used": COST.shown(self.book.units()),
               "cost_left": COST.shown(max(0, self.budget.left())), "step_cost": a.step_cost(), "models": {"executor": self.model, "summary": self.model}}
        for k in ("cost_used", "cost_left", "step_cost"):
            if not isinstance(out[k], (int, float)) or isinstance(out[k], bool):
                raise RuntimeError(f"a cost reading of the functions' state is not a number: {k}")
        return out

    def _manage(self, ctx: AgentContext) -> None:
        pol = ctx.policy
        pol.summary_refused_now = False
        for act in pol.decide(ctx):
            if act.kind == "handoff":
                continue                                # not part of these runs (pi_0 never asks for it)
            if act.kind == "compact" and not pol.compact(ctx, why=act.action):
                continue
            text = pol.remind(ctx, act)
            if text is None:
                continue
            ctx.messages.append({"role": "user", "content": text})
            ctx.events.append({"event": "planner", "call": ctx.n_calls, "skill": act.skill, "action": act.action})
            self.log("events", {"agent": ctx.name, "event": "reminder", "call": ctx.n_calls, "action": act.action})

    def call(self, name: str, raw: list[dict], tools: list) -> dict:
        with self.lock:
            ctx = self._context(name)
            if ctx.stopped:
                return {"aw": "over_window"}
            ctx.set_tools(tools)
            ctx.take(raw)
            before = ctx.compactions
            if ctx.policy is not None:
                self._manage(ctx)
            extra = self._coord_turn(ctx) if self.aw_policy is not None else []
            n_in = ctx.window.count(ctx.messages + extra)
            forced = False
            if n_in > usable() and ctx.policy is not None:
                forced = ctx.policy.compact(ctx, why="forced: over the window", program=True)
                n_in = ctx.window.count(ctx.messages)
            if ctx.compactions > before:
                self.log("events", {"agent": name, "event": "compaction", "call": ctx.n_calls, "forced": forced,
                                    "after_tokens": n_in})
            if n_in > usable():
                ctx.stopped = "over_window"
                self.counts["over_window"] += 1
                self.log("calls", {"kind": "over_window", "agent": name, "call": ctx.n_calls, "n_in": n_in, "window": usable(), "extra": len(extra)})
                return {"aw": "over_window"}
            pi, po = self.prices.of(self.model)
            held = n_in * pi + MAX_TOKENS * po
            if not self.budget.reserve(held):
                self.counts["skipped"] += 1
                self.log("calls", {"kind": "skipped", "agent": name, "call": ctx.n_calls, "n_in": n_in, "held": held,
                                   "left": self.budget.left()})
                return {"aw": "skip"}
            wire = [{k: m[k] for k in WIRE_KEYS if k in m} for m in ctx.messages + extra]
            req = {"model": self.model, "messages": wire, "tools": tools, "tool_choice": "required",
                   "parallel_tool_calls": False, "max_tokens": MAX_TOKENS}
            self._save_input(name, ctx.n_calls + 1, wire, tools)
            t0 = time.time()
            try:
                resp = self._service("executor", req)
            except Exception as e:
                self.budget.settle(held, n_in * pi)
                self.counts["lost_calls"] += 1
                self.log("calls", {"kind": "lost", "agent": name, "call": ctx.n_calls, "n_in": n_in,
                                   "error": f"{type(e).__name__}: {str(e)[:300]}"})
                return {"aw": "error", "detail": f"{type(e).__name__}"}
            msg = (resp.get("choices") or [{}])[0].get("message") or {}
            content = str(msg.get("content") or "")
            tcs = msg.get("tool_calls") or []
            fn = [{"name": (t.get("function") or {}).get("name"), "arguments": (t.get("function") or {}).get("arguments")} for t in tcs]
            n_out = text_tokens(content) + (text_tokens(json.dumps(fn)) if fn else 0)
            actual = n_in * pi + n_out * po
            if actual > held:
                self.counts["overruns"] += 1
            self.budget.settle(held, actual, over=True)
            self.book.add("executor", self.model, n_in, n_out)
            u = resp.get("usage") or {}
            chat_in = 0
            sysmsg = str(ctx.messages[0].get("content") or "")
            if CHAT_BLOCK[0] in sysmsg:
                a = sysmsg.index(CHAT_BLOCK[0])
                b = sysmsg.find(CHAT_BLOCK[1], a)
                chat_in = text_tokens(sysmsg[a:b + len(CHAT_BLOCK[1])] if b >= 0 else sysmsg[a:])
            if len(tcs) > 1:
                self.counts["multi_tool_calls"] += 1
            ctx.n_calls += 1
            ctx.trace.append({"context": n_in / usable()})
            self.counts["calls"] += 1
            self.log("calls", {"kind": "executor", "agent": name, "call": ctx.n_calls, "n_in": n_in, "n_out": n_out,
                               "units": actual, "tool": fn[0]["name"] if fn else None, "tool_calls": len(tcs),
                               "context": round(n_in / usable(), 4), "chat_block_in": chat_in, "messages": len(wire),
                               "server_in": u.get("prompt_tokens"), "server_out": u.get("completion_tokens"), "usage": u,
                               "finish": (resp.get("choices") or [{}])[0].get("finish_reason"), "seconds": round(time.time() - t0, 2),
                               "extra_messages": len(extra), "extra_tokens": CB.count(extra) if extra else 0})
            for m in extra:
                for row in m.get("_links", []):
                    row["delivered_call"] = ctx.n_calls
                    self.counts["links_delivered"] += 1
                    self.log("links", {**row, "event": "delivered"})
            return {"response": resp}

    def _save_input(self, name: str, call: int, wire: list[dict], tools: list) -> None:
        """The full input this call sends (system prompt with the radius-64 observation, chat block, history), as the
        model service receives it; the tool list once per agent and whenever it changes (user decision 2026-12-26)."""
        sha = hashlib.sha256(json.dumps(tools, sort_keys=True).encode()).hexdigest()[:16]
        row: dict[str, Any] = {"agent": name, "call": call, "tools_sha": sha, "messages": wire}
        if self._tools_seen.get(name) != sha:
            self._tools_seen[name] = sha
            row["tools"] = tools
        with gzip.open(self.dir / "inputs.jsonl.gz", "at", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------ e12: the team's functions

    def _state(self, ctx: AgentContext, observation_text: str | None = None) -> tuple[dict, list[str]]:
        from survival import aw_policy as AWP

        system = str(ctx.messages[0].get("content") or "") if ctx.messages else ""
        obs_text, obs, chat = AWP.split_system(system)
        if observation_text is not None:
            obs_text, obs = observation_text, AWP.parse_observation(observation_text)
        items, worn = AWP.inventory_of(obs)
        acts = AWP.actions_of(ctx.messages)
        me = self.codes.get(ctx.name, "other")
        team = sorted(set(self.codes.values()))
        state = {"me": me, "team": team, "objective": str(self.coord.get("objective", "")),
                 "observation": obs if isinstance(obs, dict) else {}, "inventory": items, "equipped": worn,
                 "chats": AWP.chats_of(chat, self.codes), "actions": acts[-AWP.ACTIONS_SHOWN:], "actions_total": len(acts),
                 "turn": ctx.n_calls + 1, "max_actions": int(self.coord.get("max_actions") or 0),
                 "cost_share": round(self.cost_share(), 4), "completes": self.completes.get(ctx.name, 0),
                 "completes_stopped": self.intercepts.get(ctx.name, 0)}
        last = acts[-1]["result"] if acts else ""
        full_last = ""
        for m in reversed(ctx.messages):
            if m.get("role") == "tool":
                full_last = str(m.get("content") or "")
                break
        shown = json.dumps(obs, indent=2) if isinstance(obs, dict) else ""
        return state, [x for x in (*AWP.material(obs_text, full_last or last, chat), shown) if x]

    def _coord_turn(self, ctx: AgentContext) -> list[dict]:
        """Before ``ctx``'s call: its links out (queued for the receivers), its links in, its reminder."""
        from survival import aw_policy as AWP

        state, sources = self._state(ctx)
        me, team = state["me"], state["team"]
        links = self.aw_policy.call("connect", state, lambda v: AWP.check_links(v, me, team, sources))
        by_code = {c: u for u, c in self.codes.items()}
        for x in links:
            to = by_code.get(x["to"])
            if to is None:
                continue
            row = {"from": me, "to": x["to"], "tokens": x["tokens"], "made_call": ctx.n_calls + 1}
            self.inbox.setdefault(to, []).append({**row, "text": x["text"]})
            self.counts["links"] += 1
            self.counts["link_tokens"] += x["tokens"]
            self.link_rows.append(row)
            self.log("links", {**row, "event": "made"})
        extra: list[dict] = []
        for x in self.inbox.pop(ctx.name, []):
            msg = AWP.LINK_HEAD.format(code=x["from"]) + "\n" + x["text"]
            extra.append({"role": "user", "content": msg,
                          "_links": [{"from": x["from"], "to": x["to"], "tokens": CB.count([{"role": "user", "content": msg}]),
                                      "made_call": x["made_call"]}]})
        note = self.aw_policy.call("remind_turn", state, AWP.check_remind)
        if note:
            extra.append({"role": "user", "content": note})
            self.counts["reminders"] += 1
            self.counts["reminder_tokens"] += text_tokens(note)
            self.log("events", {"agent": ctx.name, "event": "remind_turn", "call": ctx.n_calls + 1, "tokens": text_tokens(note)})
        return extra

    def on_complete(self, name: str, claim: str, observation: str) -> dict:
        from survival import aw_policy as AWP

        with self.lock:
            ctx = self._context(name)
            self.completes[name] = self.completes.get(name, 0) + 1
            self.counts["completes"] += 1
            if self.aw_policy is None or self.intercepts.get(name, 0) >= AWP.MAX_INTERCEPTS:
                self.log("events", {"agent": name, "event": "complete_allowed", "call": ctx.n_calls, "asked": False})
                return {"block": False}
            state, _ = self._state(ctx, observation_text=observation)
            state["claim"] = str(claim)[:2000]
            state["completes"] = self.completes[name]
            v = self.aw_policy.call("on_complete", state, AWP.check_on_complete)
            if v is None:
                self.log("events", {"agent": name, "event": "complete_allowed", "call": ctx.n_calls, "asked": True})
                return {"block": False}
            self.intercepts[name] = self.intercepts.get(name, 0) + 1
            self.counts["complete_intercepted"] += 1
            text = AWP.CHECK_MARK + "\n" + v
            self.log("events", {"agent": name, "event": "complete_intercepted", "call": ctx.n_calls, "tokens": text_tokens(text)})
            return {"block": True, "text": text}

    def note(self, name: str, event: str, text: str) -> dict:
        with self.lock:
            self.counts[event] = self.counts.get(event, 0) + 1
            self.log("events", {"agent": name, "event": event, "call": self._context(name).n_calls, "text": text})
        return {"ok": True}

    # ------------------------------------------------------------------ chat, checks

    def chat_post(self, name: str, message: str, is_global: bool) -> dict:
        with self.lock:
            self.counts["chats"] += 1
            recipients = sorted(self.agents) if self.route == "broadcast" else []
            self.log("chats", {"agent": name, "global": is_global, "tokens": text_tokens(message), "chars": len(message),
                               "route": self.route, "recipients": recipients})
            return {"deliver": self.route == "broadcast"}

    def chat_view(self, name: str, messages: list) -> dict:
        with self.lock:
            self.counts["chat_views"] += 1
            return {"messages": messages if self.route == "broadcast" else []}

    def early_check(self, trajectory: dict) -> dict:
        with self.lock:
            self.counts["checks"] += 1
            stop = bool(self._check(trajectory))
            self.counts["stops"] += int(stop)
            self.log("checks", {"rounds": len(trajectory.get("rounds") or []), "stop": stop})
            return {"stop": stop}

    # ------------------------------------------------------------------ the HTTP side

    def serve(self, port: int) -> None:
        relay = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def do_POST(self) -> None:
                auth = self.headers.get("Authorization", "")
                if not hmac.compare_digest(auth, "Bearer " + relay.token):
                    self.send_response(401)
                    self.end_headers()
                    return
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                    if self.path == "/v1/call":
                        out = relay.call(str(body["agent"]), list(body["messages"]), list(body.get("tools") or []))
                    elif self.path == "/chat/post":
                        out = relay.chat_post(str(body["agent"]), str(body.get("message", "")), bool(body.get("global")))
                    elif self.path == "/chat/view":
                        out = relay.chat_view(str(body["agent"]), list(body.get("messages") or []))
                    elif self.path == "/note":
                        out = relay.note(str(body["agent"]), str(body.get("event", ""))[:64], str(body.get("text", ""))[:4000])
                    elif self.path == "/complete":
                        out = relay.on_complete(str(body["agent"]), str(body.get("claim", ""))[:4000], str(body.get("observation", "")))
                    elif self.path == "/check":
                        out = relay.early_check(dict(body.get("trajectory") or {}))
                    else:
                        self.send_response(404)
                        self.end_headers()
                        return
                    data, code = json.dumps(out).encode("utf-8"), 200
                except Exception as e:                  # recorded; the runner sees a server error
                    relay.log("errors", {"path": self.path, "error": f"{type(e).__name__}: {str(e)[:500]}"})
                    data, code = json.dumps({"error": type(e).__name__}).encode(), 500
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", int(port)), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
        for ctx in self.agents.values():
            if ctx.policy is not None:
                ctx.policy.close()
        if self.aw_policy is not None:
            for to, xs in self.inbox.items():
                for x in xs:
                    self.log("links", {"from": x["from"], "to": x["to"], "tokens": x["tokens"], "made_call": x["made_call"], "event": "never_delivered"})
            self.aw_policy.close()

    def record(self) -> dict[str, Any]:
        per_agent = {n: {"calls": c.n_calls, "compactions": c.compactions, "stopped": c.stopped,
                         "fallbacks": len(c.policy.fallbacks) if c.policy is not None else 0} for n, c in self.agents.items()}
        out = {"counts": dict(self.counts), "agents": per_agent, "cost_units": self.book.units(),
               "cost": COST.shown(self.book.units()), "book": self.book.record()}
        if self.aw_policy is not None:
            out["team_functions"] = {**self.aw_policy.record(), "intercepts": dict(self.intercepts), "completes": dict(self.completes)}
        return out
