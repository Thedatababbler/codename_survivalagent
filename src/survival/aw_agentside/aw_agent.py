"""AgentWorld, the agent side of the harness (user decision 2026-12-25; docs/AGENTWORLD.md section 5).

This file is copied, with the upstream runner, into ``runtime/agentworld/runner`` and runs inside the run's sandbox as
the agent user. It is the upstream "custom agent" adapter (``provider: custom`` / ``llm.agent_class``): the upstream
OpenAI-compatible agent with two methods replaced, nothing else of the upstream code changed.

1. ``_make_api_call``: the request goes to this run's relay on the driver side, once. The relay counts, applies the
   group's context management, checks the window and the cost limit, and forwards to the model service with the
   service rule's retries. The service's key never enters the sandbox. The relay answers with the model's response, or
   says that this agent stops (the next call would not fit the window) or that this turn is skipped (the cost limit).
2. ``KaetramGameTools._make_request`` for the chat endpoint only: a message an agent sends is first given to the
   relay's router (which records it and decides whether it is delivered); the chat history an agent reads is filtered
   by the router to what this agent may see. With the broadcast route (pi_0's and "no management"'s) the router keeps
   everything: the same as upstream. Every other endpoint goes to the game server unchanged.
3. ``_execute_tool_call``, only with ``verify_complete`` set (group "pi_0 + verify before complete", user decision
   2026-12-26, docs/AGENTWORLD.md section 8): the first ``complete`` an agent calls is not carried out. The tool result
   is instead this agent's own inventory, read from its own observation (the same call that builds its system
   prompt), and the task's objective text as the task file states it; the agent is asked to confirm. Its next
   ``complete`` is carried out as upstream. Once per agent. Nothing from a checker or from another agent goes in.
4. ``_execute_tool_call`` with ``policy_complete`` set (e12, 2026-12-26, docs/AGENTWORLD.md section 9): every
   ``complete`` first goes to the relay (``/complete``) with the agent's claim and its own fresh observation; the
   relay's ``on_complete`` function answers whether it ends. When it does not, the relay's text (which begins with
   ``[COMPLETION CHECK]``) is the tool's result.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import requests

from config import AGENTWORLD_API_ENDPOINTS
from game_tools import KaetramGameTools
from openai_agent import OpenAIAgent

RELAY = os.environ.get("AW_RELAY", "")
_TOKEN = os.environ.get("AW_RELAY_TOKEN", "")
_session = requests.Session()
_session.trust_env = False            # never through a proxy variable: the relay is on this machine


CHECK_MARK = "[COMPLETION CHECK]"


def check_text(objective: str, observation: str) -> str:
    """The text returned for an intercepted first ``complete``: the objective as written and this agent's own
    inventory from its own observation. Facts only."""
    inv = "unavailable (the observation could not be read)"
    try:
        _, _, payload = observation.partition(": ")
        data = json.loads(payload)
        items = (data.get("inventory") or {}).get("items") or []
        equipped = (data.get("inventory") or {}).get("equipped") or []
        held = ", ".join(f"{i.get('key')} x{i.get('count', 1)}" for i in items) or "(empty)"
        worn = ", ".join(str(e.get("key") or e.get("name") or e) for e in equipped if isinstance(e, dict)) or "(none)"
        inv = f"items: {held}; equipped: {worn}"
    except Exception:
        pass
    return (f"{CHECK_MARK} Your complete call has not ended your part yet. Confirm whether the task is done.\n"
            f"Task objective: {objective}\n"
            f"Your own inventory now: {inv}\n"
            "Call complete again to end your part, or keep acting.")


class AgentStop(Exception):
    """The relay will not make this agent's call: it does not fit the window. The upstream turn handler catches it and
    marks the agent failed with this message; the other agents go on."""


class TurnSkipped(BaseException):
    """The run's cost limit does not hold this call: the turn is skipped (a BaseException, so that the upstream turn
    handler, which catches Exception, does not mark the agent failed). ``aw_runner`` handles it."""


def relay(path: str, body: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    if not RELAY or not _TOKEN:
        raise RuntimeError("AW_RELAY / AW_RELAY_TOKEN are not set: this adapter runs only under the survival driver")
    r = _session.post(RELAY + path, json=body, headers={"Authorization": "Bearer " + _TOKEN}, timeout=timeout)
    r.raise_for_status()
    return r.json()


class RoutedGameTools(KaetramGameTools):
    agent_name: str = ""

    def _make_request(self, method: str, endpoint: str, data: Optional[Dict] = None, params: Optional[Dict] = None) -> Dict[str, Any]:
        if endpoint != AGENTWORLD_API_ENDPOINTS["chat"]:
            return super()._make_request(method, endpoint, data, params)
        if method == "POST":
            d = relay("/chat/post", {"agent": self.agent_name, "message": str((data or {}).get("message", "")),
                                     "global": bool((data or {}).get("global", False))}, 60)
            if not d.get("deliver", True):
                # not delivered to anyone: the sender is told what the server would have told it
                return {"status": "success", "message": "Message sent successfully"}
            return super()._make_request(method, endpoint, data, params)
        res = super()._make_request(method, endpoint, data, params)
        if isinstance(res, dict) and res.get("status") == "success":
            d = relay("/chat/view", {"agent": self.agent_name, "messages": res.get("messages", [])}, 60)
            res = {**res, "messages": d["messages"]}
        return res


class SurvivalAgent(OpenAIAgent):
    def __init__(self, *, api_key, model, username, password, base_url, dump_prompts, llm_params):
        super().__init__(api_key=api_key, model=model, username=username, password=password, base_url=base_url,
                         dump_prompts=dump_prompts, llm_params=llm_params)
        tools = RoutedGameTools(base_url=base_url, debug_prints=False)
        tools.agent_name = str(username)
        self.game_tools = tools
        self.relay_agent = str(username)
        self.verify_complete = False      # set by aw_runner for the group "pi_0 + verify before complete"
        self.objective_text = ""
        self.complete_checked = False
        self.policy_complete = False      # e12: set by aw_runner (--policy-complete)

    def _execute_tool_call(self, tool_call: Dict[str, Any]) -> str:
        if self.policy_complete and tool_call.get("name") == "complete":
            args = tool_call.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            claim = str((args or {}).get("response", "")) if isinstance(args, dict) else ""
            obs = self.game_tools.observe_environment({"radius": 64})
            d = relay("/complete", {"agent": self.relay_agent, "claim": claim, "observation": str(obs)}, 120)
            if d.get("block"):
                return str(d.get("text") or CHECK_MARK)
            return super()._execute_tool_call(tool_call)
        if self.verify_complete and not self.complete_checked and tool_call.get("name") == "complete":
            self.complete_checked = True
            text = check_text(self.objective_text, self.game_tools.observe_environment({"radius": 64}))
            relay("/note", {"agent": self.relay_agent, "event": "complete_intercepted", "text": text}, 60)
            return text
        return super()._execute_tool_call(tool_call)

    def _make_api_call(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        d = relay("/v1/call", {"agent": self.relay_agent, "messages": messages, "tools": self.tools}, 7200)
        kind = d.get("aw")
        if kind == "over_window":
            raise AgentStop("over_window: the next call does not fit the context window")
        if kind == "skip":
            raise TurnSkipped("cost limit: the run's cost limit does not hold this call")
        if kind == "error":
            return {"error": str(d.get("detail", "the model call failed"))}
        return d["response"]
