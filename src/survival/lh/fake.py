"""Scripted models for the positive controls of the local stack: no model, no quota.

They speak the same interface as a real backend (a request in, a reply's text out) and are used two ways: as
in-process transports of ``survival.lh.backends.Client``, and behind ``scripts/lh_fake_server.py`` (an
OpenAI-compatible HTTP server on a loopback port) to exercise the real HTTP path, retries included.

The executor script works only on the made-up fixture (``tests/fixtures/bcp_mini``): it looks for the sentences the
fixture's documents are made of, searches, opens, and answers. It reads nothing but the request it is sent.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

CODE = r"code word of the (\w+) observatory is (\w+)"
TWIN = r"The (\w+) observatory is twinned with the (\w+) observatory"
Q_ONE = re.compile(r"What is the code word of the (\w+) observatory\?")
Q_TWO = re.compile(r"What is the code word of the observatory that the (\w+) observatory is twinned with\?")
DOC = re.compile(r"\[doc (\w+)\]")


def _open_question(request: dict[str, Any]) -> str:
    """The question to work on: the task message's open question (executor), or the last one a brief names."""
    task = str(request["messages"][1]["content"]) if len(request["messages"]) > 1 else ""
    hits = [m.group(0) for m in re.finditer(Q_ONE.pattern + "|" + Q_TWO.pattern, task)]
    return hits[-1] if hits else ""


def executor(request: dict[str, Any]) -> str:
    """One action per reply, decided from what is in the context now."""
    ms = request["messages"]
    q = _open_question(request)
    seen = "\n".join(str(m["content"]) for m in ms[2:] if m["role"] != "assistant") + "\n" + (str(ms[1]["content"]) if len(ms) > 1 else "")
    said = [str(m["content"]) for m in ms if m["role"] == "assistant"]
    asked = {re.sub(r"\s+", " ", c.strip().splitlines()[-1]) for c in said if c.strip()}

    def go(action: str) -> str | None:
        return None if action in asked else action

    def find(target: str, words: str) -> str:
        opened = {a.split()[1] for a in asked if a.startswith("open ")}
        a = go(f"search {words}")
        if a:
            return f"I need the {target}.\n{a}"
        for d in DOC.findall(seen):
            if d not in opened:
                return f"Reading {d}.\nopen {d}"
        return "FINAL ANSWER: unknown"

    two = Q_TWO.search(q)
    if two:
        name = two.group(1)
        m = re.search(rf"The {name} observatory is twinned with the (\w+) observatory", seen)
        if not m:
            return find(f"twin of {name}", f"{name} observatory twinned")
        target = m.group(1)
    else:
        one = Q_ONE.search(q)
        if not one:
            return "FINAL ANSWER: unknown"
        target = one.group(1)
    m = re.search(rf"code word of the {target} observatory is (\w+)", seen)
    if m:
        return f"FINAL ANSWER: The code word of the {target} observatory is {m.group(1)}."
    return find(f"code word of {target}", f"code word {target} observatory")


def subagent(request: dict[str, Any]) -> str:
    """As the executor; when the program says it is at a limit it reports what it has at once."""
    if str(request["messages"][-1]["content"]).startswith("[limit]"):
        return "FINAL ANSWER: " + summary(request)
    return executor(request)


def summary(request: dict[str, Any]) -> str:
    """Keeps the lines that carry the fixture's facts and the open question; drops the rest."""
    text = "\n".join(str(m["content"]) for m in request["messages"] if m["role"] == "user")
    keep: list[str] = []
    for m in re.finditer(Q_ONE.pattern + "|" + Q_TWO.pattern, text):
        keep.append("Open request: " + m.group(0))
    for pat in (TWIN, CODE):
        for m in re.finditer(pat, text):
            s = m.group(0) if pat == TWIN else "The " + m.group(0)
            keep.append(s + ".")
    keep = list(dict.fromkeys(keep[-1:] + keep)) if keep else []
    return "\n".join(keep) or "Nothing was established so far."


def judge(request: dict[str, Any]) -> str:
    text = str(request["messages"][-1]["content"])
    resp = re.search(r"Response: (.*)", text)
    gold = re.search(r"Correct answer: (.*)", text)
    ok = bool(resp and gold and gold.group(1).strip().lower() in resp.group(1).lower())
    return "reasoning: compared the response with the correct answer.\ncorrect: " + ("yes" if ok else "no")


MODELS: dict[str, Callable[[dict[str, Any]], str]] = {"fake-executor": executor, "fake-subagent": subagent,
                                                      "fake-summary": summary, "fake-judge": judge}


class Plan:
    """Failures to inject: ``fail[k] = n`` makes the k-th request (counted from 1 over all roles) fail ``n`` times
    before it is answered (``n`` large: it never is)."""

    def __init__(self, fail: dict[int, int] | None = None):
        self.fail = dict(fail or {})
        self.request = 0
        self.attempt = 0
        self.log: list[dict[str, Any]] = []

    def next(self, request: dict[str, Any]) -> bool:
        """True when this attempt is to fail."""
        if self.attempt == 0:
            self.request += 1
        if self.attempt < self.fail.get(self.request, 0):
            self.attempt += 1
            return True
        self.attempt = 0
        self.log.append({"request": self.request, "model": request.get("model"), "max_tokens": request.get("max_tokens"),
                         "n_messages": len(request.get("messages") or [])})
        return False


def transports(plan: Plan | None = None, replace: dict[str, Callable[[dict[str, Any]], str]] | None = None) -> dict[str, Any]:
    """{role: transport} for ``Client(transports=...)``."""
    plan = plan or Plan()
    fns = {"executor": executor, "subagent": subagent, "summary": summary, "judge": judge, **(replace or {})}

    def make(fn: Callable[[dict[str, Any]], str]) -> Callable[[dict[str, Any]], str]:
        def send(request: dict[str, Any]) -> str:
            if plan.next(request):
                raise OSError("injected failure")
            return fn(request)
        return send
    return {role: make(fn) for role, fn in fns.items()}
