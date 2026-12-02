"""Model backends and the one way a model is called (docs/survival_local_handoff.md 2.1; decisions 4-6 of 2026-12-02).

Two kinds of backend, both spoken to over the OpenAI-compatible chat interface with the standard library only:

    proxy   the address and the key are in environment variables named by the site configuration
    vllm    a local server: loopback addresses only, no key, no header that could carry one

Each role (executor, subagent, summary, judge) names a backend, a model, a tokenizer and its sampling settings.
``Client.call`` is the only place a request is made:

1. the input is counted with the role's own counter;
2. input + the largest output are reserved on the caller's budget; when that is refused the output cap is lowered to
   what is left, and when even ``min_output`` does not fit the call is not made (``OutOfBudget``);
3. the request is tried a limited number of times with a back-off; a call that still fails raises ``UpstreamError``
   and books nothing;
4. the reply is counted with the same counter; a reply longer than the granted output is cut to it (so that what is
   booked never exceeds what was reserved);
5. one line per call goes to the ledger: role, backend, model, sampling, input and output tokens, attempts.
"""

from __future__ import annotations

import ipaddress
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from orchestra import site as SITE
from survival.lh import tokens as TOK
from survival.lh.budget import Budget

ROLES = ("executor", "subagent", "summary", "judge")
Transport = Callable[[dict[str, Any]], str]     # one attempt: the request -> the reply's text; raises on failure


class BackendError(RuntimeError):
    """The configuration of a backend or a role cannot be used (a run does not start)."""


class UpstreamError(RuntimeError):
    """A call failed after every retry. Nothing was booked; the caller saves its state and stops."""


class OutOfBudget(RuntimeError):
    """The call was not made: the budget cannot hold its input plus the smallest useful output."""


def _loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass
class Role:
    name: str
    backend: str
    kind: str
    model: str
    tokenizer: str
    sampling: dict[str, Any]
    max_output_tokens: int
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict)

    def public(self) -> dict[str, Any]:
        """What may be written to a record: no header, no key."""
        return {"role": self.name, "backend": self.backend, "kind": self.kind, "model": self.model,
                "tokenizer": self.tokenizer, "sampling": dict(self.sampling), "max_output_tokens": self.max_output_tokens}


def role(name: str, override: dict[str, Any] | None = None) -> Role:
    """The role as the site configuration names it (``override``: values of a run's own configuration)."""
    if name not in ROLES:
        raise BackendError(f"{name!r} is not a role ({', '.join(ROLES)})")
    cfg = {**dict(SITE.get(f"model.roles.{name}")), **(override or {})}
    for k in ("backend", "model", "tokenizer"):
        if not str(cfg.get(k) or "").strip():
            raise BackendError(f"role {name}: `{k}` is empty; it is the user's to set (configs/site.yaml, model.roles)")
    b = dict(SITE.get(f"model.backends.{cfg['backend']}"))
    kind = str(b.get("kind") or "")
    headers = {"Content-Type": "application/json"}
    if kind == "vllm":
        host, port = str(b.get("host") or ""), int(b.get("port") or 0)
        if not _loopback(host) or not port:
            raise BackendError(f"backend {cfg['backend']}: a local backend listens on a loopback address and a set port, not {host!r}:{port}")
        url = f"http://{host}:{port}/v1/chat/completions"
    elif kind == "proxy":
        base = SITE.env(str(b["base_url_env"])).rstrip("/")
        if not _loopback(urlparse(base).hostname or ""):
            raise BackendError(f"backend {cfg['backend']}: the proxy is expected on this machine")
        url = base + "/chat/completions"
        headers["Authorization"] = "Bearer " + SITE.env(str(b["api_key_env"]))
    else:
        raise BackendError(f"backend {cfg['backend']}: kind {kind!r} is not proxy or vllm")
    return Role(name=name, backend=str(cfg["backend"]), kind=kind, model=str(cfg["model"]), tokenizer=str(cfg["tokenizer"]),
                sampling=dict(cfg.get("sampling") or {}), max_output_tokens=int(cfg.get("max_output_tokens") or 0),
                url=url, headers=headers)


def http_transport(r: Role, timeout: float) -> Transport:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))     # never through an http(s)_proxy variable

    def send(request: dict[str, Any]) -> str:
        req = urllib.request.Request(r.url, data=json.dumps(request).encode("utf-8"), headers=r.headers, method="POST")
        with opener.open(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return str(((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
    return send


class Ledger:
    """The append-only record of what was spent (one JSON line per call, flushed to disk before the caller goes
    on). It is the truth of a run's spending: a run that is taken up again reads its totals from here."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, row: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def rows(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        return [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def total(self, **match: Any) -> int:
        return sum(int(r.get("input_tokens", 0)) + int(r.get("output_tokens", 0)) for r in self.rows()
                   if all(r.get(k) == v for k, v in match.items()))


class Client:
    """The roles of one run. ``transports``: {role: Transport} replaces the HTTP request (the positive controls'
    scripted models); the counting, the reservation, the retries and the ledger are the same."""

    def __init__(self, ledger: Ledger, *, roles: dict[str, Role] | None = None, transports: dict[str, Transport] | None = None,
                 overrides: dict[str, dict[str, Any]] | None = None, tokenizer_root: Path | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        self.ledger, self.sleep = ledger, sleep
        self._given, self._overrides = dict(roles or {}), dict(overrides or {})
        self._roles: dict[str, Role] = {}
        self._transports = dict(transports or {})
        self._tok_root = tokenizer_root
        call = dict(SITE.get("model.call"))
        self.retries, self.backoff, self.timeout = int(call["retries"]), [float(x) for x in call["backoff_seconds"]], float(call["timeout_seconds"])
        self.n_calls = 0

    def role(self, name: str) -> Role:
        if name not in self._roles:
            self._roles[name] = self._given.get(name) or role(name, self._overrides.get(name))
        return self._roles[name]

    def counter(self, name: str) -> TOK.Counter:
        return TOK.counter(self.role(name).tokenizer, self._tok_root)

    def call(self, name: str, messages: list[dict[str, Any]], budget: Budget, *, max_output: int | None = None,
             min_output: int = 16, meta: dict[str, Any] | None = None) -> tuple[str, int, int]:
        """(reply, input tokens, output tokens). Raises ``OutOfBudget`` (no call was made) or ``UpstreamError``."""
        r = self.role(name)
        cnt = self.counter(name)
        wire = [{"role": m["role"], "content": str(m.get("content") or "")} for m in messages]
        n_in = cnt.messages(wire)
        want = int(max_output or r.max_output_tokens)
        left = budget.left()
        grant = want if left is None else min(want, left - n_in)
        if grant < min(min_output, want) or not budget.reserve(n_in + grant):
            raise OutOfBudget(f"{name}: {n_in} input tokens and at least {min(min_output, want)} of output do not fit "
                              f"what is left ({left})")
        request = {"model": r.model, "messages": wire, "max_tokens": grant, **r.sampling}
        send = self._transports.get(name) or http_transport(r, self.timeout)
        self.n_calls += 1
        t0, attempts, last = time.time(), 0, ""
        text: str | None = None
        for i in range(self.retries + 1):
            attempts += 1
            try:
                text = send(request)
                break
            except (urllib.error.URLError, OSError, ValueError, KeyError, TimeoutError) as e:      # transport or a broken body
                last = f"{type(e).__name__}: {str(e)[:160]}"
                if i < self.retries:
                    self.sleep(self.backoff[min(i, len(self.backoff) - 1)])
        base = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **r.public(), "attempts": attempts,
                "seconds": round(time.time() - t0, 3), **(meta or {})}
        if text is None:
            budget.settle(n_in + grant, 0)
            self.ledger.write({**base, "event": "call_failed", "input_tokens": 0, "output_tokens": 0, "error": last,
                               "unsent_input_tokens": n_in})
            raise UpstreamError(f"{name}: no reply after {attempts} attempts ({last})")
        n_out = cnt.text(text)
        cut = n_out > grant
        if cut:
            text = cnt.cut(text, grant)
            n_out = cnt.text(text)
        budget.settle(n_in + grant, n_in + n_out)
        self.ledger.write({**base, "event": "call", "input_tokens": n_in, "output_tokens": n_out, "granted_output": grant,
                           "reply_cut": cut})
        return text, n_in, n_out
