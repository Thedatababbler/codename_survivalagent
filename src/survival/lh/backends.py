"""Model backends and the one way a model is called (docs/survival_local_handoff.md 2.1; decisions 4-6 of 2026-12-02).

Two kinds of backend, both spoken to over the OpenAI-compatible chat interface with the standard library only:

    proxy   the address and the key are in environment variables named by the site configuration
    vllm    a local server: loopback addresses only, no key, no header that could carry one

Each role (executor, subagent, summary, judge) names a backend, a model, a tokenizer and its sampling settings.
``Client.call`` is the only place a request is made:

1. the input is counted with the role's own counter;
2. the cost of the input plus the largest output (``survival.cost``: tokens x the model's prices) is reserved on the
   caller's budget; when that is refused the output cap is lowered to what is left, and when even ``min_output``
   does not fit the call is not made (``OutOfBudget``). Budgets are in cost; with every price 1 that is tokens;
3. the request is tried a limited number of times with a back-off; a call that still fails raises ``UpstreamError``
   and books nothing;
4. the reply is counted with the same counter; a reply longer than the granted output is cut to it (so that what is
   booked never exceeds what was reserved);
5. one line per call goes to the ledger: role, backend, model, sampling, input and output tokens, the two prices,
   the cost, attempts.

A sub-agent may be given another model than the role's (``tools.spawn(model=...)``): only one of the entries of
``model.subagent_models`` of the site configuration, addressed as the role ``subagent:<key>``.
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
from survival import cost as COST
from survival.lh import tokens as TOK
from survival.lh.budget import Budget

ROLES = ("executor", "subagent", "summary", "judge", "evolver")
# The evolver is a role of its own (user decision 2026-12-02): its model, its backend and the variable that carries its
# key are configured apart; its calls go to a ledger of their own and to no task budget. Its key is read by the
# driver process when the request is made and is never put into an environment: no agent process can inherit it.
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


def subagent_models() -> dict[str, dict[str, Any]]:
    """The models ``tools.spawn`` may name (site configuration; empty when the key is absent)."""
    try:
        return {str(k): dict(v) for k, v in (SITE.get("model.subagent_models") or {}).items()}
    except SITE.SiteConfigError:
        return {}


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
            if request.get("stream"):                 # a role whose sampling asks for streaming (e10s's evolver, 2026-12-19)
                return sse_content(resp)
            body = json.loads(resp.read().decode("utf-8"))
        return str(((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
    return send


def sse_content(lines: Any) -> str:
    """The reply of a streamed chat completion: the ``delta.content`` of every ``data:`` line, joined. A stream
    without a ``[DONE]`` line, without any content, or with a line that is not JSON, is a broken body (ValueError),
    which the caller tries again like any other."""
    parts: list[str] = []
    done = False
    for raw in lines:
        line = (raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)).strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            done = True
            break
        for c in json.loads(data).get("choices") or []:
            x = (c.get("delta") or {}).get("content")
            if x:
                parts.append(str(x))
    if not done:
        raise ValueError("the stream ended without [DONE]")
    if not parts:       # e10s 2026-12-19: some streams end after about 2 minutes with no content at all; tried again
        raise ValueError("the stream carried no content")
    return "".join(parts)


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
        """The cost booked (scaled units, ``survival.cost``)."""
        return sum(int(r.get("cost_units", 0)) for r in self.rows() if all(r.get(k) == v for k, v in match.items()))

    def tokens(self, **match: Any) -> int:
        return sum(int(r.get("input_tokens", 0)) + int(r.get("output_tokens", 0)) for r in self.rows()
                   if all(r.get(k) == v for k, v in match.items()))


def evolver_complete(ledger: Path | str, *, prices: COST.Prices | None = None, transport: Transport | None = None,
                     cap: float | None = None, overrides: dict[str, Any] | None = None) -> Callable[[list[dict[str, Any]]], tuple[str, int, int]]:
    """``complete(messages) -> (reply, input tokens, output tokens)`` for an evolution loop: the role ``evolver`` of
    the site configuration, booked on ``ledger`` (apart from every run) and on a budget of its own (``cap``, in cost;
    None: no limit)."""
    client = Client(Ledger(ledger), prices=prices, transports={"evolver": transport} if transport else None, sub_models={},
                    overrides={"evolver": dict(overrides)} if overrides else None)
    budget = Budget("evolver", None if cap is None else COST.units(cap, "the evolver's cap"))

    def complete(messages: list[dict[str, Any]], **kw: Any) -> tuple[str, int, int]:
        return client.call("evolver", messages, budget, meta={"for": "evolution"}, **kw)
    complete.client, complete.budget = client, budget
    return complete


class Client:
    """The roles of one run. ``transports``: {role: Transport} replaces the HTTP request (the positive controls'
    scripted models); the counting, the reservation, the retries and the ledger are the same."""

    def __init__(self, ledger: Ledger, *, roles: dict[str, Role] | None = None, transports: dict[str, Transport] | None = None,
                 overrides: dict[str, dict[str, Any]] | None = None, tokenizer_root: Path | None = None,
                 sleep: Callable[[float], None] = time.sleep, prices: COST.Prices | None = None,
                 sub_models: dict[str, dict[str, Any]] | None = None, service: Any = None):
        self.ledger, self.sleep = ledger, sleep
        self.prices = prices if prices is not None else COST.load()
        self.sub_models = subagent_models() if sub_models is None else {k: dict(v) for k, v in sub_models.items()}
        self._given, self._overrides = dict(roles or {}), dict(overrides or {})
        self._roles: dict[str, Role] = {}
        self._transports = dict(transports or {})
        self._tok_root = tokenizer_root
        call = dict(SITE.get("model.call"))
        self.retries, self.backoff, self.timeout = int(call["retries"]), [float(x) for x in call["backoff_seconds"]], float(call["timeout_seconds"])
        # ``service`` (survival.service; ContextBench runs, 2026-12-11): the one rule of all model calls of a run --
        # which errors are tried again, how often, how long between; every failed try is noted. None: as it was.
        self.service = service
        if service is not None:
            self.retries, self.backoff = len(service.WAITS), [float(x) for x in service.WAITS]
        self.n_calls = 0
        self.tokens_used = 0                 # input + output tokens of every call made through this client

    def role(self, name: str) -> Role:
        """``name``: a role, or ``subagent:<key>`` for one of the models a sub-agent may be given."""
        if name not in self._roles:
            base, _, key = name.partition(":")
            if key:
                if base != "subagent" or key not in self.sub_models:
                    raise BackendError(f"{key!r} is not a model a sub-agent may be given ({', '.join(sorted(self.sub_models)) or 'none is configured'})")
                r0 = self.role("subagent")
                e = self.sub_models[key]
                if "backend" in e and e["backend"] != r0.backend:
                    r = role("subagent", {**self._overrides.get("subagent", {}), **e})
                else:
                    r = Role(**{**r0.__dict__, **{k: e[k] for k in ("model", "tokenizer", "sampling", "max_output_tokens") if k in e}})
                self._roles[name] = r
            else:
                self._roles[name] = self._given.get(name) or role(name, self._overrides.get(name))
            self.prices.of(self._roles[name].model)          # a model without a price is refused here, before any call
        return self._roles[name]

    def counter(self, name: str) -> TOK.Counter:
        return TOK.counter(self.role(name).tokenizer, self._tok_root)

    def price(self, name: str) -> tuple[int, int]:
        """(input, output) of the role's model, scaled units per token."""
        return self.prices.of(self.role(name).model)

    def step_cost(self, name: str, n_in: int, n_out: int) -> int:
        return self.prices.cost(self.role(name).model, n_in, n_out)

    def call(self, name: str, messages: list[dict[str, Any]], budget: Budget, *, max_output: int | None = None,
             min_output: int = 16, meta: dict[str, Any] | None = None) -> tuple[str, int, int]:
        """(reply, input tokens, output tokens). Raises ``OutOfBudget`` (no call was made) or ``UpstreamError``.
        ``budget`` is in cost (scaled units): input x input price + granted output x output price is reserved."""
        r = self.role(name)
        cnt = self.counter(name)
        pi, po = self.prices.of(r.model)
        wire = [{"role": m["role"], "content": str(m.get("content") or "")} for m in messages]
        n_in = cnt.messages(wire)
        want = int(max_output or r.max_output_tokens)
        left = budget.left()
        if left is None or (po == 0 and left >= n_in * pi):
            grant = want
        elif po == 0:
            grant = -1
        else:
            grant = min(want, (left - n_in * pi) // po)
        if grant < min(min_output, want) or not budget.reserve(n_in * pi + grant * po):
            raise OutOfBudget(f"{name}: {n_in} input tokens and at least {min(min_output, want)} of output do not fit "
                              f"what is left ({COST.shown(left)})")
        request = {"model": r.model, "messages": wire, "max_tokens": grant, **r.sampling}
        send = self._transports.get(name) or self._transports.get(name.partition(":")[0]) or http_transport(r, self.timeout)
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
                if self.service is not None:
                    if not self.service.transient(e):   # not the service's absence: not tried again
                        break
                    self.service.note(name.partition(":")[0], e, attempts, i == self.retries)
                if i < self.retries:
                    self.sleep(self.backoff[min(i, len(self.backoff) - 1)])
        base = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **r.public(), "role": name.partition(":")[0],
                "attempts": attempts, "seconds": round(time.time() - t0, 3), "price_input": COST.shown(pi),
                "price_output": COST.shown(po), **(meta or {})}
        if text is None:
            budget.settle(n_in * pi + grant * po, 0)
            self.ledger.write({**base, "event": "call_failed", "input_tokens": 0, "output_tokens": 0, "cost_units": 0, "cost": 0,
                               "error": last, "unsent_input_tokens": n_in})
            raise UpstreamError(f"{name}: no reply after {attempts} attempts ({last})")
        n_out = cnt.text(text)
        cut = n_out > grant
        if cut:
            text = cnt.cut(text, grant)
            n_out = cnt.text(text)
        spent = n_in * pi + n_out * po
        self.tokens_used += n_in + n_out
        budget.settle(n_in * pi + grant * po, spent)
        self.ledger.write({**base, "event": "call", "input_tokens": n_in, "output_tokens": n_out, "cost_units": spent,
                           "cost": COST.shown(spent), "granted_output": grant, "reply_cut": cut})
        return text, n_in, n_out
