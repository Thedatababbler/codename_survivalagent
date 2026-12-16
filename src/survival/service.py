"""One rule for a model call the service did not answer (user decision 2026-12-11; docs/CONTEXTBENCH.md section 34.2).

The summary call, the executor's call and a sub-agent's call are made again only when the service was unavailable
(HTTP 502, 503, 504), was limiting the rate (HTTP 429; added by the user on 2026-12-11, from the
second move of the test on), the connection failed, or the call timed out: at most ``len(WAITS)`` more times, about five
minutes together. Every other error is raised at once. A call the service refused used no tokens and is not counted.

Before this rule the three paths differed: the summary call was not made again at all (one 503 ended the run without
a result); the executor's call was made again by mini-swe-agent on every error but a short list, up to 10 tries with
4-60 s between them; a sub-agent's call was made again on every transport error or broken body, 4 times
(configs/site.yaml).

Every try that failed is written to ``service_retries.jsonl`` of the run (``log_to``): time, role, error, the try's
number, and whether the call was given up. The file is the driver's; no agent reads it.
"""

from __future__ import annotations

import json
import time
import urllib.error
from collections.abc import Callable
from pathlib import Path
from typing import Any

WAITS: tuple[int, ...] = (5, 10, 20, 40, 60, 60, 60, 60)      # seconds before each further try: 8 more tries, 315 s
STATUS = (429, 502, 503, 504)
NAMES = ("ServiceUnavailableError", "RateLimitError", "APIConnectionError", "Timeout", "APITimeoutError", "BadGatewayError", "ConnectTimeout", "ReadTimeout",
         "ConnectError", "RemoteProtocolError")
FILE = "service_retries.jsonl"

_log: Path | None = None


def log_to(path: Path | str | None) -> None:
    """Where the failed tries of this process are written (one run is one process)."""
    global _log
    _log = Path(path) if path else None


def transient(e: BaseException) -> bool:
    """The service was unavailable or limiting the rate, the connection failed, or the call timed out. An error that
    wraps one of these is one too (2026-12-16: litellm raises a refused connection as its InternalServerError, with
    the client's APIConnectionError as the cause)."""
    seen = 0
    inner = e.__cause__ or e.__context__
    while inner is not None and seen < 8:
        if type(inner).__name__ in NAMES or isinstance(inner, (TimeoutError, ConnectionError)):
            return True
        inner, seen = inner.__cause__ or inner.__context__, seen + 1
    status = getattr(e, "status_code", None)
    if isinstance(e, urllib.error.HTTPError):
        return e.code in STATUS
    if type(e).__name__ in NAMES:
        return True
    if status is not None:
        return status in STATUS
    return isinstance(e, (TimeoutError, ConnectionError, urllib.error.URLError))


def note(role: str, e: BaseException, attempt: int, gave_up: bool) -> None:
    if _log is None:
        return
    row = {"time": time.time(), "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "role": role, "error": type(e).__name__,
           "status": getattr(e, "status_code", None) or getattr(e, "code", None), "attempt": attempt, "gave_up": gave_up}
    try:
        with _log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
    except OSError:
        pass


def call(role: str, fn: Callable[..., Any], *args: Any, sleep: Callable[[float], None] = time.sleep, waits: tuple[int, ...] | None = None,
         **kwargs: Any) -> Any:
    """``fn(*args, **kwargs)``, made again by the rule above. The last error is raised when every try failed."""
    waits = WAITS if waits is None else waits
    for i in range(len(waits) + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if not transient(e):
                raise
            last = i == len(waits)
            note(role, e, i + 1, last)
            if last:
                raise
            sleep(waits[i])
    raise AssertionError("unreachable")


def wrap_model(model: Any, role: str = "executor") -> Any:
    """A mini-swe-agent model under the same rule: its own retry is switched off (every exception aborts it) and the
    request itself is made through ``call``. A model without ``_query`` (the positive controls' scripted models) is
    left as it is."""
    inner = getattr(model, "_query", None)
    if inner is None or not hasattr(model, "abort_exceptions") or getattr(model, "_service_rule", False):
        return model
    model.abort_exceptions = [Exception, KeyboardInterrupt]

    def _query(messages: list[dict], **kw: Any) -> Any:
        return call(role, inner, messages, **kw)
    model._query = _query
    model._service_rule = True
    return model


def read(run_dir: Path | str) -> dict:
    """The failed tries of one run: {"retries", "by_role", "gave_up", "rows"}."""
    f = Path(run_dir) / FILE
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.is_file() else []
    by: dict[str, int] = {}
    for r in rows:
        by[r["role"]] = by.get(r["role"], 0) + 1
    return {"retries": len(rows), "by_role": by, "gave_up": sum(1 for r in rows if r["gave_up"]), "rows": rows}


def kind(row: dict) -> str:
    """"429" (the rate is limited), "503" (unavailable: 502, 503, 504) or "other" (connection, timeout) of a failed try."""
    s = str(row.get("status") or "")
    return "429" if s == "429" or row.get("error") == "RateLimitError" else "503" if s in ("502", "503", "504") or row.get("error") == "ServiceUnavailableError" else "other"
