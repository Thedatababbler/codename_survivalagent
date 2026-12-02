#!/usr/bin/env python3
"""An OpenAI-compatible chat server with scripted models, for the positive controls of the local backend.

    python3 scripts/lh_fake_server.py --port 0 [--fail 3:2,7:99]     # prints {"port": N} and serves on 127.0.0.1

Models: fake-executor, fake-subagent, fake-summary, fake-judge (``survival.lh.fake``). ``--fail k:n``: the k-th
request fails n times with HTTP 503 before it is answered. Loopback only; no model, no quota. ``GET /health`` and
``GET /v1/models`` answer as a real server's would. It refuses a request that carries an Authorization header when
started with ``--no-key`` (a local backend must send none).
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from survival.lh import fake as FAKE  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--fail", default="")
    ap.add_argument("--no-key", action="store_true")
    a = ap.parse_args()
    plan = FAKE.Plan({int(k): int(n) for k, n in (x.split(":") for x in a.fail.split(",") if x)})
    seen = {"authorization": 0, "requests": 0}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):  # noqa: D102
            pass

        def _json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                self._json(200, {"status": "ok"})
            elif self.path == "/v1/models":
                self._json(200, {"data": [{"id": m} for m in FAKE.MODELS]})
            elif self.path == "/stats":
                self._json(200, {**seen, "answered": plan.log})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            seen["requests"] += 1
            if self.headers.get("Authorization"):
                seen["authorization"] += 1
                if a.no_key:
                    return self._json(400, {"error": "a local backend sends no key"})
            if plan.next(req):
                return self._json(503, {"error": "injected failure"})
            fn = FAKE.MODELS.get(str(req.get("model")))
            if fn is None:
                return self._json(404, {"error": "no such model"})
            text = fn(req)
            # the usage a server reports is deliberately wrong here: the program must not read it
            self._json(200, {"choices": [{"message": {"role": "assistant", "content": text}}],
                             "usage": {"prompt_tokens": 999999, "completion_tokens": 999999}})

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print(json.dumps({"port": srv.server_address[1]}), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
