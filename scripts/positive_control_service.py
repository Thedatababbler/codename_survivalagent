#!/usr/bin/env python3
"""Positive control of the one rule for model calls the service did not answer, and of what the fixed-set runner does
about a service that is not steady (user decision 2026-12-11; docs/CONTEXTBENCH.md section 34.2). Spends nothing: no
model is called and no agent is started.

    uv run python scripts/positive_control_service.py
"""

from __future__ import annotations

import io
import json
import sys
import tempfile
import types
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from survival import cb_run as RUN  # noqa: E402
from survival import cost as COST  # noqa: E402
from survival import service as SERVICE  # noqa: E402
from survival.lh.backends import Client, Ledger, Role, UpstreamError  # noqa: E402
from survival.lh.budget import Budget  # noqa: E402

TOKENIZER = "tiktoken:o200k_base"


class ServiceUnavailableError(Exception):
    status_code = 503


class BadRequestError(Exception):
    status_code = 400


class RateLimitError(Exception):
    status_code = 429


def http(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://x", code, "x", {}, io.BytesIO(b""))


def main() -> int:
    checks: dict[str, bool] = {}
    work = Path(tempfile.mkdtemp(prefix="pc_service_"))

    checks["rule: unavailable (502, 503, 504), a failed connection and a timeout are tried again; a bad request, a rate limit, a broken body are not"] = (
        all(SERVICE.transient(e) for e in (ServiceUnavailableError(), http(503), http(502), http(504), TimeoutError(), ConnectionResetError(),
                                           urllib.error.URLError("refused")))
        and not any(SERVICE.transient(e) for e in (BadRequestError(), RateLimitError(), http(400), http(429), http(500), ValueError("x"), KeyError("x"))))
    checks["rule: at most 8 more tries, about five minutes together"] = len(SERVICE.WAITS) == 8 and 290 <= sum(SERVICE.WAITS) <= 320

    log = work / "r1" / SERVICE.FILE
    log.parent.mkdir()
    SERVICE.log_to(log)
    n, waited = [0], []

    def flaky(x, k=0):
        n[0] += 1
        if n[0] < 3:
            raise ServiceUnavailableError()
        return x + k
    got = SERVICE.call("summary", flaky, 1, k=2, sleep=waited.append)
    rows = SERVICE.read(log.parent)
    checks["call: made again after the service's refusal, with the same arguments; every failed try is written with its role"] = (
        got == 3 and n[0] == 3 and waited == [5, 10] and rows["retries"] == 2 and rows["by_role"] == {"summary": 2} and rows["gave_up"] == 0)

    def bad(*a, **k):
        n[0] += 1
        raise BadRequestError()
    n[0] = 0
    try:
        SERVICE.call("executor", bad, sleep=waited.append)
        raised = False
    except BadRequestError:
        raised = True
    checks["call: another error is raised at once and is not written"] = raised and n[0] == 1 and SERVICE.read(log.parent)["retries"] == 2

    def down(*a, **k):
        n[0] += 1
        raise ServiceUnavailableError()
    n[0], waited[:] = 0, []
    try:
        SERVICE.call("executor", down, sleep=waited.append)
        raised = False
    except ServiceUnavailableError:
        raised = True
    rows = SERVICE.read(log.parent)
    checks["call: given up after 9 tries (the first and 8 more); the last error is raised and the giving up is written"] = (
        raised and n[0] == 9 and waited == list(SERVICE.WAITS) and rows["gave_up"] == 1 and rows["by_role"] == {"summary": 2, "executor": 9})

    class Model:
        abort_exceptions = [KeyError]

        def __init__(self):
            self.n = 0

        def _query(self, messages, **kw):
            self.n += 1
            if self.n < 2:
                raise ServiceUnavailableError()
            return {"ok": messages}
    m = SERVICE.wrap_model(Model(), "executor")
    import time as _t
    real_sleep, _t.sleep = _t.sleep, lambda s: None
    try:
        out = m._query([1])
    finally:
        _t.sleep = real_sleep
    scripted = types.SimpleNamespace(query=lambda msgs: {})
    checks["executor: the model's own retry is switched off (every exception aborts it) and its request goes through the same rule; "
           "a scripted model without a request of its own is left as it is"] = (
        out == {"ok": [1]} and m.n == 2 and Exception in m.abort_exceptions and SERVICE.wrap_model(m) is m
        and SERVICE.wrap_model(scripted) is scripted and not hasattr(scripted, "_service_rule")
        and SERVICE.read(log.parent)["by_role"]["executor"] == 10)

    prices = COST.Prices({"fake-subagent": (COST.SCALE, COST.SCALE)}, sha256="control:service")
    role = Role("subagent", "fake", "vllm", "fake-subagent", TOKENIZER, {"temperature": 0.0, "top_p": 1.0}, 50)

    def client(transport, service):
        log2 = work / f"c{len(list(work.glob('c*')))}"
        log2.mkdir()
        SERVICE.log_to(log2 / SERVICE.FILE)
        slept: list[float] = []
        c = Client(Ledger(log2 / "ledger.jsonl"), roles={"subagent": role}, transports={"subagent": transport}, sleep=slept.append,
                   prices=prices, sub_models={}, service=service)
        return c, slept, log2
    seq = iter([http(503), http(503), "fine"])

    def t1(req):
        x = next(seq)
        if isinstance(x, Exception):
            raise x
        return x
    try:
        c1, slept1, d1 = client(t1, SERVICE)
        text, _, _ = c1.call("subagent", [{"role": "user", "content": "hello"}], Budget("b", None))
        ok1 = text == "fine" and slept1 == [5.0, 10.0] and SERVICE.read(d1)["by_role"] == {"subagent": 2}

        def t2(req):
            raise http(400)
        c2, slept2, d2 = client(t2, SERVICE)
        try:
            c2.call("subagent", [{"role": "user", "content": "hello"}], Budget("b", None))
            ok2 = False
        except UpstreamError as e:
            ok2 = "after 1 attempts" in str(e) and slept2 == [] and SERVICE.read(d2)["retries"] == 0

        def t3(req):
            raise http(400)
        c3, slept3, d3 = client(t3, None)
        try:
            c3.call("subagent", [{"role": "user", "content": "hello"}], Budget("b", None))
            ok3 = False
        except UpstreamError as e:
            ok3 = f"after {c3.retries + 1} attempts" in str(e) and len(slept3) == c3.retries and c3.retries != len(SERVICE.WAITS)
    except Exception as e:  # noqa: BLE001
        print("sub-agent client:", type(e).__name__, e)
        ok1 = ok2 = ok3 = False
    checks["sub-agent: the same rule (503 tried again with the same waits and written; a bad request not tried again)"] = ok1 and ok2
    checks["sub-agent: without the rule the client is what it was (the site's retries)"] = ok3
    SERVICE.log_to(None)

    import cb_sets as SETS
    cfg = json.loads((ROOT / "configs" / "cb_test_e9.json").read_text())
    plain = SETS.plan({**cfg, "interleave": False, "first": []})
    inter = SETS.plan({**cfg, "first": []})
    runs = lambda p: sorted((b["group"], x["id"], b["round"]) for b in p for x in b["items"])  # noqa: E731
    names = [g["name"] for g in cfg["groups"]]
    six = [[b["group"] for b in inter[i:i + len(names)]] for i in range(0, 4 * len(names), len(names))]
    checks["plan: the groups take turns -- the same runs as before, at most two side by side, every group once per chunk of instances, "
           "and the group that goes first moves on"] = (
        cfg.get("interleave") is True and cfg["parallel"] == 2 and runs(plain) == runs(inter) and len(runs(inter)) == 252 - 4 + 4
        and all(len(b["items"]) <= 2 for b in inter) and all(sorted(s) == sorted(names) for s in six) and len({s[0] for s in six}) == 4
        and all(len({(b["level"], tuple(x["id"] for x in b["items"])) for b in inter[i:i + len(names)]}) == 1 for i in range(0, 4 * len(names), len(names))))
    w = cfg.get("service_watch") or {}
    checks["watch: more than 60 failed tries in each of two hours, or 3 calls given up: paused, a probe every 30 minutes, the user after 6 hours"] = (
        w == {"per_hour": 60, "gave_up": 3, "probe_minutes": 30, "report_after_hours": 6})

    # a run without a result is counted by what it really used
    old_out = RUN.OUT
    RUN.OUT = work / "cb"
    try:
        small = {"groups": [{"name": "a"}], "items": [{"level": "L", "seed": 4001}, {"level": "L", "seed": 4002}], "used_before": 0}
        d = RUN.OUT / "set-a-L"
        for run, seed, used_ in (("r1", 4001, 700), ("r2", 4002, 333), ("r3", 4002, 900)):
            (d / run).mkdir(parents=True)
            (d / run / "ledger.json").write_text(json.dumps({"state": {"used": used_}}))
            with (d / "index.jsonl").open("a") as fh:
                fh.write(json.dumps({"run": run, "seed": seed}) + "\n")
        (d / "runs.jsonl").write_text("\n".join(json.dumps({"run": r, "seed": s, "prompt_tokens": p}) for r, s, p in (("r1", 4001, 700), ("r3", 4002, 900))) + "\n")
        SERVICE.log_to(d / "r2" / SERVICE.FILE)
        SERVICE.note("summary", ServiceUnavailableError(), 9, True)
        SERVICE.log_to(None)
        (work / "set").mkdir()
        (work / "set" / "state.json").write_text(json.dumps({"lost": [{"tokens_counted": 10**9}], "probe_tokens": 7}))
        lost = SETS.lost_runs(small, work / "set")
        checks["lost run: counted under the cap by what its own ledger says it used (not by the expected use), with the probes' tokens; "
               "whether a call was given up is known"] = (
            [(x["item"], x["run"], x["tokens_counted"], x["service_gave_up"]) for x in lost] == [("L-4002", "r2", 333, 1)]
            and SETS.used(small, work / "set") == 700 + 900 + 333 + 7
            and [(r["group"], r["run"], r["gave_up"]) for r in SETS.service_rows(small, work / "set")] == [("a", "r2", True)])

        # the batch launcher: with --lost-goes-on a run without a result does not stop the other runs of the batch
        import cb_run as BATCH

        class Proc:
            def __init__(self, cmd, **kw):
                spec = cmd[cmd.index("--run") + 1]
                self.seed = int(spec.split(":")[2])
                self.pid = 1

            def poll(self):
                if self.seed != 2:
                    rd = RUN.OUT / "b" / f"r{self.seed}"
                    rd.mkdir(parents=True, exist_ok=True)
                    with (RUN.OUT / "b" / "runs.jsonl").open("a") as fh:
                        fh.write(json.dumps({"run": f"r{self.seed}", "family": "f", "level": "L", "seed": self.seed, "rep": 0, "prompt_tokens": 5, "cost": 1,
                                             "constraints": {}}) + "\n")
                    return 0
                return 1

        def batch(goes_on: bool, name: str):
            a = types.SimpleNamespace(round="b", batch_tokens=0, parallel=1, tokens=100, min_cap=1, lost_goes_on=goes_on, cost_limit=0.0, arm="evolved",
                                      seconds=1, skills="s", skills_id="s", handoff=False, max_folds=0, max_handoffs=0, no_fold=False, no_handoff=False,
                                      diagnostic_rewrite_without_subagent=False)
            f = RUN.OUT / "b" / "runs.jsonl"
            if f.exists():
                f.unlink()
            buf, real = io.StringIO(), sys.stdout
            sys.stdout = buf
            try:
                code = BATCH.parallel(a, [("f", "L", 1, 0), ("f", "L", 2, 0), ("f", "L", 3, 0)])
            finally:
                sys.stdout = real
            return code, buf.getvalue(), len(f.read_text().splitlines())
        real_popen, real_sleep2, real_scan, real_section = BATCH.subprocess.Popen, BATCH.time.sleep, BATCH.breach.scan_run, BATCH.breach.report_section
        BATCH.subprocess.Popen, BATCH.time.sleep = Proc, lambda s: None
        BATCH.breach.scan_run, BATCH.breach.report_section = (lambda *a, **k: {}), (lambda scans: "")
        try:
            code_a, out_a, n_a = batch(False, "a")
            code_b, out_b, n_b = batch(True, "b")
        finally:
            BATCH.subprocess.Popen, BATCH.time.sleep, BATCH.breach.scan_run, BATCH.breach.report_section = real_popen, real_sleep2, real_scan, real_section
        logs = sorted(p.name for p in (RUN.OUT / "b" / "logs").glob("*.log"))
        checks["batch: without the flag a run without a result stops the batch (as before); with it the run is reported as lost and the others are made"] = (
            code_a == 1 and "STOPPED: " in out_a and n_a == 1 and code_b == 0 and "LOST: f:L:2" in out_b and "STOPPED" not in out_b and n_b == 2)
        checks["batch: a run's log carries its seed, so that a later batch does not write over it"] = any("-L-2-rep0-" in x for x in logs)
    finally:
        RUN.OUT = old_out

    bad_n = 0
    for name, ok in checks.items():
        print(("ok   " if ok else "FAIL ") + name)
        bad_n += 0 if ok else 1
    print(f"positive control service: {len(checks) - bad_n}/{len(checks)}")
    return 1 if bad_n else 0


if __name__ == "__main__":
    raise SystemExit(main())
