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

    checks["rule: unavailable (502, 503, 504), a limited rate (429), a failed connection and a timeout are tried again; a bad request, a broken body are not"] = (
        all(SERVICE.transient(e) for e in (ServiceUnavailableError(), RateLimitError(), http(429), http(503), http(502), http(504), TimeoutError(), ConnectionResetError(),
                                           urllib.error.URLError("refused")))
        and not any(SERVICE.transient(e) for e in (BadRequestError(), http(400), http(500), ValueError("x"), KeyError("x"))))
    def wrapped(inner: BaseException, outer_status: int = 500) -> Exception:
        """As litellm raises a refused connection: its own error (status 500) with the client's error as the cause."""
        class InternalServerError(Exception):
            status_code = outer_status
        try:
            try:
                raise inner
            except BaseException as e:
                raise InternalServerError("Connection error.") from e
        except InternalServerError as out:
            return out
    class APIConnectionError(Exception):
        pass
    checks["rule (2026-12-16): an error that wraps a failed connection is tried again (litellm's 500 around the client's APIConnectionError); a 500 around a bad request is not"] = (
        SERVICE.transient(wrapped(APIConnectionError())) and SERVICE.transient(wrapped(ConnectionRefusedError()))
        and not SERVICE.transient(wrapped(BadRequestError())) and not SERVICE.transient(wrapped(ValueError("x"))))
    checks["statistics: a failed try is told apart as 429, 503 or other"] = (
        [SERVICE.kind(r) for r in ({"status": 429, "error": "HTTPError"}, {"status": None, "error": "RateLimitError"}, {"status": 503, "error": "x"},
                                   {"status": None, "error": "APIConnectionError"})] == ["429", "429", "503", "other"])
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

    # the scheduler of the fixed-set runner, on a simulated set: no model, no agent, no sandbox
    import time as TIME
    import cb_test_e6 as TEST
    from orchestra.sandbox import breach as BREACH
    from orchestra.sandbox import guard as GUARD
    from survival import cb as CBM
    import cb_evolve as OLD
    old_out = RUN.OUT
    seen: dict = {}
    live: list = []
    clock = {"off": 0.0, "jump": 0.0, "inject": 0}
    real_time = TIME.time

    class Batch:
        def __init__(self, cmd, **kw):
            self.rid = cmd[cmd.index("--round") + 1]
            self.specs = [cmd[i + 1] for i, x in enumerate(cmd) if x == "--run"]
            self.polls = 0
            self.pid = 1
            seen["same_round"] = seen["same_round"] or any(p.rid == self.rid for p in live)
            live.append(self)
            seen["max"] = max(seen["max"], sum(len(p.specs) for p in live))
            seen["started"] += [(self.rid, x) for x in self.specs]
            d = RUN.OUT / self.rid
            d.mkdir(parents=True, exist_ok=True)
            self.runs = []
            for x in self.specs:
                run = f"r{len(seen['started'])}-{x.split(':')[2]}-{len(list(d.glob('r*')))}"
                (d / run).mkdir()
                (d / run / "ledger.json").write_text(json.dumps({"state": {"used": 40}}))
                with (d / "index.jsonl").open("a") as fh:
                    fh.write(json.dumps({"run": run, "seed": int(x.split(":")[2])}) + "\n")
                self.runs.append((run, x))
            if clock["inject"] > 0:                     # failed tries of this batch's first run, at the simulated time
                clock["inject"] -= 1
                with (d / self.runs[0][0] / SERVICE.FILE).open("a") as fh:
                    for _ in range(70):
                        fh.write(json.dumps({"time": TIME.time(), "at": "2026-01-01T00:00:00Z", "role": "summary", "error": "x", "status": 503,
                                             "attempt": 1, "gave_up": False}) + "\n")

        def poll(self):
            self.polls += 1
            if self.polls < 3:
                return None
            if self in live:
                live.remove(self)
                d = RUN.OUT / self.rid
                for run, x in self.runs:
                    fam, lv, seed = x.split(":")
                    if self.rid.endswith("-b-L") and seed == "4002" and not seen["lost_once"]:
                        seen["lost_once"] = True          # this one ends without a result, once
                        continue
                    res = {"run": run, "reward": 0.5, "ops_delivered": 1, "ops_total": 2, "cost": {"total": 1.0}, "counts": {"compactions": 1},
                           "exit_status": "StreamEnded", "tokens": {"prompt": 100}, "graded_from": "snapshots", "grader_valid": 1.0}
                    (d / run / "result.json").write_text(json.dumps(res))
                    with (d / "runs.jsonl").open("a") as fh:
                        fh.write(json.dumps({"run": run, "family": fam, "level": lv, "seed": int(seed), "rep": 0, "reward": 0.5, "exit_status": "StreamEnded",
                                             "ops": "1/2", "cost": 1.0, "prompt_tokens": 100, "compactions": 1, "warning": 0, "critical": 0, "void": False,
                                             "constraints": {}}) + "\n")
            return 0
    simcfg = {"test": True, "max_tokens": 10**7, "parallel": 2, "chunk": 2, "interleave": True, "models": {"executor": "m", "summary": "m"},
              "adaptive": {"start": 4, "min": 2, "max": 8, "up_below": 20, "down_above": 60},
              "service_watch": {"per_hour": 60, "gave_up": 3, "probe_minutes": 30, "report_after_hours": 6},
              "groups": [{"name": n, "arm": "evolved", "skills": "", "flags": [], "fold": True, "handoff": False} for n in ("a", "b", "c")],
              "items": [{"id": f"L-{sd}", "family": "f", "level": "L", "seed": sd, "kind": "k", "cost_limit": 1, "max_folds": 1, "max_handoffs": 1, "token_cap": 1000,
                         "expect": 100, "reps": 1} for sd in (4001, 4002, 4003, 4004)]}

    def simulate(name: str, jump: float, inject: int):
        sim = work / name
        RUN.OUT = sim / "cb"
        seen.clear()
        seen.update({"max": 0, "same_round": False, "started": [], "lost_once": False})
        live.clear()
        clock.update({"off": 0.0, "jump": jump, "inject": inject})
        sim.mkdir()
        (sim / "cfg.json").write_text(json.dumps(simcfg))
        keep = (SETS.subprocess.Popen, TIME.sleep, TEST.commit_guard, GUARD.require_sandbox, CBM.ensure, CBM.instance, BREACH.scan_run, BREACH.report_section,
                OLD.policy_section, sys.argv, sys.stdout)
        SETS.subprocess.Popen, TIME.sleep = Batch, (lambda s: clock.update(off=clock["off"] + clock["jump"]))
        TIME.time = lambda: real_time() + clock["off"]
        import adamas_unit.model as MODEL
        real_complete, MODEL.complete = MODEL.complete, (lambda msgs, **kw: ("ok", 1, 1))      # a probe never reaches a model here
        TEST.commit_guard, GUARD.require_sandbox = (lambda out, move=False: (Path(out).mkdir(parents=True, exist_ok=True), "c0")[1]), (lambda *a, **k: None)
        CBM.ensure, CBM.instance = (lambda *a, **k: None), (lambda *a, **k: None)
        BREACH.scan_run, BREACH.report_section, OLD.policy_section = (lambda *a, **k: {}), (lambda scans: ""), (lambda dirs: "")
        sys.argv, buf = ["cb_sets.py", "--config", str(sim / "cfg.json"), "--out", str(sim / "set")], io.StringIO()
        sys.stdout = buf
        try:
            code_s = SETS.main()
            err_s = ""
        except BaseException as e:  # noqa: BLE001
            code_s, err_s = -1, f"{type(e).__name__}: {e}"
        finally:
            (SETS.subprocess.Popen, TIME.sleep, TEST.commit_guard, GUARD.require_sandbox, CBM.ensure, CBM.instance, BREACH.scan_run, BREACH.report_section,
             OLD.policy_section, sys.argv, sys.stdout) = keep
            TIME.time = real_time
            MODEL.complete = real_complete
        if err_s:
            print("scheduler:", err_s, buf.getvalue()[-600:])
        st_s = json.loads((sim / "set" / "state.json").read_text()) if (sim / "set" / "state.json").is_file() else {}
        return code_s, buf.getvalue(), st_s, sim
    code_s, out_s, st_s, sim = simulate("sim", 0.0, 0)
    buf = io.StringIO(out_s)
    made = {}
    for gname in ("a", "b", "c"):
        f = RUN.OUT / f"set-{gname}-L" / "runs.jsonl"
        for ln in (f.read_text().splitlines() if f.is_file() else []):
            k = (gname, json.loads(ln)["seed"])
            made[k] = made.get(k, 0) + 1
    order = [rid for rid, _ in seen["started"]]
    checks["scheduler: every run of the set is made exactly once; several batches run at a time, never more runs than the width and never two batches "
           "of one round; the groups take turns on a chunk"] = (
        code_s == 0 and len(made) == 12 and set(made.values()) == {1} and 2 < seen["max"] <= 4 and not seen["same_round"]
        and [x[4] for x in dict.fromkeys(order[:6])] == ["a", "b", "c"] and "DONE: every run of the set is made" in buf.getvalue())
    checks["scheduler: a run without a result is counted by what it used and made again -- the same instance, the same group; the width's start is logged"] = (
        seen["lost_once"] and sum(1 for rid, x in seen["started"] if rid == "set-b-L" and x.endswith(":4002")) == 2
        and [(x["group"], x["item"], x["tokens_counted"]) for x in st_s.get("lost", [])] == [("b", "L-4002", 40)]
        and SETS.used(simcfg, sim / "set") == 12 * 100 + 40
        and [(x["from"], x["to"]) for x in st_s.get("parallel_log", [])] == [(None, 4)] and "LOST b L-4002" in buf.getvalue())
    code_u, out_u, st_u, _ = simulate("sim_up", 1300.0, 0)
    code_d, out_d, st_d, _ = simulate("sim_down", 900.0, 6)
    ups = [(x["from"], x["to"]) for x in st_u.get("parallel_log", [])]
    downs = [(x["from"], x["to"]) for x in st_d.get("parallel_log", [])]
    checks["width: after an hour with few failed tries and no run lost one more run side by side; after an hour with more than 60 two fewer, "
           "never below 2; every change is a line of the log and the set is still made whole"] = (
        code_u == 0 and code_d == 0 and ups[:2] == [(None, 4), (4, 5)] and all(b2 == a2 + 1 for a2, b2 in ups[1:])
        and downs[:2] == [(None, 4), (4, 2)] and all(t >= 2 for _, t in downs) and ("PAUSED" not in out_d or "RESUMED" in out_d)
        and st_d["hours"][0]["failed_tries"] > 60 and st_d["hours"][0]["of_them_503"] == st_d["hours"][0]["failed_tries"]
        and "DONE: every run of the set is made" in out_u and "DONE: every run of the set is made" in out_d)
    RUN.OUT = old_out

    bad_n = 0
    for name, ok in checks.items():
        print(("ok   " if ok else "FAIL ") + name)
        bad_n += 0 if ok else 1
    print(f"positive control service: {len(checks) - bad_n}/{len(checks)}")
    return 1 if bad_n else 0


if __name__ == "__main__":
    raise SystemExit(main())
