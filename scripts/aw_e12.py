#!/usr/bin/env python3
"""AgentWorld e12: evolve the team's coordination rules (user decision 2026-12-26; docs/AGENTWORLD.md section 9).

Spends tokens (allowance 5e8, the service's counts of the runs, the evolver's and the failure classifier's tokens).
Runs detached; ``scripts/aw_e12_supervise.sh`` starts it again with ``--resume`` when it exits without a stop.

Order: (1) the setup -- pi_0's runs that give C and the first parent's figures (the baseline's runs taken over where
they exist), the human control ``pi0_verify`` completed on the 30 tasks, and the failure classes of the first
parent's failed runs; (2) generations until a stop (``survival.aw_e12``). Stops only for: a CRITICAL breach, the
allowance, runs failing in a row that a wait of up to 6 hours does not cure, or the rules of the evolution.

    setsid nohup scripts/aw_e12_supervise.sh > outputs/aw_e12_supervise.log 2>&1 &
    .venv/bin/python scripts/aw_e12.py --status
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from adamas_unit.model import load_env  # noqa: E402
from survival import aw_e12 as E  # noqa: E402
from survival import aw_lock as LOCK  # noqa: E402
from survival import aw_policy as AWP  # noqa: E402
from survival import aw_run as RUN  # noqa: E402
from survival import aw_score as SCORE  # noqa: E402
from survival import cost as COST  # noqa: E402

OUT = ROOT / "outputs" / "aw_e12"
MODEL = "claude-sonnet-5-5"
EVOLVER = {"backend": "proxy", "model": "gpt-6.2-sol", "tokenizer": "tiktoken:o200k_base", "sampling": {"stream": True},
           "max_output_tokens": 16000}
ESTIMATE_LIMIT = 300_000_000
PAUSE_EVERY, PAUSE_MAX = 1800, 6 * 3600


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(line: str) -> None:
    print(time.strftime("%m-%d %H:%M:%S ") + line, flush=True)


def tokens_of(rec: Path) -> int:
    n = 0
    p = rec / "calls.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            r = json.loads(line)
            n += int(r.get("server_in") or 0) + int(r.get("server_out") or 0)
    return n


def costs_of(rec: Path, prices: COST.Prices) -> tuple[float, float]:
    """(program cost, cost by the service's counts), both in the shown unit."""
    prog = serv = 0
    p = rec / "calls.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            c = json.loads(line)
            if c["kind"] in ("executor", "summary"):
                prog += int(c["units"])
                serv += prices.cost(MODEL, int(c.get("server_in") or 0), int(c.get("server_out") or 0))
    return float(COST.shown(prog)), float(COST.shown(serv))


def row_of(res: dict, prices: COST.Prices) -> dict:
    rec = RUN.RECORDS / res["batch"] / res["run"]
    rel = res.get("relay") or {}
    c = rel.get("counts") or {}
    tf = rel.get("team_functions") or {}
    prog, serv = costs_of(rec, prices)
    lost = bool(res.get("error") or res.get("timeout") or res.get("runner_exit") not in (0,) or c.get("lost_calls"))
    return {"run": res["run"], "batch": res["batch"], "task": res["task"], "tokens": tokens_of(rec), "lost": lost,
            "success": res.get("success"), "psr": res.get("psr"), "rounds": res.get("rounds"), "cost": prog, "server_cost": serv,
            "links": c.get("links", 0), "link_tokens": c.get("link_tokens", 0), "links_delivered": c.get("links_delivered", 0),
            "intercepts": c.get("complete_intercepted", 0), "completes": c.get("completes", 0), "reminders": c.get("reminders", 0),
            "reminder_tokens": c.get("reminder_tokens", 0), "fallbacks": tf.get("fallbacks", 0), "fallback_kinds": tf.get("fallback_kinds", {}),
            "branches": tf.get("branches", {}), "critical": [x for x in res.get("server_log_denials") or [] if "sealed" in x],
            "warnings": len(res.get("server_log_denials") or []), "seconds": res.get("seconds")}


class Driver:
    def __init__(self, parallel: int, complete=None):
        OUT.mkdir(parents=True, exist_ok=True)
        self.path = OUT / "state.json"
        self.lock = threading.RLock()
        self.prices = COST.load()
        self.parallel = parallel
        self.complete = complete
        m = SCORE.manifest()
        self.tasks = E.task_ids(m)
        if self.path.exists():
            self.state = json.loads(self.path.read_text())
        else:
            self.state = {"started": now(), "settings": E.SETTINGS, "tasks": self.tasks,
                          "codes": {str(t): c for t, c in E.codes_for(self.tasks).items()}, "runs": [], "used": 0, "C": {},
                          "combos": {"p0": {"sources": AWP.pi0_sources(), "parent": None, "status": "first parent"}},
                          "frontier": ["p0"], "history": [], "failure_classes": {}, "stopped": None, "finished": False,
                          "no_change_in_a_row": 0, "norun_in_a_row": 0, "void_in_a_row": 0, "evolver": {"input_tokens": 0, "output_tokens": 0, "calls": 0},
                          "classifier": {"tokens": 0, "calls": 0}}
            self.adopt()
            self.save()
        self.s = self.state["settings"]
        self.codes = {int(t): c for t, c in self.state["codes"].items()}

    # ------------------------------------------------------------------ state
    def save(self) -> None:
        with self.lock:
            self.state["updated"] = now()
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.state, indent=1))
            os.replace(tmp, self.path)

    def rows(self, combo: str, phase: str | None = None) -> list[dict]:
        return [r for r in self.state["runs"] if r["combo"] == combo and not r["lost"] and (phase is None or r["phase"] == phase)]

    def C(self) -> dict[int, float]:
        return {int(t): v for t, v in self.state["C"].items()}

    def adopt(self) -> None:
        """The baseline's pi_0 runs (and the smoke run, also pi_0) and the 24 runs of pi0_verify: taken over, not
        counted under the allowance."""
        from aw_report import load_run

        took = 0
        for path, phase_in, group, combo, phase in ((ROOT / "outputs/aw_baseline/state.json", ("baseline", "smoke"), "pi0", "p0", "C"),
                                                    (ROOT / "outputs/aw_verify/state.json", ("verify",), "pi0_verify", "control", "control")):
            s = json.loads(path.read_text())
            for r in s["runs"]:
                if r["phase"] not in phase_in or r["group"] != group or r["lost"]:
                    continue
                lr = load_run(r.get("batch", "aw-baseline"), r["run"])
                self.state["runs"].append({"phase": phase, "combo": combo, "rep": r["rep"] if r["phase"] != "smoke" else 9, "adopted": True,
                                           "run": r["run"], "batch": r.get("batch", "aw-baseline"), "task": r["task"], "tokens": r["tokens"],
                                           "lost": False, "success": lr["success"], "psr": lr["psr"], "rounds": lr["rounds"], "cost": lr["cost"],
                                           "server_cost": lr["server_cost"], "links": 0, "link_tokens": 0, "links_delivered": 0,
                                           "intercepts": 0, "completes": 0, "reminders": 0, "reminder_tokens": 0, "fallbacks": 0,
                                           "fallback_kinds": {}, "branches": {}, "critical": [], "warnings": lr["warnings"]})
                took += 1
        self.state["adopted"] = took

    # ------------------------------------------------------------------ runs
    def one(self, job: dict) -> dict:
        combo, task, phase, rep = job["combo"], job["task"], job["phase"], job["rep"]
        if combo == "control":
            res = RUN.run_one(batch="aw-e12-control", task=task, group="pi0_verify", cost_limit=self.s["big_limit"], rep=rep, model=MODEL)
        else:
            src = self.state["combos"][combo]["sources"]
            limit = self.s["big_limit"] if phase == "C" else round(self.s["cost_factor"] * self.C()[task], 4)  # the ledger takes at most four decimals
            res = RUN.run_one(batch=f"aw-e12-{combo}", task=task, group="e12", cost_limit=limit, rep=rep, model=MODEL,
                              team_functions=src, label=combo)
        row = {"phase": phase, "combo": combo, "rep": rep, **row_of(res, self.prices)}
        with self.lock:
            self.state["runs"].append(row)
            self.state["used"] += row["tokens"]
            self.save()
        log("RESULT " + json.dumps({k: row[k] for k in ("phase", "combo", "task", "rep", "run", "tokens", "lost", "success", "psr", "rounds", "cost", "links", "intercepts", "reminders", "fallbacks")}))
        return row

    def done(self, job: dict) -> bool:
        return any(r["combo"] == job["combo"] and r["task"] == job["task"] and r["phase"] == job["phase"] and r["rep"] == job["rep"] and not r["lost"]
                   for r in self.state["runs"])

    def largest(self) -> int:
        return max([r["tokens"] for r in self.state["runs"] if not r.get("adopted")] or [1_500_000])

    def probe(self) -> bool:
        try:
            body = {"model": MODEL, "messages": [{"role": "user", "content": "Reply with: ok"}], "max_tokens": 20}
            req = urllib.request.Request(os.environ["OPENAI_BASE_URL"].rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                         method="POST", headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]})
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=120) as r:
                d = json.loads(r.read())
            return bool((d.get("choices") or [{}])[0].get("message"))
        except Exception:
            return False

    def pool(self, jobs: list[dict]) -> str:
        """Run the jobs not done yet; a lost run is run again. Returns a stop reason or ''."""
        queue = [j for j in jobs if not self.done(j)]
        lost_in_row = 0
        errors_in_row = 0   # the driver's own errors (a run that raised before it could run): never paused and retried
        with ThreadPoolExecutor(self.parallel) as ex:
            running: dict = {}
            while queue or running:
                while queue and len(running) < self.parallel and not self.state.get("stopped"):
                    if self.used() + self.largest() * (len(running) + 1) > self.s["max_tokens"]:
                        if not running:
                            self.state["stopped"] = "token allowance"
                            self.save()
                        break
                    j = queue.pop(0)
                    running[ex.submit(self.one, j)] = j
                if not running:
                    break
                fin, _ = wait(list(running), return_when=FIRST_COMPLETED)
                for f in fin:
                    j = running.pop(f)
                    try:
                        row = f.result()
                    except Exception as e:
                        log(f"ERROR {j}: {type(e).__name__}: {e}")
                        row = {"lost": True, "critical": [], "error": True}
                        errors_in_row += 1
                        if errors_in_row >= 3 and not self.state.get("stopped"):
                            self.state["stopped"] = f"three runs in a row raised in the driver ({type(e).__name__}): cannot be retried"
                            self.save()
                    else:
                        errors_in_row = 0
                    if row.get("critical"):
                        self.state["stopped"] = f"CRITICAL in {row.get('run')}"
                        self.save()
                    if row["lost"]:
                        lost_in_row += 1
                        queue.insert(0, j)
                    else:
                        lost_in_row = 0
                if lost_in_row >= 3 and not self.state.get("stopped"):
                    log("PAUSE three runs in a row lost: probing the model every 30 minutes")
                    t0 = time.time()
                    while not self.probe():
                        if time.time() - t0 > PAUSE_MAX:
                            self.state["stopped"] = "runs failed in a row and the model did not come back within 6 hours"
                            self.save()
                            break
                        time.sleep(PAUSE_EVERY)
                    self.state.setdefault("pauses", []).append({"from": t0, "to": time.time()})
                    self.save()
                    lost_in_row = 0
                if self.state.get("stopped"):
                    queue = []
        return self.state.get("stopped") or ""

    def used(self) -> int:
        ev, cl = self.state["evolver"], self.state["classifier"]
        return int(self.state["used"]) + int(ev["input_tokens"]) + int(ev["output_tokens"]) + int(cl["tokens"])

    # ------------------------------------------------------------------ failure classes
    def classify(self, rows: list[dict]) -> dict[str, int]:
        import aw_analyze as AN
        import aw_classify_failures as CL

        fc = self.state["failure_classes"]
        todo = [r for r in rows if not r["success"] and r["run"] not in fc]

        def one(r: dict) -> None:
            d = RUN.RECORDS / r["batch"] / r["run"]
            try:
                info, acts = AN.one_run(d)
                tdef = json.loads((d / "trajectory.json").read_text())["task_definition"]
                res, pi, po = CL.ask(CL.digest(info, acts, tdef))
                cls = res.get("class") if res.get("class") in CL.CLASSES else "other"
            except Exception as e:  # noqa: BLE001 - recorded as unclassified
                cls, pi, po = "unclassified", 0, 0
                log(f"classification failed for {r['run']}: {type(e).__name__}")
            with self.lock:
                fc[r["run"]] = cls
                self.state["classifier"]["tokens"] += int(pi) + int(po)
                self.state["classifier"]["calls"] += 1
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(one, todo))
        self.save()
        out: dict[str, int] = {}
        for r in rows:
            if not r["success"]:
                k = fc.get(r["run"], "unclassified")
                out[k] = out.get(k, 0) + 1
        return out

    # ------------------------------------------------------------------ setup
    def setup(self) -> str:
        jobs = []
        for t in self.tasks:
            have = sum(1 for r in self.state["runs"] if r["combo"] == "p0" and r["task"] == t and r.get("adopted"))
            for rep in range(max(0, self.s["c_runs"] - have)):
                jobs.append({"combo": "p0", "task": t, "phase": "C", "rep": rep})
        for t in self.tasks:
            have = sum(1 for r in self.state["runs"] if r["combo"] == "control" and r["task"] == t and r.get("adopted"))
            if have == 0:
                for rep in range(self.s["control_runs"]):
                    jobs.append({"combo": "control", "task": t, "phase": "control", "rep": rep})
        jobs.sort(key=lambda j: (j["rep"], self.codes[j["task"]], j["combo"]))
        stop = self.pool(jobs)
        if stop:
            return stop
        C = {}
        for t in self.tasks:
            cs = [r["cost"] for r in self.rows("p0") if r["task"] == t]
            C[str(t)] = round(sum(cs) / len(cs), 1)
        self.state["C"] = C
        self.state["combos"]["p0"]["classes"] = self.classify(self.rows("p0"))
        self.state["setup_done"] = now()
        self.save()
        return ""

    # ------------------------------------------------------------------ evolver
    def history_text(self) -> str:
        C = self.C()
        parent = self.state["frontier"][-1]
        parts = []
        p0 = self.rows("p0")
        parts.append("## The first parent's runs (pi_0: complete ends at once, no links, no notes)\n\n"
                     + json.dumps(E.summary(p0, C)) + "\nfailure classes of its failed runs: " + json.dumps(self.state["combos"]["p0"].get("classes", {}))
                     + "\n\n" + E.figures_table(p0, self.codes, C))
        hist = self.state["history"]
        for i, g in enumerate(hist):
            cid = g["generation"]
            rows = self.rows(cid)
            head = f"## Generation {cid} (parent {g['parent']}): changed {', '.join(g.get('changed') or []) or 'nothing'}\n\noutcome: {g.get('outcome')}"
            body = ""
            if rows:
                body = ("\n" + json.dumps(E.summary(rows, C)) + "\nfailure classes of its failed runs: " + json.dumps(g.get("classes", {}))
                        + "\nfallback kinds: " + json.dumps(g.get("fallback_kinds", {})) + "\n\n" + E.figures_table(rows, self.codes, C))
            code = ""
            if i >= len(hist) - 6:
                code = "\n\n" + "\n\n".join(f"```python\n{self.state['combos'][cid]['sources'][fn]}```" for fn in g.get("changed") or [] if cid in self.state["combos"])
            parts.append(head + body + code)
        cur = self.state["combos"][parent]["sources"]
        parts.append(f"## The current parent: {parent}\n\n" + "\n\n".join(f"```python\n{cur[fn]}```" for fn in AWP.FUNCTIONS))
        return "\n\n".join(parts)

    def leaks(self, text: str) -> list[str]:
        """What may not reach the evolver: task names, role names, the game's item and creature words."""
        import re

        bad = []
        low = text.lower()
        for t in self.tasks:
            key = SCORE.task_files(t)[3]
            if key.lower() in low:
                bad.append(f"task name {key}")
        for w in sorted(self.vocab):
            if len(w) >= 5 and re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", low):
                bad.append(f"word {w}")
        return bad

    def ask(self, messages: list[dict]) -> str:
        for k in range(3):
            text, i, o = self.complete(messages)
            with self.lock:
                ev = self.state["evolver"]
                ev["input_tokens"] += int(i)
                ev["output_tokens"] += int(o)
                ev["calls"] += 1
                self.save()
            if (text or "").strip():
                return text
            log("the evolver's reply was empty: asked again")
        return ""

    # ------------------------------------------------------------------ a generation
    def generation(self) -> dict:
        st = self.state
        n = len(st["history"]) + 1
        cid = f"g{n:02d}"
        parent = st["frontier"][-1]
        gdir = OUT / "generations" / cid
        gdir.mkdir(parents=True, exist_ok=True)
        rec = st.get("pending") or {"generation": cid, "parent": parent, "started": now()}
        st["pending"] = rec
        self.save()
        if cid not in st["combos"]:
            system = E.interface_text(self.s)
            user = self.history_text() + "\n\nWrite the next proposal."
            bad = self.leaks(system + user)
            if bad:
                raise SystemExit(f"the evolver's input would hold {bad[:5]}: not sent")
            (gdir / "request.json").write_text(json.dumps({"system": system, "user": user}, indent=1))
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            sources = None
            for attempt in (1, 2):
                reply = self.ask(msgs)
                (gdir / f"reply_{attempt}.md").write_text(reply)
                props, problems = E.parse_proposal(reply)
                if not problems:
                    psrc = st["combos"][parent]["sources"]
                    changed = [fn for fn in props if props[fn].strip() != psrc[fn].strip()]
                    if not changed:
                        problems.append("no function differs from the parent's")
                    if len(changed) > self.s["max_changed"]:
                        problems.append(f"{len(changed)} functions changed; at most {self.s['max_changed']}")
                    for fn in changed:
                        rule = self.state.get("terms_rule") or {}
                        new = rule and int(cid[1:]) >= int(rule["complete_names_from"][1:])
                        problems += AWP.function_problems(fn, props[fn], self.terms if new else self.vocab)
                    if not problems:
                        cand = {**psrc, **{fn: props[fn] for fn in changed}}
                        samples = self.samples(parent)
                        tp, tried = E.trial(cand, changed, samples, OUT / "trial" / cid)
                        rec["trial"] = {"tried": tried, "problems": tp}
                        problems += tp
                    if not problems:
                        sources = cand
                        rec["changed"] = changed
                        break
                rec.setdefault("returned", []).append(problems)
                (gdir / f"problems_{attempt}.json").write_text(json.dumps(problems, indent=1))
                msgs = msgs + [{"role": "assistant", "content": reply},
                               {"role": "user", "content": "The proposal was not written. Problems:\n- " + "\n- ".join(problems[:30]) + "\nGive a corrected proposal."}]
            if sources is None:
                rec["outcome"] = "dropped: the proposal was not valid after its one return"
                return self.close(rec, kind="norun")
            st["combos"][cid] = {"sources": sources, "parent": parent, "status": "gate 1"}
            for fn in rec["changed"]:
                (gdir / f"{fn}.py").write_text(sources[fn])
            self.save()
        rec.setdefault("changed", [fn for fn in AWP.FUNCTIONS if st["combos"][cid]["sources"][fn] != st["combos"][parent]["sources"][fn]])
        order = sorted(self.tasks, key=lambda t: self.codes[t])
        stop = self.pool([{"combo": cid, "task": t, "phase": "gate", "rep": 0} for t in order])
        if stop:
            return rec
        prow = self.rows(parent)
        g1rows = [r for r in self.rows(cid) if r["rep"] == 0]
        j1 = E.gate_sr_psr(g1rows, prow)
        rec["gate1"] = {**j1, "passed": bool(j1["sr_diff"] is not None and j1["sr_diff"] > self.s["gate1_sr"] + 1e-12
                                               and j1["psr_diff"] is not None and j1["psr_diff"] >= -self.s["gate1_psr_drop"] - 1e-12)}
        if rec["gate1"]["passed"]:
            stop = self.pool([{"combo": cid, "task": t, "phase": "gate", "rep": 1} for t in order])
            if stop:
                return rec
            rows = self.rows(cid)
            j2 = E.gate_sr_psr(rows, prow)
            rec["gate2"] = {**j2, "passed": bool(j2["sr_diff"] is not None and j2["sr_diff"] > self.s["gate2_sr"] + 1e-12)}
            if rec["gate2"]["passed"]:
                C = self.C()
                mine = E.mean([E.mean([r["cost"] / C[t] for r in rows if r["task"] == t]) for t in self.tasks])
                base = E.mean([E.mean([r["cost"] / C[t] for r in prow if r["task"] == t]) for t in self.tasks])
                rec["cost_check"] = {"candidate": round(mine, 4), "parent": round(base, 4), "slack": self.s["cost_slack"],
                                     "passed": bool(mine <= base * (1 + self.s["cost_slack"]) + 1e-12)}
        rows = self.rows(cid)
        hits: dict[str, dict[str, int]] = {}
        for r in rows:
            for fn, h in (r.get("branches") or {}).items():
                for m, k in h.items():
                    hits.setdefault(fn, {})[m] = hits.setdefault(fn, {}).get(m, 0) + k
        never = E.unexecuted(st["combos"][cid]["sources"], hits)
        rec["branches"] = hits
        rec["classes"] = self.classify(rows)
        fk: dict[str, int] = {}
        for r in rows:
            for k, v in (r.get("fallback_kinds") or {}).items():
                fk[k] = fk.get(k, 0) + v
        rec["fallback_kinds"] = fk
        rec["summary"] = E.summary(rows, self.C())
        if never:
            rec["branches_never_executed"] = never
            rec["outcome"] = "void: blocks no call of its runs executed: " + "; ".join(f"{fn}: {', '.join(v)}" for fn, v in never.items())
            st["combos"][cid]["status"] = rec["outcome"]
            return self.close(rec, kind="void")
        if not rec["gate1"]["passed"]:
            rec["outcome"] = (f"eliminated in gate 1: success rate {rec['gate1']['sr_diff']:+.3f} against the parent (needed above {self.s['gate1_sr']}), "
                              f"partial success {rec['gate1']['psr_diff']:+.3f} (at most {self.s['gate1_psr_drop']} below)")
        elif not rec["gate2"]["passed"]:
            rec["outcome"] = f"not accepted in gate 2: success rate over both runs {rec['gate2']['sr_diff']:+.3f} against the parent (needed above {self.s['gate2_sr']})"
        elif not rec["cost_check"]["passed"]:
            rec["outcome"] = (f"accepted in gate 2; cost check failed: mean cost/C {rec['cost_check']['candidate']} against the parent's "
                              f"{rec['cost_check']['parent']} (at most {self.s['cost_slack']:.0%} above): not a parent")
        else:
            rec["outcome"] = "accepted: the new parent"
            st["frontier"].append(cid)
        st["combos"][cid]["status"] = rec["outcome"]
        return self.close(rec, kind="accepted" if rec["outcome"].startswith("accepted: the new") else "kept")

    def close(self, rec: dict, kind: str) -> dict:
        st = self.state
        rec["finished"] = now()
        rec["kind"] = kind
        st["history"].append(rec)
        st.pop("pending", None)
        st["norun_in_a_row"] = st["norun_in_a_row"] + 1 if kind == "norun" else 0
        st["void_in_a_row"] = st["void_in_a_row"] + 1 if kind == "void" else 0
        if kind == "accepted":
            st["no_change_in_a_row"] = 0
        elif kind == "kept":
            st["no_change_in_a_row"] += 1
        if st["no_change_in_a_row"] >= self.s["patience"]:
            st["stopped"] = f"{self.s['patience']} generations in a row left the frontier as it was"
        elif st["norun_in_a_row"] >= self.s["norun_patience"]:
            st["stopped"] = f"{self.s['norun_patience']} generations in a row were dropped before any run"
        elif st["void_in_a_row"] >= self.s["void_patience"]:
            st["stopped"] = f"{self.s['void_patience']} generations in a row were void after their runs"
        (OUT / "generations" / rec["generation"] / "generation.json").write_text(json.dumps(rec, indent=1))
        self.save()
        log("GENERATION " + json.dumps({k: rec.get(k) for k in ("generation", "parent", "changed", "outcome", "gate1", "gate2", "cost_check", "summary")}))
        return rec

    def samples(self, parent: str) -> list[dict]:
        out = []
        for combo in dict.fromkeys([parent, "p0"]):
            for r in self.rows(combo):
                p = RUN.RECORDS / r["batch"] / r["run"] / AWP.SAMPLES
                if p.exists():
                    out += [json.loads(x) for x in p.read_text().splitlines()]
            if len(out) > 600:
                break
        return out


def estimate(d: Driver) -> dict:
    per_run = 600_000
    setup = sum(1 for t in d.tasks for _ in range(max(0, 2 - sum(1 for r in d.state["runs"] if r["combo"] == "p0" and r["task"] == t))))
    control = sum(2 for t in d.tasks if not any(r["combo"] == "control" and r["task"] == t for r in d.state["runs"]))
    gens, gate2_share = 8, 0.3
    runs = setup + control + gens * 30 * (1 + gate2_share)
    tokens = runs * per_run + gens * (150_000 + 200_000)
    return {"setup_runs": setup, "control_runs": control, "generations_assumed": gens, "gate2_share_assumed": gate2_share,
            "runs": int(runs), "tokens_per_run_assumed": per_run, "tokens": int(tokens), "range": [int(tokens * 0.7), int(tokens * 1.35)]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    load_env()
    if a.status:
        s = json.loads((OUT / "state.json").read_text())
        print(json.dumps({"used": s["used"], "evolver": s["evolver"], "classifier": s["classifier"], "runs": len(s["runs"]),
                          "generations": [(g["generation"], g.get("kind"), g.get("outcome")) for g in s["history"]],
                          "frontier": s["frontier"], "stopped": s["stopped"], "finished": s["finished"]}, indent=1))
        return 0
    from survival.lh.backends import evolver_complete

    complete = evolver_complete(OUT / "evolver_ledger.jsonl", prices=COST.load(), overrides=EVOLVER)
    d = Driver(a.parallel, complete)
    import yaml  # noqa: F401
    from survival import aw_score as S

    d.vocab = AWP.vocabulary(ROOT / "runtime/agentworld/app/packages/server/data", [S.task_files(t)[0] for t in d.tasks])
    # the proposals' term check, from 2026-12-27 (g06 on): complete names only (docs/AGENTWORLD.md section 9.4);
    # the check of the evolver's own input keeps the word list above
    d.terms = AWP.name_terms(ROOT / "runtime/agentworld/app/packages/server/data", [S.task_files(t)[0] for t in d.tasks],
                             ROOT / "runtime/agentworld/app/packages/common/network/modules.ts")
    if not d.state.get("terms_rule"):
        nxt = 1 + max([int(h["generation"][1:]) for h in d.state["history"]] or [0])
        if d.state.get("pending"):
            nxt = int(d.state["pending"]["generation"][1:]) + (1 if d.state["pending"].get("changed") else 0)
        d.state["terms_rule"] = {"complete_names_from": f"g{nxt:02d}", "set": now()}
        d.save()
    est = estimate(d)
    d.state["estimate"] = d.state.get("estimate") or est
    log("ESTIMATE " + json.dumps(est))
    if a.estimate:
        return 0
    if est["tokens"] > ESTIMATE_LIMIT and not d.state.get("estimate_approved"):
        log("the estimate is above 3e8 tokens: not started (the user decides)")
        return 3
    bad = LOCK.check()
    if bad:
        log(f"the runtime does not match the lock: {bad[:3]}")
        return 2
    d.state["pid"], d.state["log"] = os.getpid(), str(ROOT / "outputs" / "aw_e12.log")
    d.save()
    if d.state.get("stopped"):
        log(f"STOPPED earlier: {d.state['stopped']}")
        return 0
    if not d.state.get("setup_done"):
        stop = d.setup()
        if stop:
            log(f"STOPPED in the setup: {stop}")
            return 0
        log("SETUP " + json.dumps({"C": d.state["C"], "p0": E.summary(d.rows("p0"), d.C()), "classes": d.state["combos"]["p0"].get("classes")}))
    while not d.state.get("stopped"):
        d.generation()
    d.state["finished"] = True
    d.save()
    log(f"END stopped={d.state['stopped']} used={d.used()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
