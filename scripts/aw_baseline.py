#!/usr/bin/env python3
"""AgentWorld: smoke run, then the baseline (user decision 2026-12-25; docs/AGENTWORLD.md section 6).

Smoke: one evolution task outside the baseline's 8 (the smallest number: task 1), group pi0 (broadcast), 3 agents,
executor claude-sonnet-5-5, window 32,768, cost limit 1e9. It must show: the service takes "a tool call is required,
one at a time" (no call lost, no reply with more than one tool call), the cost book, the chat router (when the agents
chat), the early-stop check and the final scoring. If it does not pass, the batch stops and reports.

Baseline: the split's 8 baseline tasks x 3 groups x 3 repetitions, cost limit 1e9 (not reached):
    none        no management, broadcast chat
    pi0         pi_0, broadcast chat (its mean cost is C)
    pi0_nocomm  pi_0, communication cut (upstream --no-communication)
Runs alternate: repetition-major, then task, then group, so that a change of the service over time does not fall on
one group. A run that lost a model call (the service failed every try) or ended in an error is run again (same task,
group, repetition); the lost one is kept on record and its tokens count.

Token allowance (user decision): 1e8 tokens for smoke + baseline, the service's counts (input + output, summaries
included). A run does not start when the tokens used plus the largest run seen so far (1.5M before any) would pass it.
Stops only for: a failed smoke run, a CRITICAL breach, the allowance, three runs in a row lost.

    nohup .venv/bin/python scripts/aw_baseline.py --out outputs/aw_baseline --parallel 6 > outputs/aw_baseline.log 2>&1 &
    .venv/bin/python scripts/aw_baseline.py --out outputs/aw_baseline --status
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from survival import aw_lock as LOCK  # noqa: E402
from survival import aw_run as RUN  # noqa: E402
from survival import aw_score as SCORE  # noqa: E402

MODEL = "claude-sonnet-5-5"
COST_LIMIT = 1e9
GROUPS = ("none", "pi0", "pi0_nocomm")
REPS = 3
ALLOWANCE = 100_000_000
FIRST_GUESS = 1_500_000


def tokens_of(res: dict) -> int:
    """The service's token counts of a run (executor and summary calls), from its call records."""
    p = RUN.RECORDS / res["batch"] / res["run"] / "calls.jsonl"
    n = 0
    if p.exists():
        for line in p.read_text().splitlines():
            r = json.loads(line)
            n += int(r.get("server_in") or 0) + int(r.get("server_out") or 0)
    return n


def lost(res: dict) -> bool:
    rel = res.get("relay") or {}
    return bool(res.get("error") or res.get("timeout") or res.get("runner_exit") not in (0,) or
                (rel.get("counts") or {}).get("lost_calls"))


def critical(res: dict) -> list[str]:
    """Breach lines: the agents have no shell here; a refusal in the server's or runner's log is a WARNING, a
    refused read of the sealed directories a CRITICAL."""
    return [x for x in res.get("server_log_denials") or [] if "sealed" in x]


class Batch:
    def __init__(self, out: Path, parallel: int):
        self.out, self.parallel = out, parallel
        self.state_path = out / "state.json"
        self.lock = threading.Lock()
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"runs": [], "used": 0, "stopped": None}

    def save(self) -> None:
        self.state["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        os.replace(tmp, self.state_path)

    def log(self, line: str) -> None:
        print(time.strftime("%H:%M:%S ") + line, flush=True)

    def largest(self) -> int:
        return max([r["tokens"] for r in self.state["runs"]] or [FIRST_GUESS])

    def done(self, phase: str, task: int, group: str, rep: int) -> bool:
        return any(r["phase"] == phase and r["task"] == task and r["group"] == group and r["rep"] == rep and not r["lost"]
                   for r in self.state["runs"])

    def one(self, phase: str, task: int, group: str, rep: int) -> dict:
        res = RUN.run_one(batch=f"aw-{phase}", task=task, group=group, cost_limit=COST_LIMIT, rep=rep, model=MODEL)
        n = tokens_of(res)
        row = {"phase": phase, "batch": res["batch"], "task": task, "group": group, "rep": rep, "run": res["run"], "tokens": n, "lost": lost(res),
               "success": res.get("success"), "psr": res.get("psr"), "rounds": res.get("rounds"), "seconds": res.get("seconds"),
               "critical": critical(res), "warnings": len(res.get("server_log_denials") or [])}
        with self.lock:
            self.state["runs"].append(row)
            self.state["used"] += n
            self.save()
        self.log(f"RESULT {json.dumps(row)}")
        return row

    def smoke(self) -> bool:
        m = SCORE.manifest()
        task = min(set(m["evo"]) - set(m["baseline_8"]))
        if any(r["phase"] == "smoke" and not r["lost"] for r in self.state["runs"]):
            self.log("smoke already passed")
            return True
        row = self.one("smoke", task, "pi0", 0)
        res = json.loads((RUN.RECORDS / "aw-smoke" / row["run"] / "result.json").read_text())
        rel = res.get("relay") or {}
        c = rel.get("counts") or {}
        checks = {"runner ended normally": res.get("runner_exit") == 0 and not res.get("error"),
                  "calls made, none lost": c.get("calls", 0) > 0 and c.get("lost_calls", 1) == 0,
                  "one tool call per reply": c.get("multi_tool_calls", 1) == 0,
                  "cost book = call records": _book_matches(res),
                  "early-stop checks made": c.get("checks", 0) >= 1,
                  "final scoring made": res.get("success") is not None,
                  # every chat action reached the router; a transfer sends its own notice through it too (upstream)
                  "chats went through the router": res.get("chat_actions", 0) <= c.get("chats", -1) <= res.get("chat_actions", 0) + res.get("transfer_actions", 0),
                  "no breach line": not row["critical"]}
        self.state["smoke"] = {"task": task, "run": row["run"], "checks": checks, "counts": c}
        self.save()
        self.log("SMOKE " + json.dumps(checks))
        if not all(checks.values()):
            self.state["stopped"] = "smoke did not pass"
            self.save()
            return False
        return True

    def baseline(self, phase: str = "baseline", groups: tuple = GROUPS) -> None:
        m = SCORE.manifest()
        jobs = [(t, g, r) for r in range(REPS) for t in m["baseline_8"] for g in groups]
        queue = [j for j in jobs if not self.done(phase, *j)]
        lost_in_row = 0
        with ThreadPoolExecutor(self.parallel) as ex:
            running: dict = {}
            while queue or running:
                while queue and len(running) < self.parallel and not self.state.get("stopped"):
                    if self.state["used"] + self.largest() * (len(running) + 1) > ALLOWANCE:
                        if not running:
                            self.state["stopped"] = "token allowance"
                            self.save()
                        break
                    j = queue.pop(0)
                    running[ex.submit(self.one, phase, *j)] = j
                if not running:
                    break
                fin, _ = wait(list(running), return_when=FIRST_COMPLETED)
                for f in fin:
                    j = running.pop(f)
                    try:
                        row = f.result()
                    except Exception as e:                  # the run did not even produce a record
                        self.log(f"ERROR {j}: {type(e).__name__}: {e}")
                        row = {"lost": True, "critical": []}
                    if row.get("critical"):
                        self.state["stopped"] = f"CRITICAL in {row.get('run')}"
                        self.save()
                    if row["lost"]:
                        lost_in_row += 1
                        queue.insert(0, j)
                        if lost_in_row >= 3:
                            self.state["stopped"] = "three runs in a row lost"
                            self.save()
                    else:
                        lost_in_row = 0
                if self.state.get("stopped"):
                    queue = []
        if not self.state.get("stopped"):
            self.state["finished"] = True
            self.save()


def _book_matches(res: dict) -> bool:
    p = RUN.RECORDS / res["batch"] / res["run"] / "calls.jsonl"
    rows = [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
    return sum(r.get("units", 0) for r in rows if r["kind"] in ("executor", "summary")) == (res.get("relay") or {}).get("cost_units")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    b = Batch(out, a.parallel)
    if a.status:
        s = b.state
        print(json.dumps({"used": s["used"], "runs": len(s["runs"]), "lost": sum(r["lost"] for r in s["runs"]),
                          "stopped": s.get("stopped"), "finished": s.get("finished"), "smoke": s.get("smoke")}, indent=1))
        return 0
    bad = LOCK.check()
    if bad:
        b.log(f"the runtime does not match the lock: {bad[:3]}")
        return 2
    b.state["pid"], b.state["log"] = os.getpid(), str(out.parent / (out.name + ".log"))
    b.state["stopped"] = None
    b.save()
    if not b.smoke():
        b.log("STOPPED: smoke did not pass")
        return 1
    b.baseline()
    b.log(f"END stopped={b.state.get('stopped')} finished={b.state.get('finished')} used={b.state['used']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
