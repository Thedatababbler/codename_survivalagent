#!/usr/bin/env python3
"""AgentWorld e12 test (user decision 2026-12-28; docs/AGENTWORLD.md section 9.6).

Frozen before any run (``configs/aw_e12_test.json``, committed): the 30 sealed test tasks plus one variant each
(``scripts/aw_test_variants.py``, seed 1227), 60 tasks; four groups, 2 runs per task and group:
  p0       pi_0 broadcast, cost limit 1e9 (its mean program cost per task is that task's C)
  g02      e12's final version, 3 x C
  control  the human control "pi0_verify", 3 x C
  g06      e12's g06 (did not pass gate 2; for reference only), 3 x C
Executor claude-sonnet-5-5, the rest as e12. Allowance 4.6e8 tokens (the runs' service counts and the failure
classifier's). Order: pi_0's runs first (they give C), then the three other groups interleaved by task. Stops only
for: a CRITICAL breach, the allowance, runs failing in a row that cannot be retried. Then the failed runs of all four
groups are classified (the classifier of e12) and the driver ends; it starts nothing else.

    setsid nohup bash scripts/aw_e12_test_supervise.sh >> outputs/aw_e12_test_supervisor.log 2>&1 &
    .venv/bin/python scripts/aw_e12_test.py --status
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import aw_e12 as E12  # noqa: E402
from adamas_unit.model import load_env  # noqa: E402
from survival import aw_lock as LOCK  # noqa: E402
from survival import aw_run as RUN  # noqa: E402
from survival import aw_score as SCORE  # noqa: E402
from survival import cost as COST  # noqa: E402

OUT = ROOT / "outputs" / "aw_e12_test"
CONFIG = ROOT / "configs" / "aw_e12_test.json"
MODEL = E12.MODEL


def sha(x: object) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def build_config() -> dict:
    """The frozen design. Sources of g02, g06 and pi_0 are copied from e12's state."""
    m = SCORE.manifest()
    tv = json.loads((SCORE.SPLIT / "test_variants.json").read_text())["variants"]
    tasks = sorted(m["test"]) + sorted(int(n) for n in tv)
    e12 = json.loads((ROOT / "outputs/aw_e12/state.json").read_text())
    groups = {
        "p0": {"run_as": "e12", "sources": e12["combos"]["p0"]["sources"], "limit": "big", "method": "pi_0 broadcast: complete ends at once, no forwarding, no reminder; limit 1e9 (gives C)"},
        "g02": {"run_as": "e12", "sources": e12["combos"]["g02"]["sources"], "limit": "3C", "method": "e12 final: holds the first complete while cost < 46% of the limit; reminder on turn 1 only; limit 3xC"},
        "control": {"run_as": "pi0_verify", "sources": None, "limit": "3C", "method": "human control: first complete answered with own inventory and the goal text; limit 3xC"},
        "g06": {"run_as": "e12", "sources": e12["combos"]["g06"]["sources"], "limit": "3C", "reference_only": True,
                "method": "e12 g06 (did not pass gate 2; reference only): g02 + forwards the first 100 chars of a craft/transfer result to teammates while cost < 55%; limit 3xC"},
    }
    cfg = {"decided": "2026-12-28", "doc": "docs/AGENTWORLD.md section 9.6", "model": MODEL, "tasks": tasks,
           "main_tasks": sorted(m["test"]), "variant_rule": "scripts/aw_test_variants.py (seed 1227)", "reps": 2,
           "big_limit": E12.E.SETTINGS["big_limit"], "cost_factor": 3, "max_tokens": 460_000_000, "parallel": 8, "groups": groups}
    cfg["sources_sha256"] = {g: sha(v["sources"]) for g, v in groups.items() if v["sources"]}
    return cfg


class TestDriver(E12.Driver):
    def __init__(self, parallel: int, cfg: dict):
        OUT.mkdir(parents=True, exist_ok=True)
        self.path = OUT / "state.json"
        self.lock = threading.RLock()
        self.prices = COST.load()
        self.parallel = parallel
        self.cfg = cfg
        self.tasks = cfg["tasks"]
        if self.path.exists():
            self.state = json.loads(self.path.read_text())
            assert self.state["config_sha256"] == sha(cfg), "the frozen design changed"
        else:
            self.state = {"started": E12.now(), "config_sha256": sha(cfg), "runs": [], "used": 0, "C": {},
                          "failure_classes": {}, "stopped": None, "finished": False,
                          "evolver": {"input_tokens": 0, "output_tokens": 0, "calls": 0}, "classifier": {"tokens": 0, "calls": 0}}
            self.save()
        self.s = {"max_tokens": cfg["max_tokens"], "big_limit": cfg["big_limit"], "cost_factor": cfg["cost_factor"]}

    def one(self, job: dict) -> dict:
        combo, task, rep = job["combo"], job["task"], job["rep"]
        g = self.cfg["groups"][combo]
        limit = self.s["big_limit"] if g["limit"] == "big" else round(self.s["cost_factor"] * self.C()[task], 4)
        if g["run_as"] == "pi0_verify":
            res = RUN.run_one(batch="aw-e12test-control", task=task, group="pi0_verify", cost_limit=limit, rep=rep, model=MODEL,
                              allow_test=True)
        else:
            res = RUN.run_one(batch=f"aw-e12test-{combo}", task=task, group="e12", cost_limit=limit, rep=rep, model=MODEL,
                              team_functions=g["sources"], label=combo, allow_test=True)
        row = {"phase": "test", "combo": combo, "rep": rep, "limit": limit, **E12.row_of(res, self.prices)}
        with self.lock:
            self.state["runs"].append(row)
            self.state["used"] += row["tokens"]
            self.save()
        E12.log("RESULT " + json.dumps({k: row[k] for k in ("combo", "task", "rep", "run", "tokens", "lost", "success", "psr", "rounds", "cost", "limit", "links", "intercepts", "reminders", "fallbacks")}))
        return row

    def done(self, job: dict) -> bool:
        return any(r["combo"] == job["combo"] and r["task"] == job["task"] and r["rep"] == job["rep"] and not r["lost"] for r in self.state["runs"])

    def run_all(self) -> str:
        reps = range(self.cfg["reps"])
        stop = self.pool([{"combo": "p0", "task": t, "rep": r} for r in reps for t in self.tasks])
        if stop:
            return stop
        C = {}
        for t in self.tasks:
            cs = [r["cost"] for r in self.rows("p0") if r["task"] == t]
            C[str(t)] = round(sum(cs) / len(cs), 1)
        self.state["C"] = C
        self.save()
        E12.log("C " + json.dumps(C))
        jobs = [{"combo": c, "task": t, "rep": r} for r in reps for t in self.tasks for c in ("g02", "control", "g06")]
        stop = self.pool(jobs)
        if stop:
            return stop
        for c in self.cfg["groups"]:
            self.state.setdefault("classes", {})[c] = self.classify(self.rows(c))
        self.save()
        return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true", help="write the frozen design (refuses to overwrite)")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--parallel", type=int, default=8)
    a = ap.parse_args()
    if a.freeze:
        if CONFIG.exists():
            print(f"{CONFIG} exists: refusing to overwrite", file=sys.stderr)
            return 2
        CONFIG.write_text(json.dumps(build_config(), indent=1))
        print(CONFIG)
        return 0
    cfg = json.loads(CONFIG.read_text())
    if a.status:
        s = json.loads((OUT / "state.json").read_text())
        ok = [r for r in s["runs"] if not r["lost"]]
        print(json.dumps({"used": s["used"], "classifier": s["classifier"], "runs": len(ok), "of": len(cfg["tasks"]) * cfg["reps"] * len(cfg["groups"]),
                          "lost": sum(r["lost"] for r in s["runs"]), "stopped": s["stopped"], "finished": s["finished"]}, indent=1))
        return 0
    load_env()
    bad = LOCK.check()
    if bad:
        E12.log(f"the runtime does not match the lock: {bad[:3]}")
        return 2
    d = TestDriver(a.parallel, cfg)
    if d.state.get("stopped") or d.state.get("finished"):
        E12.log(f"ENDED earlier: {d.state.get('stopped')} finished={d.state.get('finished')}")
        return 0
    d.state["pid"], d.state["log"] = os.getpid(), str(ROOT / "outputs" / "aw_e12_test.log")
    d.save()
    stop = d.run_all()
    if stop:
        E12.log(f"STOPPED: {stop}")
    d.state["finished"] = True
    d.save()
    E12.log(f"END stopped={d.state['stopped']} used={d.used()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
