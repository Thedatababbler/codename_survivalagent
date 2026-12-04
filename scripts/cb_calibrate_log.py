#!/usr/bin/env python3
"""Calibration of the hard limits on a second task (user decision 2026-12-04, second; docs/CONTEXTBENCH.md section
31.13). SPENDS QUOTA.

    python scripts/cb_calibrate_log.py --out outputs/cb_test/l1            # the runs; can be resumed
    python scripts/cb_calibrate_log.py --out outputs/cb_test/l1 --report   # the tables only

Settings: configs/cb_calibration_l1.json and configs/cb_constraint_groups.json (the four fixed groups).

1. The runs without a cost limit: each group of ``free_groups`` once per seed of ``free_seeds``. C is the median
   cost of the group ``cost_from``, F the median number of folds of the group ``folds_from``; the fold limit is half
   of F rounded up, the handoff limit half of the level's operations rounded up.
2. The parent (the group ``parent``) under the limits at the first share of C, once per seed of ``seeds``. If it
   answers no question at all, the share goes up: first to the lowest step at which the runs of ``folds_from``
   without a limit had paid for the operation after the first question (a prediction from their cost curves; the
   steps below it are not run), then one step at a time.
3. The other groups at the share the parent ended at.

The cap of the whole calibration is in prompt tokens as the server counts them and holds strictly: a batch starts
only when what is left covers what its runs are expected to use; otherwise the calibration stops and says what is
missing. It stops at a void run, a breach warning, and a run that used its whole token cap. Run from a fixed commit.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import cb_calibrate_constraints as CAL  # noqa: E402

CONFIG = ROOT / "configs" / "cb_calibration_l1.json"
GROUPS = ROOT / "configs" / "cb_constraint_groups.json"


def check(cfg: dict) -> None:
    seeds = [*cfg["free_seeds"], *cfg["seeds"]]
    if cfg["level"] in CAL.FORBIDDEN_LEVELS or any(CAL.FORBIDDEN_SEEDS(int(s)) for s in seeds):
        raise SystemExit("the calibration names a level or a seed it must not use (K8-C60; seeds from 2001 up, 3001-3002 among them)")


def result_of(out: Path, rid: str, ln: dict) -> dict:
    from survival import cb_run as RUN

    return json.loads((RUN.OUT / f"{out.name}-{rid}" / ln["run"] / "result.json").read_text())


def free_rows(out: Path, cfg: dict) -> list[dict]:
    rows = []
    for g in cfg["free_groups"]:
        for ln in CAL.lines_of(out, f"free-{g['name']}"):
            r = result_of(out, f"free-{g['name']}", ln)
            qs = int((r.get("rewards") or {}).get("total") or 0)
            first_q = r["ops_total"] - qs + 1                       # the questions are the last operations of the stream
            trace = r.get("cost_trace") or []
            paid = next((c for ops, c in trace if ops > first_q), None)      # the cost once the operation after the first question was delivered
            rows.append({"group": g["name"], "seed": r["seed"], "run": r["run"], "score": round(float(r["reward"]), 4), "cost": r["cost"]["total"],
                         "ops": f"{r['ops_delivered']}/{r['ops_total']}", "ops_total": r["ops_total"], "questions": qs,
                         "answered": (r.get("rewards") or {}).get("n_answered"), "folds": r["counts"]["compactions"], "calls": r["counts"]["calls"],
                         "prompt_tokens": r["tokens"]["prompt"], "completion_tokens": r["tokens"]["completion"], "ended": r["exit_status"],
                         "cost_when_first_question_answered": paid,
                         "cost_curve_by_tenths_of_operations": CAL.curve(trace, r["ops_total"], r["cost"]["total"]),
                         "warning": ln["warning"], "critical": ln["critical"], "void": ln["void"]})
    return rows


def measured(cfg: dict, rows: list[dict]) -> dict | None:
    """C, F and the limits, once every run without a limit is there."""
    by = lambda name: [r for r in rows if r["group"] == name]  # noqa: E731
    cost, folds = by(cfg["cost_from"]), by(cfg["folds_from"])
    if len(cost) < len(cfg["free_seeds"]) or len(folds) < len(cfg["free_seeds"]):
        return None
    ops = {r["ops_total"] for r in rows}
    if len(ops) != 1:
        raise SystemExit(f"the level's instances do not have the same number of operations: {sorted(ops)}")
    n = ops.pop()
    C, F = statistics.median(r["cost"] for r in cost), statistics.median(r["folds"] for r in folds)
    paid = [r["cost_when_first_question_answered"] for r in folds if r["seed"] in cfg["seeds"] and r["cost_when_first_question_answered"]]
    return {"C": C, "F": F, "max_folds": math.ceil(F / 2), "operations": n, "max_handoffs": math.ceil(n / 2),
            "cost_of_folds_from_when_first_question_answered": paid,
            "predicted_share": (math.ceil(10 * max(paid) / C - 1e-9) / 10) if paid else None}


def batch_of(cfg: dict, groups: dict[str, dict], m: dict, group: str, share: float) -> dict:
    grp = groups[group]
    limit = round(share * m["C"])
    flags = [*grp["flags"], "--cost-limit", str(limit)]
    if grp["fold"]:
        flags += ["--max-folds", str(m["max_folds"])]
    if grp["handoff"]:
        flags += ["--max-handoffs", str(m["max_handoffs"])]
    return {"round": f"{group}-{cfg['level']}-{int(round(100 * share))}", "group": group, "level": cfg["level"], "share": share, "cost_limit": limit,
            "max_folds": m["max_folds"] if grp["fold"] else 0, "max_handoffs": m["max_handoffs"] if grp["handoff"] else 0,
            "arm": grp["arm"], "skills": grp["skills"], "flags": flags}


def done_batches(out: Path, cfg: dict, groups: dict[str, dict], m: dict) -> list[dict]:
    return [b for share in cfg["shares"] for g in cfg["group_order"] for b in [batch_of(cfg, groups, m, g, share)] if CAL.lines_of(out, b["round"])]


def report(out: Path, cfg: dict, groups: dict[str, dict]) -> dict:
    rows = free_rows(out, cfg)
    m = measured(cfg, rows)
    rep = {"free_runs": rows, "measured": m, "prompt_tokens_used": sum(r["prompt_tokens"] for r in rows)}
    if m:
        lim = CAL.report(out, cfg, groups, done_batches(out, cfg, groups, m))
        rep.update({"runs": lim["runs"], "cells": lim["cells"], "prompt_tokens_used": rep["prompt_tokens_used"] + lim["prompt_tokens_used"]})
    st = out / "state.json"
    if st.is_file():
        rep["state"] = json.loads(st.read_text())
    (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--config", default=str(CONFIG))
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    check(cfg)
    groups = {g["name"]: g for g in json.loads(GROUPS.read_text())["groups"]}
    out = Path(a.out).resolve()
    if a.report:
        print(json.dumps(report(out, cfg, groups), indent=1))
        return 0
    import cb_test_e6 as TEST
    head = TEST.commit_guard(out)

    from adamas_unit.model import load_env
    from orchestra.sandbox import breach
    from orchestra.sandbox.guard import require_sandbox
    from survival import cb as CB
    from survival import cb_policy as POLICY
    from survival import cb_run as RUN
    from survival import cost as COST
    from survival.skills import load_skillset

    load_env()
    os.environ["UNIT_MODEL"] = cfg["models"]["executor"]
    require_sandbox("ContextBench calibration of the hard limits, second task")
    CB.ensure()
    prices = COST.load()
    in_price = prices.of(cfg["models"]["executor"])[0] / COST.SCALE     # of one prompt token, in the unit of a cost limit
    for g in [*groups.values(), *cfg["free_groups"]]:
        if g["skills"]:
            POLICY.functions_of(load_skillset(ROOT / g["skills"]))
    for seed in {*cfg["free_seeds"], *cfg["seeds"]}:
        CB.instance(cfg["family"], cfg["level"], seed)
    state_file = out / "state.json"
    st = json.loads(state_file.read_text()) if state_file.is_file() else {"prices": prices.sha256, "stopped": "", "steps": []}
    COST.same_list(st["prices"], prices, str(state_file))
    print(json.dumps({"commit": head, "prices": prices.sha256[:16], "models": cfg["models"]}), flush=True)
    (out / "batches").mkdir(parents=True, exist_ok=True)
    all_rounds: list[str] = []

    def used() -> int:
        return sum(ln["prompt_tokens"] for rid in all_rounds for ln in CAL.lines_of(out, rid))

    def run(rid: str, arm: str, skills: str, skills_id: str, flags: list[str], seeds: list[int], cap: int, expect: int) -> str:
        """The missing runs of one batch; why the calibration must stop ('' when it need not)."""
        if rid not in all_rounds:
            all_rounds.append(rid)
        have = {ln["seed"] for ln in CAL.lines_of(out, rid)}
        todo = [s for s in seeds if s not in have]
        if not todo:
            return ""
        left = cfg["max_tokens"] - used()
        if left < expect * len(todo):
            return (f"token cap of the calibration: {used()} of {cfg['max_tokens']} used; {left} left, {len(todo)} run(s) of {rid} are expected to "
                    f"use about {expect} each")
        cap = min(cap, left // len(todo))                         # the runs of a batch share what is left: the cap holds strictly
        cmd = [sys.executable, str(ROOT / "scripts" / "cb_run.py"), "--round", f"{out.name}-{rid}", "--arm", arm, "--tokens", str(cap),
               "--batch-tokens", str(left), "--parallel", str(max(2, int(cfg["parallel"]))), "--min-cap", str(cap), *flags]
        if skills:
            cmd += ["--skills", str(ROOT / skills), "--skills-id", skills_id]
        for s in todo:
            cmd += ["--run", f"{cfg['family']}:{cfg['level']}:{s}"]
        print(f"batch {rid}: {len(todo)} run(s), cap of a run {cap}, flags {' '.join(flags)}", flush=True)
        n0 = len(CAL.lines_of(out, rid))
        with (out / "batches" / f"{out.name}-{rid}.log").open("a", encoding="utf-8") as log:
            code = subprocess.run(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT).returncode
        new = CAL.lines_of(out, rid)[n0:]
        stop = ""
        for ln in new:
            k = ln.get("constraints") or {}
            print(json.dumps({"round": rid, "seed": ln["seed"], "reward": ln["reward"], "exit_status": ln["exit_status"], "ops": ln["ops"], "cost": ln["cost"],
                              "prompt_tokens": ln["prompt_tokens"], "compactions": ln["compactions"], "handoffs": ln["handoffs"],
                              "cost_exhausted": k.get("cost_exhausted"), "warning": ln["warning"], "critical": ln["critical"]}), flush=True)
            if ln["void"] or ln["warning"] or ln["critical"]:
                stop = f"{rid} run {ln['run']}: breach warnings ({ln['warning']} WARNING, {ln['critical']} CRITICAL{', void' if ln['void'] else ''})"
            elif ln["exit_status"] == "TokensExhausted":
                stop = f"{rid} run {ln['run']} used its whole token cap ({cap})"
        if not stop and code != 0:
            text = (out / "batches" / f"{out.name}-{rid}.log").read_text(encoding="utf-8")
            stopped = [x for x in text.splitlines() if x.startswith("STOPPED: ")]
            stop = f"{rid}: " + (stopped[-1][9:] if stopped else f"cb_run.py exit code {code}")
        if not stop and len(new) < len(todo):
            stop = f"{rid}: runs without a result"
        return stop

    # ---- 1. without a cost limit
    stop = ""
    largest = 0
    for i, g in enumerate(cfg["free_groups"]):
        expect = int(cfg["free_token_cap"] * 0.5) if i == 0 else int(1.6 * largest)       # g01 used 1.54 x pi_0's tokens on L6400
        stop = run(f"free-{g['name']}", "evolved", g["skills"], g["name"], ["--handoff"], cfg["free_seeds"], cfg["free_token_cap"], expect)
        if stop:
            break
        largest = max([largest, *(ln["prompt_tokens"] for ln in CAL.lines_of(out, f"free-{g['name']}"))])
    m = None if stop else measured(cfg, free_rows(out, cfg))
    # ---- 2. the parent under the limits, the share going up until it answers a question
    chosen = None
    if m:
        st["measured"] = m
        print(json.dumps({"measured": m}), flush=True)
        shares = list(cfg["shares"])
        i = 0
        while not stop and i < len(shares):
            b = batch_of(cfg, groups, m, cfg["parent"], shares[i])
            # a run under a cost limit cannot use more prompt tokens than the limit buys; it is expected to use about 0.7 of that
            stop = run(b["round"], b["arm"], b["skills"], b["group"], b["flags"], cfg["seeds"], int(b["cost_limit"] / in_price) + 1, int(0.7 * b["cost_limit"] / in_price))
            if stop:
                break
            rs = [result_of(out, b["round"], ln) for ln in CAL.lines_of(out, b["round"])]
            answered = sum(int((r.get("rewards") or {}).get("n_answered") or 0) for r in rs)
            step = {"share": shares[i], "cost_limit": b["cost_limit"], "answered": answered, "scores": [round(float(r["reward"]), 4) for r in rs],
                    "ops": [f"{r['ops_delivered']}/{r['ops_total']}" for r in rs]}
            st["steps"] = [x for x in st["steps"] if x["share"] != shares[i]] + [step]
            print(json.dumps({"parent": step}), flush=True)
            if answered > 0:
                chosen = shares[i]
                break
            nxt = i + 1
            if i == 0 and m["predicted_share"]:                  # from the first share straight to the predicted one
                nxt = max(nxt, next((j for j, s in enumerate(shares) if s >= m["predicted_share"] - 1e-9), len(shares)))
            i = nxt
        if not stop and chosen is None:
            stop = "the parent answered no question at any share of C in the settings"
    # ---- 3. the other groups at that share
    if m and chosen is not None:
        st["chosen_share"] = chosen
        for g in cfg["group_order"]:
            if g == cfg["parent"]:
                continue
            b = batch_of(cfg, groups, m, g, chosen)
            stop = run(b["round"], b["arm"], b["skills"], b["group"], b["flags"], cfg["seeds"], int(b["cost_limit"] / in_price) + 1, int(0.7 * b["cost_limit"] / in_price))
            if stop:
                break
    st["stopped"] = stop
    state_file.write_text(json.dumps(st, indent=1), encoding="utf-8")
    rep = report(out, cfg, groups)
    print(json.dumps({k: rep.get(k) for k in ("measured", "cells", "prompt_tokens_used")}, indent=1), flush=True)
    dirs = [RUN.OUT / f"{out.name}-{rid}" / ln["run"] for rid in all_rounds for ln in CAL.lines_of(out, rid)]
    print(breach.report_section([breach.scan_run(d, run_id=f"cb-{d.parent.name}-{d.name}", write=False) for d in dirs]))
    import cb_evolve as OLD
    print(OLD.policy_section([d for d in dirs if json.loads((d / "result.json").read_text()).get("policy")]))
    print("STOPPED: " + stop if stop else "DONE: the calibration is over")
    return 1 if stop else 0


if __name__ == "__main__":
    raise SystemExit(main())
