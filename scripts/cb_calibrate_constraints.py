#!/usr/bin/env python3
"""Calibration of the hard limits on ContextBench (user decision 2026-12-03; docs/CONTEXTBENCH.md section 31).
SPENDS QUOTA.

    uv run python scripts/cb_calibrate_constraints.py --out outputs/cb_calib/c1            # the runs; can be resumed
    uv run python scripts/cb_calibrate_constraints.py --out outputs/cb_calib/c1 --report   # the tables only
    uv run python scripts/cb_calibrate_constraints.py --plan                               # what would run (spends nothing)
    ... --config configs/cb_calibration_c2.json                                           # another calibration's settings

Settings: configs/cb_calibration_c1.json (levels, seeds, the measured cost C and folds F of each level, the two
shares of C) and configs/cb_constraint_groups.json (the four fixed groups). Every run has a hard limit on cost
(share x C), on the number of folds (half of F, rounded up) and of handoffs; a group's switches say which of the two
actions it may take at all. The cap of the whole calibration is in prompt tokens as the server counts them and holds
strictly; it stops at a void run, a breach warning, a run that used its whole token cap, and a run the grader did not
grade from snapshots. A run that used up its cost limit is an ordinary result. Run from a fixed commit.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

CONFIG = ROOT / "configs" / "cb_calibration_c1.json"
GROUPS = ROOT / "configs" / "cb_constraint_groups.json"
FORBIDDEN_LEVELS, FORBIDDEN_SEEDS = {"K8-C60"}, lambda s: s >= 2001  # noqa: E731


def plan(cfg: dict, groups: dict[str, dict]) -> list[dict]:
    """One entry per batch: a group at a level under a share of C, with its flags."""
    out = []
    for step in cfg["steps"]:
        for level, lv in cfg["levels"].items():
            for g in step["groups"]:
                grp = groups[g]
                limit = round(step["share"] * lv["C"])
                flags = [*grp["flags"], "--cost-limit", str(limit)]
                if grp["fold"]:
                    flags += ["--max-folds", str(lv["max_folds"])]
                if grp["handoff"]:
                    flags += ["--max-handoffs", str(lv["max_handoffs"])]
                out.append({"round": f"{g}-{level}-{int(round(100 * step['share']))}", "group": g, "level": level, "share": step["share"], "cost_limit": limit,
                            "max_folds": lv["max_folds"] if grp["fold"] else 0, "max_handoffs": lv["max_handoffs"] if grp["handoff"] else 0,
                            "arm": grp["arm"], "skills": grp["skills"], "flags": flags, "token_cap": lv["token_cap"]})
    return out


def check(cfg: dict) -> None:
    for name, lv in cfg["levels"].items():
        if lv["max_handoffs"] != -(-lv["operations"] // 2):
            raise SystemExit(f"{name}: the handoff limit is not half of its {lv['operations']} operations, rounded up")
    if set(cfg["levels"]) & FORBIDDEN_LEVELS or any(FORBIDDEN_SEEDS(int(s)) for s in cfg["seeds"]):
        raise SystemExit("the calibration names a level or a seed it must not use (K8-C60; seeds from 2001 up, 3001-3002 among them)")


def lines_of(out: Path, rid: str) -> list[dict]:
    from survival import cb_run as RUN

    f = RUN.OUT / f"{out.name}-{rid}" / "runs.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.is_file() else []


def curve(trace: list[list], total_ops: int, limit: float) -> list[float]:
    """The share of the cost limit used when each tenth of the operations had been delivered (the last call made
    with at most that many delivered); the run's last figure for the tenths it never reached is left out."""
    out = []
    for k in range(1, 11):
        upto = [c for ops, c in trace if ops <= total_ops * k / 10]
        if not upto or (trace and max(o for o, _ in trace) < total_ops * (k - 1) / 10):
            break
        out.append(round(upto[-1] / limit, 3))
    return out


def report(out: Path, cfg: dict, groups: dict[str, dict], batches: list[dict] | None = None) -> dict:
    """``batches``: the batches to report (default: those of the plan); each with "round", "group", "level", "share",
    "cost_limit", "max_folds", "max_handoffs"."""
    from survival import cb_run as RUN

    rows = []
    for b in (plan(cfg, groups) if batches is None else batches):
        for ln in lines_of(out, b["round"]):
            r = json.loads((RUN.OUT / f"{out.name}-{b['round']}" / ln["run"] / "result.json").read_text())
            k, ho, cost = r["constraints"] or {}, r.get("handoff") or {}, r.get("cost") or {}
            sub = ((cost.get("by_role") or {}).get("subagent") or {}).get("cost", 0)
            rows.append({"group": b["group"], "level": b["level"], "share": b["share"], "seed": r["seed"], "run": r["run"], "score": round(float(r["reward"]), 4),
                         "cost": cost.get("total"), "cost_limit": b["cost_limit"], "cost_exhausted": bool(k.get("cost_exhausted")),
                         "ops": f"{r['ops_delivered']}/{r['ops_total']}", "ops_undelivered": k.get("ops_undelivered"),
                         "answered": (r.get("rewards") or {}).get("n_answered"), "questions": (r.get("rewards") or {}).get("total"),
                         "folds": r["counts"]["compactions"], "max_folds": b["max_folds"], "handoffs": ho.get("handoffs", 0), "max_handoffs": b["max_handoffs"],
                         "handoffs_failed": ho.get("handoffs_failed", 0),
                         "selected_again": sum(1 for h in ho.get("handed") or [] if h["times_carried"] > 1),
                         "handed_tokens_before_after": [[h["carried_tokens"], h["placed_tokens"]] for h in ho.get("handed") or []],
                         "dropped_lines": (ho.get("scratch_numbers") or {}).get("dropped_lines", 0),
                         "lines_not_in_carried": sum(h["lines_not_in_carried"] for h in ho.get("handed") or []),
                         "nothing_usable": (ho.get("scratch_numbers") or {}).get("nothing_usable", 0),
                         "subagent_cost_share": round(sub / cost["total"], 4) if cost.get("total") else None,
                         "truncations": k.get("truncations"), "refused": len(k.get("refused") or []), "summaries_refused": k.get("summaries_refused"),
                         "fell_back": (r.get("policy") or {}).get("fallbacks", 0), "ended": r["exit_status"],
                         "prompt_tokens": r["tokens"]["prompt"], "completion_tokens": r["tokens"]["completion"],
                         "overruns": (k.get("overruns") or 0) + (k.get("executor_overruns") or 0),
                         "cost_curve_by_tenths_of_operations": curve(r.get("cost_trace") or [], r["ops_total"], b["cost_limit"]),
                         "warning": ln["warning"], "critical": ln["critical"], "void": ln["void"]})
    cells: dict[str, dict] = {}
    for r in rows:
        c = cells.setdefault(f"{r['level']} x{r['share']} {r['group']}", {"scores": {}, "exhausted": 0, "runs": 0})
        c["scores"][r["seed"]] = r["score"]
        c["exhausted"] += int(r["cost_exhausted"])
        c["runs"] += 1
    for c in cells.values():
        c["mean"] = round(sum(c["scores"].values()) / len(c["scores"]), 4)
    # the share of the gap to a full score that a group closes over the group without management (same level; that group
    # ran under 0.7 x C only, so the cells under 0.5 x C are set against it too). e6's g01 without limits scored 1.0.
    for name, c in cells.items():
        level = name.split(" ")[0]
        base = cells.get(f"{level} {name.split(' ')[1]} none") or cells.get(f"{level} x0.7 none")
        if base and not name.endswith(" none"):
            c["none_mean"] = base["mean"]
            c["gap_closed"] = round((c["mean"] - base["mean"]) / (1.0 - base["mean"]), 4) if base["mean"] < 1.0 else None
    rep = {"runs": rows, "cells": cells, "prompt_tokens_used": sum(r["prompt_tokens"] for r in rows)}
    (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--config", default=str(CONFIG), help="the calibration's settings (default: configs/cb_calibration_c1.json)")
    ap.add_argument("--move-commit", action="store_true", help="take a stopped calibration up at a later commit (refused when the code of a run differs)")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    check(cfg)
    groups = {g["name"]: g for g in json.loads(GROUPS.read_text())["groups"]}
    if a.plan:
        for b in plan(cfg, groups):
            print(json.dumps({k: b[k] for k in ("round", "cost_limit", "max_folds", "max_handoffs", "arm", "skills", "flags")}))
        return 0
    out = Path(a.out).resolve()
    if a.report:
        print(json.dumps(report(out, cfg, groups), indent=1))
        return 0
    import cb_test_e6 as TEST
    head = TEST.commit_guard(out, move=a.move_commit)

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
    require_sandbox("ContextBench calibration of the hard limits")
    CB.ensure()
    prices = COST.load()
    for g in groups.values():
        if g["skills"]:
            POLICY.functions_of(load_skillset(ROOT / g["skills"]))
    for lv in cfg["levels"]:
        for seed in cfg["seeds"]:
            CB.instance(cfg["family"], lv, seed)
    state_file = out / "state.json"
    st = json.loads(state_file.read_text()) if state_file.is_file() else {"prices": prices.sha256, "stopped": ""}
    COST.same_list(st["prices"], prices, str(state_file))
    print(json.dumps({"commit": head, "prices": prices.sha256[:16], "models": cfg["models"]}), flush=True)
    batches = plan(cfg, groups)
    used = lambda: sum(ln["prompt_tokens"] for b in batches for ln in lines_of(out, b["round"]))  # noqa: E731
    stop = ""
    (out / "batches").mkdir(parents=True, exist_ok=True)
    for b in batches:
        have = {ln["seed"] for ln in lines_of(out, b["round"])}
        seeds = [s for s in cfg["seeds"] if s not in have]
        if not seeds:
            continue
        left = cfg["max_tokens"] - used()
        if left < b["token_cap"]:
            stop = f"token cap of the calibration: {used()} of {cfg['max_tokens']} used, not enough left for a run of {b['round']}"
            break
        rid = f"{out.name}-{b['round']}"
        cmd = [sys.executable, str(ROOT / "scripts" / "cb_run.py"), "--round", rid, "--arm", b["arm"], "--tokens", str(b["token_cap"]),
               "--batch-tokens", str(left), "--parallel", str(max(2, int(cfg["parallel"]))), "--min-cap", str(b["token_cap"]), *b["flags"]]
        if b["skills"]:
            cmd += ["--skills", str(ROOT / b["skills"]), "--skills-id", b["group"]]
        for s in seeds:
            cmd += ["--run", f"{cfg['family']}:{b['level']}:{s}"]
        # calls x mean context: under a cost limit a run's prompt tokens were 5.2-5.4 x the limit in the runs with handoffs (2026-12-04)
        print(f"ESTIMATE {b['round']}: {len(seeds)} run(s), about {int(5.3 * b['cost_limit'])} prompt tokens each ({int(5.3 * b['cost_limit']) * len(seeds)} together); "
              f"used {used()} of {cfg['max_tokens']}, {left} left", flush=True)
        print(f"batch {b['round']}: {len(seeds)} run(s), cost limit {b['cost_limit']}, folds {b['max_folds']}, handoffs {b['max_handoffs']}", flush=True)
        n0 = len(lines_of(out, b["round"]))
        with (out / "batches" / f"{rid}.log").open("a", encoding="utf-8") as log:
            code = subprocess.run(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT).returncode
        new = lines_of(out, b["round"])[n0:]
        for ln in new:
            k = ln.get("constraints") or {}
            print(json.dumps({"round": b["round"], "seed": ln["seed"], "reward": ln["reward"], "exit_status": ln["exit_status"], "ops": ln["ops"], "cost": ln["cost"],
                              "prompt_tokens": ln["prompt_tokens"], "compactions": ln["compactions"], "handoffs": ln["handoffs"],
                              "handoffs_failed": ln["handoffs_failed"], "cost_exhausted": k.get("cost_exhausted"), "warning": ln["warning"], "critical": ln["critical"]}), flush=True)
            if ln["void"] or ln["warning"] or ln["critical"]:
                stop = f"{b['round']} run {ln['run']}: breach warnings ({ln['warning']} WARNING, {ln['critical']} CRITICAL{', void' if ln['void'] else ''})"
        if not stop and code != 0:
            text = (out / "batches" / f"{rid}.log").read_text(encoding="utf-8")
            stopped = [x for x in text.splitlines() if x.startswith("STOPPED: ")]
            stop = f"{b['round']}: " + (stopped[-1][9:] if stopped else f"cb_run.py exit code {code}")
        if not stop and len(new) < len(seeds):
            stop = f"{b['round']}: runs without a result"
        if stop:
            break
    st["stopped"] = stop
    state_file.write_text(json.dumps(st, indent=1), encoding="utf-8")
    rep = report(out, cfg, groups)
    print(json.dumps({"cells": rep["cells"], "prompt_tokens_used": rep["prompt_tokens_used"]}, indent=1), flush=True)
    dirs = [RUN.OUT / f"{out.name}-{b['round']}" / ln["run"] for b in batches for ln in lines_of(out, b["round"])]
    print(breach.report_section([breach.scan_run(d, run_id=f"cb-{d.parent.name}-{d.name}", write=False) for d in dirs]))
    import cb_evolve as OLD
    print(OLD.policy_section([d for d in dirs if json.loads((d / "result.json").read_text()).get("policy")]))
    print("STOPPED: " + stop if stop else "DONE: the calibration is over")
    return 1 if stop else 0


if __name__ == "__main__":
    raise SystemExit(main())
