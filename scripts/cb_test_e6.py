#!/usr/bin/env python3
"""The test after e6 (user decision 2026-12-03; docs/CONTEXTBENCH.md section 30). SPENDS QUOTA; runs once.

    set -a; . ./.env; set +a
    uv run python scripts/cb_test_e6.py --out outputs/cb_test/e6            # the runs, in three steps; can be resumed
    uv run python scripts/cb_test_e6.py --out outputs/cb_test/e6 --report   # the tables only (spends nothing)

Settings: configs/cb_test_e6.json. Six groups on the test level with the test seeds; the five groups that manage their
context run on the unified interface (``scripts/cb_run.py --arm evolved --handoff``, the path e6 ran on), each with
its own skill set; the group without management has no functions to call and runs as ``--arm none`` (the program
refuses to give it the unified interface: there is nothing to hand off). Steps:

1. one run of each group named in ``first`` (pi_0 and e6's g01); their prompt tokens are compared with the estimate:
   more than ``cap_factor`` x the estimate, or a projection of the whole test over the cap, and the test stops;
2. the cap of a run becomes ``cap_factor`` x the larger of the two; every other run of the six groups;
3. the two no-regression runs of e6's g01.

The cap of the whole test (prompt tokens, as in e6) holds strictly: every batch is given what is left. The test stops
at a void run, a breach warning, a run that used its whole cap, and a run the grader did not grade from snapshots.
It is run from a fixed commit: the working directory must have no changed tracked file, and a resumed test must be
at the commit it started at. No evolution follows.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

CONFIG = ROOT / "configs" / "cb_test_e6.json"


RUN_CODE = ("src", "scripts/cb_run.py", "configs/cb_handoff_rule", "configs/prices.yaml", "configs/contextbench.yaml", "configs/sandbox.yaml", "configs/roles_cb")
NOT_RUN_CODE = ("src/survival/cb_e6.py", "src/survival/cb_e7.py")      # the loops of the evolutions: no part of a single run


def commit_guard(out: Path, move: bool = False) -> str:
    """The commit this directory is at; its tracked files unchanged; the same commit as at the start. ``move``
    (2026-12-05): an experiment stopped by its cap is taken up at a later commit -- allowed only when nothing a run
    executes differs between the two commits (the code under src/, cb_run.py, the price list, the fixed rule, any
    skill set); the earlier commit stays in the record."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if dirty:
        raise SystemExit("this working directory has changed tracked files: the test runs from a fixed commit")
    f = out / "commit.json"
    rec = json.loads(f.read_text()) if f.is_file() else {}
    earlier = list(rec.get("earlier") or [])
    if rec and rec["commit"] != head:
        if not move:
            raise SystemExit(f"the test was started at {rec['commit'][:12]}; this directory is at {head[:12]}")
        skills = [str(p.relative_to(ROOT)) for p in (ROOT / "configs").glob("cb_skills_*")]
        diff = subprocess.run(["git", "diff", "--name-only", rec["commit"], head, "--", *RUN_CODE, *skills], cwd=ROOT, capture_output=True, text=True)
        changed = [x for x in diff.stdout.split() if x not in NOT_RUN_CODE]
        if diff.returncode != 0 or changed:
            raise SystemExit(f"between {rec['commit'][:12]} and {head[:12]} the code of a run differs ({', '.join(changed) or diff.stderr.strip()}): not taken up here")
        earlier.append(rec["commit"])
    out.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"commit": head, "directory": str(ROOT), **({"earlier": earlier} if earlier else {})}))
    return head


def lines_of(out: Path, group: str) -> list[dict]:
    from survival import cb_run as RUN

    f = RUN.OUT / f"{out.name}-{group}" / "runs.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.is_file() else []


def figures(out: Path, group: str, line: dict, prices) -> dict:
    """One run's row of the report: figures only."""
    from survival import cb_run as RUN

    r = json.loads((RUN.OUT / f"{out.name}-{group}" / line["run"] / "result.json").read_text())
    pol = r.get("policy") or {}
    res = [x for x in (r.get("compaction_series") or {}).get("resummary") or [] if x is not None]
    cost = (r.get("cost") or {}).get("total")
    booked = cost is not None
    if cost is None and prices is not None:              # a run without the unified interface books no cost: the same rule, on the server's counts
        from survival import cost as COST

        m = os.environ.get("UNIT_MODEL") or "gpt-5.6-luna"
        pi, po = prices.of(m)
        cost = COST.shown(line["prompt_tokens"] * pi + line["completion_tokens"] * po)
    return {"group": group, "family": line["family"], "level": line["level"], "seed": line["seed"], "run": line["run"], "score": round(float(line["reward"]), 4),
            "ended": line["exit_status"], "ops": line["ops"], "prompt_tokens": line["prompt_tokens"], "completion_tokens": line["completion_tokens"],
            "cost": cost, "cost_booked_by_the_run": booked, "compactions": line["compactions"], "rollbacks": line["rollbacks"],
            "kept_at_resummary_min": round(min(res), 4) if res else None, "fell_back": pol.get("fallbacks", 0), "fallback_reasons": pol.get("fallback_reasons") or {},
            "handoffs": line.get("handoffs") or 0, "broke_task_instructions": bool((line.get("compliance") or {}).get("violation")),
            "warning": line["warning"], "critical": line["critical"], "void": line["void"]}


def paired(rows: list[dict], a: str, b: str, seeds: list[int]) -> dict:
    """Group ``a`` minus group ``b``, paired by seed (a seed's score: the mean of its runs)."""
    def by_seed(g: str) -> dict[int, float]:
        out = {}
        for s in seeds:
            xs = [r["score"] for r in rows if r["group"] == g and r["seed"] == s]
            if xs:
                out[s] = sum(xs) / len(xs)
        return out
    ma, mb = by_seed(a), by_seed(b)
    d = [ma[s] - mb[s] for s in seeds if s in ma and s in mb]
    if not d:
        return {"pairs": 0}
    mean = sum(d) / len(d)
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (len(d) - 1)) if len(d) > 1 else None
    se = sd / math.sqrt(len(d)) if sd is not None else None
    t = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(len(d))       # two-sided 95%, n - 1 degrees of freedom
    return {"pairs": len(d), "by_seed": {s: round(ma[s] - mb[s], 4) for s in seeds if s in ma and s in mb}, "mean": round(mean, 4),
            "min": round(min(d), 4), "max": round(max(d), 4), "standard_error": None if se is None else round(se, 4),
            "interval_95": None if se is None or t is None else [round(mean - t * se, 4), round(mean + t * se, 4)]}


def report(out: Path, cfg: dict) -> dict:
    from survival import cost as COST

    prices = COST.load()
    names = [g["name"] for g in cfg["groups"]]
    rows = [figures(out, g, ln, prices) for g in names for ln in lines_of(out, g)]
    test = [r for r in rows if (r["family"], r["level"]) == (cfg["family"], cfg["level"])]
    other = [r for r in rows if r not in test]
    groups = {}
    for g in names:
        mine = [r for r in test if r["group"] == g]
        if mine:
            sm = {s: [r["score"] for r in mine if r["seed"] == s] for s in cfg["seeds"]}
            means = [sum(v) / len(v) for v in sm.values() if v]
            groups[g] = {"runs": len(mine), "runs_per_seed": {s: len(v) for s, v in sm.items()}, "scores_by_seed": sm,
                         "mean_of_seed_means": round(sum(means) / len(means), 4), "prompt_tokens": sum(r["prompt_tokens"] for r in mine),
                         "cost": round(sum(r["cost"] or 0 for r in mine), 1), "fell_back": sum(r["fell_back"] for r in mine)}
    pairs = {f"{a} - {b}": paired(test, a, b, cfg["seeds"]) for a in names for b in names if a != b and (b == "pi0" or a == "e6-g01") and a in groups and b in groups}
    rep = {"runs": test, "regression": other, "groups": groups, "paired_differences": pairs,
           "prompt_tokens_used": sum(r["prompt_tokens"] for r in rows), "cost_unit": prices.unit, "prices_sha256": prices.sha256}
    (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    cfg = json.loads(CONFIG.read_text())
    if a.report:
        print(json.dumps(report(out, cfg), indent=1))
        return 0
    head = commit_guard(out)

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
    require_sandbox("ContextBench test after e6")
    CB.ensure()
    prices = COST.load()
    for m in cfg["models"].values():
        prices.of(m)
    by_name = {g["name"]: g for g in cfg["groups"]}
    for g in cfg["groups"]:
        if g["arm"] != "none":
            POLICY.functions_of(load_skillset(ROOT / g["skills"]))
    reg = cfg["regression"]
    for seed in cfg["seeds"]:
        CB.instance(cfg["family"], cfg["level"], seed)
    for x in reg["runs"]:
        CB.instance(x["family"], x["level"], reg["seed"])
    state_file = out / "state.json"
    st = json.loads(state_file.read_text()) if state_file.is_file() else {"prices": prices.sha256, "step": "first", "cap": 0, "stopped": ""}
    COST.same_list(st["prices"], prices, str(state_file))
    print(json.dumps({"commit": head, "prices": prices.sha256[:16], "models": cfg["models"], "state": st}), flush=True)

    def save() -> None:
        state_file.write_text(json.dumps(st, indent=1), encoding="utf-8")

    def used() -> int:
        return sum(ln["prompt_tokens"] for g in by_name for ln in lines_of(out, g))

    def have(group: str, family: str, level: str, seed: int) -> int:
        return sum(1 for ln in lines_of(out, group) if (ln["family"], ln["level"], ln["seed"]) == (family, level, seed))

    def start(group: str, specs: list[str], cap: int, parallel: int, budget: int) -> subprocess.Popen | None:
        if not specs:
            return None
        g = by_name[group]
        rid = f"{out.name}-{group}"
        cmd = [sys.executable, str(ROOT / "scripts" / "cb_run.py"), "--round", rid, "--arm", g["arm"], "--tokens", str(cap),
               "--batch-tokens", str(budget), "--parallel", str(max(2, parallel)), "--min-cap", str(cap)]
        if g["arm"] != "none":
            cmd += ["--handoff", "--skills", str(ROOT / g["skills"]), "--skills-id", group]
        for s in specs:
            cmd += ["--run", s]
        (out / "batches").mkdir(parents=True, exist_ok=True)
        log = (out / "batches" / f"{rid}.log").open("a", encoding="utf-8")
        print(f"batch {group}: {len(specs)} run(s), cap {cap} each, {budget} for the batch", flush=True)
        return subprocess.Popen(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)

    def finish(group: str, proc: subprocess.Popen | None, n0: int) -> str:
        if proc is None:
            return ""
        code = proc.wait()
        new = lines_of(out, group)[n0:]
        for ln in new:
            print(json.dumps({"group": group, **{k: ln[k] for k in ("family", "level", "seed", "reward", "exit_status", "prompt_tokens", "completion_tokens",
                                                                    "cost", "compactions", "warning", "critical", "void")}}), flush=True)
        text = (out / "batches" / f"{out.name}-{group}.log").read_text(encoding="utf-8")
        stopped = [x for x in text.splitlines() if x.startswith("STOPPED: ")]
        for ln in new:
            if ln["void"] or ln["warning"] or ln["critical"]:
                return f"{group} run {ln['run']}: breach warnings ({ln['warning']} WARNING, {ln['critical']} CRITICAL{', void' if ln['void'] else ''})"
        if code != 0:
            return f"{group}: " + (stopped[-1][9:] if stopped else f"cb_run.py exit code {code}")
        return ""

    def missing(group: str, family: str, level: str, seeds: list[int], reps: int) -> list[str]:
        return [f"{family}:{level}:{s}" for s in seeds for _ in range(max(0, reps - have(group, family, level, s)))]

    stop = ""                                            # a stop is looked at by a person before the test is resumed
    fam, lv = cfg["family"], cfg["level"]
    # ---- step 1: one run of pi_0 and one of g01
    if st["step"] == "first":
        cap1 = int(cfg["cap_factor"] * cfg["estimate"])
        procs = []
        for g in cfg["first"]:
            n0 = len(lines_of(out, g))
            specs = missing(g, fam, lv, [cfg["first_seed"]], 1)
            procs.append((g, start(g, specs, cap1, 2, cap1 * len(specs)), n0))
        for g, p, n0 in procs:
            stop = finish(g, p, n0) or stop
        first = [ln["prompt_tokens"] for g in cfg["first"] for ln in lines_of(out, g) if (ln["level"], ln["seed"]) == (lv, cfg["first_seed"])]
        if not stop and len(first) < len(cfg["first"]):
            stop = "a first run has no result"
        if not stop:
            n_test = sum(g["reps"] * len(cfg["seeds"]) for g in cfg["groups"])
            projected = int(max(first) * (n_test - len(first)) + sum(first) + sum(x["earlier_largest_run"] for x in reg["runs"]))
            st.update({"first_runs": first, "estimate": cfg["estimate"], "projected_total": projected, "cap": int(cfg["cap_factor"] * max(first))})
            print(json.dumps({"first_runs": first, "estimate": cfg["estimate"], "largest_over_estimate": round(max(first) / cfg["estimate"], 3),
                              "projected_total": projected, "cap_of_a_run": st["cap"]}), flush=True)
            if max(first) > cfg["cap_factor"] * cfg["estimate"]:
                stop = f"a first run used {max(first)} prompt tokens, more than {cfg['cap_factor']} x the estimate {cfg['estimate']}"
            elif projected > cfg["max_tokens"]:
                stop = f"projected {projected} prompt tokens for the whole test, over the cap {cfg['max_tokens']}"
            else:
                st["step"] = "rest"
        save()
    # ---- step 2: every other run of the six groups
    if not stop and st["step"] == "rest":
        for g in cfg["groups"]:
            specs = missing(g["name"], fam, lv, cfg["seeds"], g["reps"])
            if not specs:
                continue
            left = cfg["max_tokens"] - used()
            if left < st["cap"]:
                stop = f"token cap of the test: {used()} of {cfg['max_tokens']} used, not enough left for a run"
                break
            n0 = len(lines_of(out, g["name"]))
            stop = finish(g["name"], start(g["name"], specs, st["cap"], cfg["parallel"], left), n0)
            if not stop and missing(g["name"], fam, lv, cfg["seeds"], g["reps"]):
                stop = f"{g['name']}: runs without a result"
            if stop:
                break
        if not stop:
            st["step"] = "regression"
        save()
    # ---- step 3: no regression on the two other tasks
    if not stop and st["step"] == "regression":
        g = reg["group"]
        for x in reg["runs"]:
            specs = missing(g, x["family"], x["level"], [reg["seed"]], 1)
            cap = int(cfg["cap_factor"] * x["earlier_largest_run"])
            left = cfg["max_tokens"] - used()
            if specs and left < cap:
                stop = f"token cap of the test: {used()} of {cfg['max_tokens']} used, not enough left for {x['family']} {x['level']} (cap {cap})"
                break
            n0 = len(lines_of(out, g))
            stop = finish(g, start(g, specs, cap, 2, cap), n0)
            if stop:
                break
        if not stop:
            st["step"] = "done"
    st["stopped"] = stop or ""
    save()
    rep = report(out, cfg)
    print(json.dumps({"groups": rep["groups"], "paired_differences": rep["paired_differences"], "regression": rep["regression"],
                      "prompt_tokens_used": rep["prompt_tokens_used"]}, indent=1), flush=True)
    dirs = [RUN.OUT / f"{out.name}-{g}" / ln["run"] for g in by_name for ln in lines_of(out, g)]
    print(breach.report_section([breach.scan_run(d, run_id=f"cb-{d.parent.name}-{d.name}", write=False) for d in dirs]))
    import cb_evolve as OLD
    print(OLD.policy_section([d for d in dirs if (d / "policy_log.jsonl").is_file() or json.loads((d / "result.json").read_text()).get("policy")]))
    if stop:
        print("STOPPED: " + stop)
    else:
        print("DONE: the test is over; no evolution follows")
    return 1 if stop else 0


if __name__ == "__main__":
    raise SystemExit(main())
