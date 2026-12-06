#!/usr/bin/env python3
"""More runs of two combinations of an evolution under its own tasks and limits, and the paired comparison
(docs/CONTEXTBENCH.md section 31.17). SPENDS quota unless --report.

    python scripts/cb_recheck.py --config configs/cb_recheck_r1.json --out outputs/cb_test/rc1 [--report]

Each arm gets further runs of every instance until it has ``target`` of each, counting the evolution's own; the arm
with fewer runs goes first, the two tasks of a batch run side by side. Before a batch its expected use (1.15 x the
largest run of the level so far, per run) is set against what is left of the cap and printed (ESTIMATE); a batch the
rest cannot hold is not started (STOPPED). Runs from a fixed commit, as the evolution.

The report pairs by instance: per instance the mean of the candidate's runs minus the mean of the reference's; over
the instances of a task (and of both) the mean of these differences, its standard error and a 95% interval (t).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201}


def stats(xs: list[float]) -> dict:
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else float("nan")
    se = sd / math.sqrt(n) if n > 1 else float("nan")
    h = T95[n - 1] * se if n > 1 else float("nan")
    return {"n": n, "mean": round(m, 4), "se": round(se, 4), "ci95": [round(m - h, 4), round(m + h, 4)]}


def report(runs: dict, tasks: dict, cand: str, ref: str) -> dict:
    """``runs``: {arm: {"level:seed": [figures]}}."""
    out: dict = {"candidate": cand, "reference": ref, "tasks": {}, "runs_per_instance": {}}
    diffs_all, flat = [], {cand: [], ref: []}
    for t, x in tasks.items():
        rows, diffs = [], []
        per_arm = {cand: [], ref: []}
        for seed in x["seeds"]:
            key = f"{x['level']}:{seed}"
            sc = {a: [r["reward"] for r in runs[a].get(key, [])] for a in (cand, ref)}
            if not (sc[cand] and sc[ref]):
                continue
            d = sum(sc[cand]) / len(sc[cand]) - sum(sc[ref]) / len(sc[ref])
            diffs.append(d)
            for a in (cand, ref):
                per_arm[a] += runs[a][key]
            rows.append({"seed": seed, cand: [round(v, 3) for v in sc[cand]], ref: [round(v, 3) for v in sc[ref]], "difference": round(d, 4)})
        side = {}
        for a in (cand, ref):
            rs = per_arm[a]
            flat[a] += rs
            n = max(1, len(rs))
            side[a] = {"runs": len(rs), "mean": round(sum(r["reward"] for r in rs) / n, 4),
                       "run_sd": stats([r["reward"] for r in rs])["se"] * math.sqrt(n) if len(rs) > 1 else None,
                       "delivered": round(sum(r["note"]["operations_delivered"] for r in rs) / n, 2), "operations": rs[0]["ops_total"] if rs else None,
                       "compactions": round(sum(r["note"]["compactions"] for r in rs) / n, 2), "handoffs": round(sum(r["note"]["handoffs"] for r in rs) / n, 2),
                       "handoffs_failed": round(sum(r["note"]["handoffs_failed"] for r in rs) / n, 2),
                       "used_up_cost_limit": sum(1 for r in rs if r["note"]["cost_limit_used_up"])}
        # the difference of the two means with the runs taken as independent (Welch): the runs' own scatter, not the instances'
        va = {a: (side[a]["run_sd"] or 0) ** 2 / max(1, side[a]["runs"]) for a in (cand, ref)}
        out["tasks"][t] = {"level": x["level"], "instances": rows, "paired": stats(diffs) if len(diffs) > 1 else None, **side,
                           "unpaired": {"difference": round(side[cand]["mean"] - side[ref]["mean"], 4), "se": round(math.sqrt(va[cand] + va[ref]), 4)}}
        diffs_all += diffs
    out["both_tasks"] = {"paired": stats(diffs_all) if len(diffs_all) > 1 else None,
                         "score_difference_as_the_gate_takes_it": round(sum(out["tasks"][t][cand]["mean"] - out["tasks"][t][ref]["mean"] for t in tasks) / len(tasks), 4)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", action="store_true", help="only the comparison of the runs there are")
    ap.add_argument("--move-commit", action="store_true", help="take a stopped recheck up at a later commit: only when no code of a run differs")
    a = ap.parse_args()
    from survival import cb_e6 as E6
    from survival import cb_e7 as E7
    cfg = json.loads(Path(a.config).read_text())
    base = json.loads((ROOT / cfg["settings_of"]).read_text())
    tasks = base["settings"]["tasks"]
    for x in tasks.values():
        if x["level"] in E6.FORBIDDEN_USE["levels"] or any(int(s) >= E6.FORBIDDEN_USE["seed_from"] for s in x["seeds"]):
            raise SystemExit("the recheck may not use K8-C60 or a seed from 2001 up")
    out = Path(a.out).resolve()
    arms = list(cfg["arms"])
    old = json.loads((ROOT / cfg["state"]).read_text())["combos"]
    sf = out / "state.json"
    state = json.loads(sf.read_text()) if sf.is_file() else {"runs": {arm: {} for arm in arms}, "batches": []}
    merged = lambda: {arm: {k: [*old[arm]["runs"].get(k, []), *state["runs"][arm].get(k, [])]  # noqa: E731
                            for k in {*old[arm]["runs"], *state["runs"][arm]}} for arm in arms}
    if a.report:
        print(json.dumps(report(merged(), tasks, arms[0], arms[1]), indent=1))
        return 0

    import cb_e7 as DRIVER
    import cb_test_e6 as TEST
    from adamas_unit.model import load_env
    from orchestra.sandbox import breach
    from orchestra.sandbox.guard import require_sandbox
    from survival import cb as CB
    from survival import cb_run as RUN
    from survival import cost as COST
    head = TEST.commit_guard(out, a.move_commit)
    load_env()
    os.environ["UNIT_MODEL"] = base["models"]["executor"]
    require_sandbox("ContextBench recheck " + out.name)
    CB.ensure()
    prices = COST.load()
    hs = RUN.handoff_settings()
    cheapest = min([prices.of(base["models"]["executor"])[0], *(prices.of(v["model"])[0] for v in (hs.get("subagent_models") or {}).values())]) / COST.SCALE
    # ``lost``: [{"run", "prompt_tokens", "why"}] -- what a run that ended without a result had used; written by hand from its ledger, counted under the cap
    used = lambda: sum(r["prompt_tokens"] for rs in state["runs"].values() for v in rs.values() for r in v) + sum(x["prompt_tokens"] for x in state.get("lost") or [])  # noqa: E731
    have = lambda arm, x, s: len(merged()[arm].get(f"{x['level']}:{s}", []))  # noqa: E731
    low = lambda arm: min(have(arm, x, s) for x in tasks.values() for s in x["seeds"])  # noqa: E731
    total = lambda arm: sum(have(arm, x, s) for x in tasks.values() for s in x["seeds"])  # noqa: E731
    print(json.dumps({"commit": head, "prices": prices.sha256[:16], "arms": cfg["arms"], "target": cfg["target"]}), flush=True)
    rounds: list[str] = []
    stop = ""

    def one(arm: str, x: dict, seeds: list[int], batch_cap: int) -> tuple[list[dict], str]:
        rid = f"{out.name}-{arm}-{x['level']}"
        cap = int(x["cost_limit"] / cheapest) + 1
        f = RUN.OUT / rid / "runs.jsonl"
        since = len(f.read_text().splitlines()) if f.is_file() else 0
        cmd = [sys.executable, str(ROOT / "scripts" / "cb_run.py"), "--round", rid, "--arm", "evolved", "--handoff", "--skills", str(ROOT / cfg["arms"][arm]),
               "--skills-id", arm, "--tokens", str(cap), "--parallel", str(max(2, int(base["parallel"]))), "--min-cap", str(min(cap, batch_cap // len(seeds))),
               "--batch-tokens", str(batch_cap), "--cost-limit", str(x["cost_limit"]), "--max-folds", str(x["max_folds"]), "--max-handoffs", str(x["max_handoffs"])]
        for seed in seeds:
            cmd += ["--run", f"{x['family']}:{x['level']}:{seed}"]
        p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        (out / "batches").mkdir(parents=True, exist_ok=True)
        with (out / "batches" / f"{rid}.log").open("a", encoding="utf-8") as fh:
            fh.write(p.stdout + "\n" + p.stderr + "\n")
        if rid not in rounds:
            rounds.append(rid)
        stopped = [ln for ln in p.stdout.splitlines() if ln.startswith("STOPPED: ")]
        return DRIVER.round_results(rid, since), (stopped[-1][9:] if stopped else ("" if p.returncode == 0 else f"cb_run.py exit code {p.returncode}"))

    while not stop:
        todo = sorted((low(arm), total(arm), i, arm) for i, arm in enumerate(arms) if low(arm) < cfg["target"])
        if not todo:
            break
        arm = todo[0][3]                                 # the arm furthest behind; within it only the instances that are behind (a lost run is made up first)
        seeds_of = {x["level"]: [s for s in x["seeds"] if have(arm, x, s) <= low(arm)] for x in tasks.values()}
        need = [x for x in tasks.values() if seeds_of[x["level"]]]
        seen = lambda lv: [r["prompt_tokens"] for rs in merged().values() for k, v in rs.items() if k.split(":")[0] == lv for r in v]  # noqa: E731
        est = {x["level"]: int(1.15 * max(seen(x["level"]))) * len(seeds_of[x["level"]]) for x in need}
        left = cfg["max_tokens"] - used()
        print("ESTIMATE " + json.dumps({"arm": arm, "runs": {k: len(v) for k, v in seeds_of.items() if v}, "prompt_tokens_expected": est, "used": used(), "cap": cfg["max_tokens"], "left": left}), flush=True)
        if left < sum(est.values()):
            stop = f"token cap of the recheck: {used()} of {cfg['max_tokens']} used, {left} left; the next batch ({arm}) is expected to use about {sum(est.values())}"
            break
        share = {lv: int(left * v / sum(est.values())) for lv, v in est.items()}
        with ThreadPoolExecutor(max_workers=len(need)) as pool:
            got = list(pool.map(lambda x: one(arm, x, seeds_of[x["level"]], share[x["level"]]), need))
        for x, (results, why) in zip(need, got):
            figs = [E7.figures(r) for r in results]
            for f in figs:
                state["runs"][arm].setdefault(f"{f['level']}:{f['seed']}", []).append(f)
            bad = next((f for f in figs if f["void"] or f["warning"] or f["critical"] or not f["usable"] or f["note"]["replies_longer_than_reserved"]), None)
            stop = stop or why or (f"run {bad['run']} is not a clean run" if bad else "") or ("" if len(figs) == len(seeds_of[x["level"]]) else "runs of the batch have no result")
        state["batches"].append({"arm": arm, "levels": [x["level"] for x in need], "used": used()})
        out.mkdir(parents=True, exist_ok=True)
        sf.write_text(json.dumps(state, indent=1))
        print("BATCH " + json.dumps({"arm": arm, "scores": {k: [round(r["reward"], 3) for r in v] for k, v in sorted(state["runs"][arm].items())}, "used": used()}), flush=True)
    print(json.dumps(report(merged(), tasks, arms[0], arms[1]), indent=1))
    dirs = [d for rid in rounds for d in sorted((RUN.OUT / rid).glob("r*")) if (d / "result.json").is_file()]
    print(breach.report_section([breach.scan_run(d, run_id=f"cb-{d.parent.name}-{d.name}", write=False) for d in dirs]))
    import cb_evolve as OLD
    print(OLD.policy_section(dirs))
    if stop:
        print("STOPPED: " + stop)
    return 1 if stop else 0


if __name__ == "__main__":
    raise SystemExit(main())
