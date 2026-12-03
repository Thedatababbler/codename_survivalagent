#!/usr/bin/env python
"""The no-regression check of e6's g01, run again with wider caps (user decision 2026-12-03, third).

``configs/cb_regress_e6.json``: g01 and pi_0, one run each on log_triage L6400 and sudoku t100, seed 2001, both on
the unified interface (``--arm evolved --handoff``: the same code path). A task's two runs go side by side; the cap
of a run is the task's, or less when the check's own cap (``max_tokens``) leaves less. Runs from a fixed commit;
a run that is already there is not repeated. No evolution.

    python scripts/cb_regress_e6.py --out outputs/cb_test/e6r            # run what is missing
    python scripts/cb_regress_e6.py --out outputs/cb_test/e6r --report   # figures only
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

import cb_test_e6 as T  # noqa: E402

CONFIG = ROOT / "configs" / "cb_regress_e6.json"


def report(out: Path, cfg: dict) -> dict:
    from survival import cost as COST

    prices = COST.load()
    rows = [T.figures(out, g["name"], ln, prices) for g in cfg["groups"] for ln in T.lines_of(out, g["name"])]
    rep = {"runs": rows, "prompt_tokens_used": sum(r["prompt_tokens"] for r in rows), "max_tokens": cfg["max_tokens"],
           "cost_unit": prices.unit, "prices_sha256": prices.sha256}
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
    head = T.commit_guard(out)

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
    require_sandbox("ContextBench no-regression check of e6")
    CB.ensure()
    prices = COST.load()
    for m in cfg["models"].values():
        prices.of(m)
    for g in cfg["groups"]:
        POLICY.functions_of(load_skillset(ROOT / g["skills"]))
    for t in cfg["tasks"]:
        CB.instance(t["family"], t["level"], cfg["seed"])
    print(json.dumps({"commit": head, "prices": prices.sha256[:16], "models": cfg["models"]}), flush=True)

    def used() -> int:
        return sum(ln["prompt_tokens"] for g in cfg["groups"] for ln in T.lines_of(out, g["name"]))

    stop = ""
    for t in cfg["tasks"]:
        todo = [g for g in cfg["groups"] if not any((ln["family"], ln["level"], ln["seed"]) == (t["family"], t["level"], cfg["seed"])
                                                    for ln in T.lines_of(out, g["name"]))]
        if not todo:
            continue
        cap = min(t["cap"], (cfg["max_tokens"] - used()) // len(todo))
        if cap < t["cap"] // 2:
            stop = f"token cap of the check: {used()} of {cfg['max_tokens']} used, too little left for {t['family']} {t['level']}"
            break
        procs = []
        for g in todo:
            rid = f"{out.name}-{g['name']}"
            cmd = [sys.executable, str(ROOT / "scripts" / "cb_run.py"), "--round", rid, "--arm", "evolved", "--tokens", str(cap), "--batch-tokens", str(cap),
                   "--parallel", "2", "--min-cap", str(cap), "--handoff", "--skills", str(ROOT / g["skills"]), "--skills-id", g["name"],
                   "--run", f"{t['family']}:{t['level']}:{cfg['seed']}"]
            (out / "batches").mkdir(parents=True, exist_ok=True)
            log = (out / "batches" / f"{rid}.log").open("a", encoding="utf-8")
            print(f"{g['name']}: {t['family']} {t['level']}, cap {cap}", flush=True)
            procs.append((g["name"], len(T.lines_of(out, g["name"])), subprocess.Popen(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)))
        for name, n0, p in procs:
            code = p.wait()
            new = T.lines_of(out, name)[n0:]
            for ln in new:
                print(json.dumps({"group": name, **{k: ln[k] for k in ("family", "level", "seed", "reward", "exit_status", "ops", "prompt_tokens",
                                                                       "completion_tokens", "cost", "compactions", "warning", "critical", "void")}}), flush=True)
                if ln["void"] or ln["warning"] or ln["critical"]:
                    stop = stop or f"{name} run {ln['run']}: breach warnings ({ln['warning']} WARNING, {ln['critical']} CRITICAL)"
            if not new:
                stop = stop or f"{name}: {t['family']} {t['level']} has no result (cb_run.py exit code {code})"
            # a run that used its whole cap is a result of this check, not a reason to stop it
        if stop:
            break
    rep = report(out, cfg)
    print(json.dumps(rep, indent=1), flush=True)
    dirs = [RUN.OUT / f"{out.name}-{g['name']}" / ln["run"] for g in cfg["groups"] for ln in T.lines_of(out, g["name"])]
    print(breach.report_section([breach.scan_run(d, run_id=f"cb-{d.parent.name}-{d.name}", write=False) for d in dirs]))
    import cb_evolve as OLD
    print(OLD.policy_section([d for d in dirs if (d / "policy_log.jsonl").is_file()]))
    print("STOPPED: " + stop if stop else "DONE")
    return 1 if stop else 0


if __name__ == "__main__":
    sys.exit(main())
