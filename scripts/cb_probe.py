#!/usr/bin/env python3
"""Probe of further kinds of task under a cost limit (user decision 2026-12-07; docs/survival_local_handoff.md
section 18, docs/CONTEXTBENCH.md section 32). SPENDS QUOTA unless --plan / --report.

    python scripts/cb_probe.py --config configs/cb_probe_p1.json --out outputs/cb_probe/p1 --phase free      # pi_0 without a cost limit
    python scripts/cb_probe.py --config configs/cb_probe_p1.json --out outputs/cb_probe/p1 --measure         # C, F, the longest reply (spends nothing)
    python scripts/cb_probe.py --config configs/cb_probe_p1.json --out outputs/cb_probe/p1 --phase limited   # the groups under share x C
    python scripts/cb_probe.py --config configs/cb_probe_p1.json --out outputs/cb_probe/p1 --report

Two phases, each from a fixed commit. ``free``: for every task whose settings hold no measured C, pi_0 on the
unified interface without a cost limit, once per probe seed. ``--measure`` reads those runs: C (the median cost), F
(the median number of folds), the longest reply of the executor in the program's own count (what
``output_grant`` of configs/contextbench.yaml must cover). The figures are then written into the settings by hand
and committed. ``limited``: every group under ``share`` x C, with the fold limit (half of F, rounded up) and the
handoff limit (half of the operations, rounded up) taken as for needle_retention, once per probe seed.

The cap is in prompt tokens as the server counts them and holds strictly. The probe stops at a void run, a breach
warning, a run that used its whole token cap, a reply longer than reserved, and a run not graded from snapshots.
The seeds are the probe's own (from 5001): never those of an evolution, a calibration or a test.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

FORBIDDEN_LEVELS = {"K8-C60"}
PI0 = "configs/cb_skills_pi0"


def check(cfg: dict) -> None:
    if any(not 5001 <= int(s) < 6000 for s in cfg["seeds"]):
        raise SystemExit("a probe uses its own seeds (5001-5999)")
    for name, t in cfg["tasks"].items():
        if t["level"] in FORBIDDEN_LEVELS:
            raise SystemExit(f"{name}: {t['level']} is the test's level")
        m = t.get("measured")
        if m:
            if m["max_folds"] != -(-int(2 * m["F"]) // 4) or m["max_handoffs"] != -(-t["operations"] // 2):
                raise SystemExit(f"{name}: the fold limit is half of F and the handoff limit half of the operations, both rounded up")
    if cfg["groups"][0]["name"] != "pi0" or cfg["groups"][0]["skills"] != PI0:
        raise SystemExit("the first group is pi_0")


def batches(cfg: dict, phase: str) -> list[dict]:
    out = []
    for name, t in cfg["tasks"].items():
        m = t.get("measured")
        if phase == "free":
            if not m:
                out.append({"round": f"free-{name}", "task": name, "group": "pi0", "arm": "evolved", "skills": PI0, "flags": ["--handoff"],
                            "token_cap": t["free_token_cap"], "expect": t["free_expect"], "cost_limit": 0, "max_folds": 0, "max_handoffs": 0})
            continue
        if not m:
            raise SystemExit(f"{name}: no measured C in the settings (run the phase `free`, then --measure)")
        limit = round(cfg["share"] * m["C"])
        for g in cfg["groups"]:
            flags = [*g["flags"], "--cost-limit", str(limit)]
            if g["arm"] != "none":
                flags += ["--max-folds", str(m["max_folds"]), "--max-handoffs", str(m["max_handoffs"])]
            out.append({"round": f"{g['name']}-{name}", "task": name, "group": g["name"], "arm": g["arm"], "skills": g["skills"], "flags": flags,
                        "token_cap": t["limited_token_cap"], "expect": t["limited_expect"], "cost_limit": limit,
                        "max_folds": m["max_folds"] if g["arm"] != "none" else 0, "max_handoffs": m["max_handoffs"] if g["arm"] != "none" else 0})
    return out


def lines_of(out: Path, rid: str) -> list[dict]:
    from survival import cb_run as RUN

    f = RUN.OUT / f"{out.name}-{rid}" / "runs.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.is_file() else []


def results_of(out: Path, rid: str) -> list[tuple[Path, dict]]:
    from survival import cb_run as RUN

    d = RUN.OUT / f"{out.name}-{rid}"
    return [(d / ln["run"], json.loads((d / ln["run"] / "result.json").read_text())) for ln in lines_of(out, rid)]


def longest_reply(run_dir: Path) -> int:
    """The longest reply of the executor as the budget counts it (its text and its commands; cb_agent.query)."""
    from survival import cb as CB

    t = json.loads((run_dir / "executor" / "trajectory.json").read_text())
    best = 0
    for m in t["messages"]:
        if m.get("role") != "assistant":
            continue
        text = str(m.get("content") or "")
        acts = (m.get("extra") or {}).get("actions")
        if acts is None:
            acts = [json.loads(c["function"]["arguments"]) for c in m.get("tool_calls") or []]
        text += "".join("\n" + str(a.get("command") or "") for a in acts)
        best = max(best, CB.count([{"role": "assistant", "content": text}]) if text else 0)
    return best


def measure(out: Path, cfg: dict) -> dict:
    rep = {}
    for name, t in cfg["tasks"].items():
        rs = results_of(out, f"free-{name}")
        if not rs:
            continue
        costs, folds = [r["cost"]["total"] for _, r in rs], [r["counts"]["compactions"] for _, r in rs]
        f = statistics.median(folds)
        rep[name] = {"runs": [{"seed": r["seed"], "score": round(float(r["reward"]), 4), "cost": r["cost"]["total"], "folds": r["counts"]["compactions"],
                               "ops": f"{r['ops_delivered']}/{r['ops_total']}", "prompt_tokens": r["tokens"]["prompt"], "ended": r["exit_status"],
                               "longest_reply": longest_reply(d), "executor_calls": r["counts"]["calls"],
                               "on_disk": (r.get("compliance") or {}).get("task_content_on_disk"), "violation": (r.get("compliance") or {}).get("violation")} for d, r in rs],
                     "C": round(statistics.median(costs)), "F": f, "max_folds": -(-int(2 * f) // 4), "operations": rs[0][1]["ops_total"],
                     "max_handoffs": -(-rs[0][1]["ops_total"] // 2)}
    return rep


def score_curve(r: dict) -> list:
    """[operations delivered, score so far] is not kept by a run; what a run gives is its final score and how far it got."""
    return [r["ops_delivered"], r["ops_total"], round(float(r["reward"]), 4)]


def report(out: Path, cfg: dict) -> dict:
    rows, cells = [], {}
    for b in batches(cfg, "limited"):
        for d, r in results_of(out, b["round"]):
            k, ho, comp = r.get("constraints") or {}, r.get("handoff") or {}, r.get("compliance") or {}
            ln = next(x for x in lines_of(out, b["round"]) if x["run"] == r["run"])
            rows.append({"task": b["task"], "group": b["group"], "seed": r["seed"], "run": r["run"], "score": round(float(r["reward"]), 4),
                         "delivered": r["ops_delivered"], "operations": r["ops_total"], "share_delivered": round(r["ops_delivered"] / r["ops_total"], 4),
                         "cost": r["cost"]["total"], "cost_limit": b["cost_limit"], "cost_exhausted": bool(k.get("cost_exhausted")),
                         "folds": r["counts"]["compactions"], "max_folds": b["max_folds"], "handoffs": ho.get("handoffs", 0), "handoffs_failed": ho.get("handoffs_failed", 0),
                         "truncations": k.get("truncations"), "replies_over_reservation": k.get("replies_over_reservation"),
                         "fell_back": (r.get("policy") or {}).get("fallbacks", 0), "ended": r["exit_status"], "prompt_tokens": r["tokens"]["prompt"],
                         "answered": (r.get("rewards") or {}).get("n_answered"), "questions": (r.get("rewards") or {}).get("total"),
                         "disk_forbidden": comp.get("disk_forbidden_by_task"), "on_disk": comp.get("task_content_on_disk"), "violation": comp.get("violation"),
                         "warning": ln["warning"], "critical": ln["critical"], "void": ln["void"]})
    for r in rows:
        c = cells.setdefault(r["task"], {}).setdefault(r["group"], {"scores": [], "delivered": [], "violations": 0})
        c["scores"].append(r["score"])
        c["delivered"].append(r["share_delivered"])
        c["violations"] += int(bool(r["violation"]))
    verdict = {}
    for task, groups in cells.items():
        means = {g: sum(c["scores"]) / len(c["scores"]) for g, c in groups.items()}
        for g, c in groups.items():
            c["mean"] = round(means[g], 4)
        verdict[task] = {"means": {g: round(v, 4) for g, v in means.items()}, "spread": round(max(means.values()) - min(means.values()), 4),
                         "spread_at_least_0.15": max(means.values()) - min(means.values()) >= 0.15,
                         "highest_mean": round(max(means.values()), 4), "violations": sum(c["violations"] for c in groups.values()),
                         "score_against_share_delivered": sorted([r["share_delivered"], r["score"], r["group"]] for r in rows if r["task"] == task)}
    rep = {"runs": rows, "verdict_figures": verdict, "free": measure(out, cfg), "prompt_tokens_used": used(out, cfg)}
    (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


def used(out: Path, cfg: dict) -> int:
    rounds = {b["round"] for ph in ("free", "limited") for b in _safe(cfg, ph)}
    return int(cfg.get("used_before", 0)) + sum(ln["prompt_tokens"] for r in rounds for ln in lines_of(out, r))


def _safe(cfg: dict, phase: str) -> list[dict]:
    try:
        return batches(cfg, phase)
    except SystemExit:
        return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--phase", choices=("free", "limited"))
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--move-commit", action="store_true", help="take the probe up at a later commit (refused when the code of a run differs)")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    check(cfg)
    if a.plan:
        for ph in ("free", "limited"):
            for b in _safe(cfg, ph):
                print(json.dumps({"phase": ph, **{k: b[k] for k in ("round", "cost_limit", "max_folds", "max_handoffs", "arm", "skills", "flags", "token_cap", "expect")}}))
        return 0
    out = Path(a.out).resolve()
    if a.measure:
        print(json.dumps(measure(out, cfg), indent=1))
        return 0
    if a.report:
        print(json.dumps(report(out, cfg), indent=1))
        return 0
    if not a.phase:
        raise SystemExit("--phase free | limited")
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
    require_sandbox("ContextBench probe of further kinds of task")
    CB.ensure()
    prices = COST.load()
    for g in cfg["groups"]:
        if g["skills"]:
            POLICY.functions_of(load_skillset(ROOT / g["skills"]))
    for t in cfg["tasks"].values():
        for seed in cfg["seeds"]:
            CB.instance(t["family"], t["level"], seed)
    state_file = out / "state.json"
    st = json.loads(state_file.read_text()) if state_file.is_file() else {"prices": prices.sha256, "stopped": ""}
    COST.same_list(st["prices"], prices, str(state_file))
    print(json.dumps({"commit": head, "phase": a.phase, "prices": prices.sha256[:16], "models": cfg["models"]}), flush=True)
    todo = batches(cfg, a.phase)
    stop = ""
    (out / "batches").mkdir(parents=True, exist_ok=True)
    for b in todo:
        t = cfg["tasks"][b["task"]]
        have = {ln["seed"] for ln in lines_of(out, b["round"])}
        seeds = [s for s in cfg["seeds"] if s not in have]
        if not seeds:
            continue
        left = cfg["max_tokens"] - used(out, cfg)
        print(f"ESTIMATE {b['round']}: {len(seeds)} run(s), about {b['expect']} prompt tokens each ({b['expect'] * len(seeds)} together; calls x mean context); "
              f"used {used(out, cfg)} of {cfg['max_tokens']}, {left} left", flush=True)
        if left < b["token_cap"]:
            stop = f"token cap of the probe: {used(out, cfg)} of {cfg['max_tokens']} used, not enough left for a run of {b['round']} (cap of a run {b['token_cap']})"
            break
        rid = f"{out.name}-{b['round']}"
        cmd = [sys.executable, str(ROOT / "scripts" / "cb_run.py"), "--round", rid, "--arm", b["arm"], "--tokens", str(b["token_cap"]),
               "--batch-tokens", str(left), "--parallel", str(max(2, int(cfg["parallel"]))), "--min-cap", str(b["token_cap"]), *b["flags"]]
        if b["skills"]:
            cmd += ["--skills", str(ROOT / b["skills"]), "--skills-id", b["group"]]
        for s in seeds:
            cmd += ["--run", f"{t['family']}:{t['level']}:{s}"]
        n0 = len(lines_of(out, b["round"]))
        with (out / "batches" / f"{rid}.log").open("a", encoding="utf-8") as log:
            code = subprocess.run(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT).returncode
        new = lines_of(out, b["round"])[n0:]
        for ln in new:
            k = ln.get("constraints") or {}
            print(json.dumps({"round": b["round"], "seed": ln["seed"], "reward": ln["reward"], "exit_status": ln["exit_status"], "ops": ln["ops"], "cost": ln["cost"],
                              "prompt_tokens": ln["prompt_tokens"], "compactions": ln["compactions"], "handoffs": ln.get("handoffs"),
                              "cost_exhausted": k.get("cost_exhausted"), "warning": ln["warning"], "critical": ln["critical"]}), flush=True)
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
    dirs = [d for b in todo for d, _ in results_of(out, b["round"])]
    print(breach.report_section([breach.scan_run(d, run_id=f"cb-{d.parent.name}-{d.name}", write=False) for d in dirs]))
    import cb_evolve as OLD
    print(OLD.policy_section([d for d in dirs if json.loads((d / "result.json").read_text()).get("policy")]))
    print(json.dumps({"prompt_tokens_used": used(out, cfg)}), flush=True)
    print("STOPPED: " + stop if stop else f"DONE: phase {a.phase} is over")
    return 1 if stop else 0


if __name__ == "__main__":
    raise SystemExit(main())
