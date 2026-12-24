#!/usr/bin/env python3
"""The test after e10 (user decision 2026-12-20; docs/CONTEXTBENCH.md section 40). SPENDS quota.

    python scripts/cb_test_e10.py --out outputs/cb_test/e10test [--plan] [--report] [--resume "<why>"]

First pi0 measures C on every instance (runs under a limit never reached), then every group runs every instance
under W = 3 x C and T = 0.5 x C, the groups taking turns; the repeated instances are run until each group has three
runs of them under each limit. Every run is made like e10's (a cost limit, numeric cost readings, marked branches)
from a fixed commit (``<out>/commit.json``). Taken up again with the same command: runs with a result are kept, a run
without one is made again (same instance, group and limit) and its tokens are counted from its ledger.

Stops only on a CRITICAL breach, on the cap, or when one run fails ``fail_in_a_row`` times in a row for a reason that
is not the usage limit (every account at its limit pauses the test: a probe every ``quota_probe_seconds``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

T95 = [0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
       2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]
CAL = "C"
_HOME: dict[str, str] = {}      # group -> the earlier test whose runs it reuses (e11's test, 2026-12-24); empty = every group runs here


def set_reuse(cfg: dict) -> None:
    """``reuse: {"out": <earlier test's out>, "groups": [...]}``: these groups' runs (and pi0's runs that measured C)
    are the earlier test's; they are read from there and never run here (e11's test reuses the Sonnet test)."""
    _HOME.clear()
    r = cfg.get("reuse") or {}
    for g in r.get("groups") or []:
        _HOME[g] = Path(r["out"]).name


# ---------------------------------------------------------------------------------------------- the plan
def cap_of(cfg: dict) -> int | None:
    """The token cap of the test; ``max_tokens: null`` = none (user decision 2026-12-20: 测试不要设置token上限了 放开跑)."""
    return None if cfg.get("max_tokens") is None else int(cfg["max_tokens"])


def check(cfg: dict) -> None:
    names = [g["name"] for g in cfg["groups"]]
    if len(set(names)) != len(names) or "pi0" not in names or any(c not in names for c in cfg["candidates"]):
        raise SystemExit("the groups' names differ, pi0 is one of them, and so are the candidates")
    kinds = {x["kind"] for x in cfg["levels"].values()}
    if any(not set(g.get("kinds") or kinds) <= kinds for g in cfg["groups"]):
        raise SystemExit("a group's kinds are kinds of the test's levels")
    if any(g not in names for g in (cfg.get("reuse") or {}).get("groups") or []) or any(c in ((cfg.get("reuse") or {}).get("groups") or []) for c in cfg["candidates"]):
        raise SystemExit("a reused group is one of the groups and not a candidate")
    for lv, x in cfg["levels"].items():
        if any(not 4101 <= int(s) < 5000 for s in x["seeds"]) or any(s not in x["seeds"] for s in x["repeat"]):
            raise SystemExit(f"{lv}: the test's seeds are from 4101; a repeated seed is one of the level's")


def round_id(out: Path, group: str, level: str, tier: str, seed: int) -> str:
    """One round per instance, limit and group (runs side by side never share a round, as in e10)."""
    return f"{_HOME.get(group, out.name)}-{group}-{level}__{tier}-s{seed}"


def plan(cfg: dict) -> tuple[list[dict], list[dict]]:
    """(the runs that measure C, the runs of the groups), in order. A job is done when its round holds ``n`` results
    of its seed."""
    cal, main = [], []
    for lv, x in cfg["levels"].items():
        for s in x["seeds"]:
            for n in range(1, int(cfg["calibration_reps"]) + 1):
                cal.append({"group": "pi0", "level": lv, "seed": int(s), "tier": CAL, "n": n})
    groups = [g["name"] for g in cfg["groups"]]
    only = {g["name"]: set(g["kinds"]) for g in cfg["groups"] if g.get("kinds")}     # a group run on some kinds only (e11's test)
    turn = 0
    for n in range(1, int(cfg["reps_of_repeated"]) + 1):
        for lv, x in cfg["levels"].items():
            for s in (x["seeds"] if n == 1 else x["repeat"]):
                for t in cfg["tiers"]:
                    # the groups take turns: the group that goes first moves on by one with every instance and limit
                    for g in groups[turn % len(groups):] + groups[:turn % len(groups)]:
                        if g in only and x["kind"] not in only[g]:
                            continue
                        main.append({"group": g, "level": lv, "seed": int(s), "tier": t, "n": n})
                    turn += 1
    return cal, main


def lines(out: Path, group: str, level: str, tier: str, seed: int) -> list[dict]:
    from survival import cb_run as RUN

    f = RUN.OUT / round_id(out, group, level, tier, seed) / "runs.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.is_file() else []


def have(out: Path, j: dict) -> int:
    return len(lines(out, j["group"], j["level"], j["tier"], j["seed"]))


def result_of(out: Path, group: str, level: str, tier: str, seed: int, run: str) -> dict:
    from survival import cb_run as RUN

    return json.loads((RUN.OUT / round_id(out, group, level, tier, seed) / run / "result.json").read_text())


def C_of(cfg: dict, out: Path) -> dict[str, dict[int, float]]:
    """{level: {seed: C}} for the instances whose calibration runs are all made."""
    C: dict[str, dict[int, float]] = {}
    for lv, x in cfg["levels"].items():
        for s in x["seeds"]:
            got = lines(out, "pi0", lv, CAL, int(s))[: int(cfg["calibration_reps"])]
            if len(got) == int(cfg["calibration_reps"]):
                costs = [float(result_of(out, "pi0", lv, CAL, int(s), ln["run"])["cost"]["total"]) for ln in got]
                C.setdefault(lv, {})[int(s)] = round(sum(costs) / len(costs), 1)
    return C


def limit_of(cfg: dict, C: dict, j: dict) -> float:
    if j["tier"] == CAL:
        return float(cfg["unlimited_cost"])
    return round(float(cfg["tiers"][j["tier"]]) * C[j["level"]][j["seed"]], 1)


def lost_tokens(cfg: dict, out: Path) -> list[dict]:
    """Every run directory of the test without a result, with the prompt tokens its ledger booked."""
    from survival import cb_run as RUN

    rows = []
    for rd in sorted(RUN.OUT.glob(f"{out.name}-*")):
        for d in sorted(p for p in rd.glob("r*") if p.is_dir()):
            if (d / "result.json").is_file():
                continue
            led = d / "ledger.json"
            used = int(json.loads(led.read_text())["state"]["used"]) if led.is_file() else 0
            rows.append({"round": rd.name, "run": d.name, "tokens_counted": used})
    return rows


def used(cfg: dict, out: Path) -> int:
    from survival import cb_run as RUN

    got = 0
    for f in RUN.OUT.glob(f"{out.name}-*/runs.jsonl"):
        got += sum(int(json.loads(x)["prompt_tokens"]) for x in f.read_text().splitlines())
    return got + sum(r["tokens_counted"] for r in lost_tokens(cfg, out))


# ---------------------------------------------------------------------------------------------- taken up at a later commit
SAME_EXCEPT = ("max_tokens", "_comment")      # what may change in the test's config between two commits of one test


def config_moves_ok(old: dict, new: dict) -> bool:
    """The config of a test may differ between two commits only in its cap and its comment."""
    strip = lambda c: {k: v for k, v in c.items() if k not in SAME_EXCEPT}  # noqa: E731
    return strip(old) == strip(new)


def move_commit(out: Path, config: Path, why: str) -> None:
    """A test is taken up at a later commit (2026-12-20: the cap of the test after e10 taken away). Allowed when
    nothing a run executes differs between the two commits (the files of a run and every skill set) and the test's
    config differs at most in ``SAME_EXCEPT``; the earlier commit and the reason go to ``commit_moves.jsonl``."""
    import cb_test_e6 as TEST

    f = out / "commit.json"
    rec = json.loads(f.read_text())
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if rec["commit"] == head:
        return
    rel = str(config.resolve().relative_to(ROOT))
    skills = [g["skills"] for g in json.loads(config.read_text())["groups"] if g["skills"]]       # the skill sets this test runs
    diff = subprocess.run(["git", "diff", "--name-only", rec["commit"], head, "--", *TEST.RUN_CODE, *skills], cwd=ROOT, capture_output=True, text=True)
    changed = [x for x in diff.stdout.split() if x not in TEST.NOT_RUN_CODE]
    if diff.returncode != 0 or changed:
        raise SystemExit(f"between {rec['commit'][:12]} and {head[:12]} the code of a run differs ({', '.join(changed) or diff.stderr.strip()}): not taken up here")
    old = subprocess.run(["git", "show", f"{rec['commit']}:{rel}"], cwd=ROOT, capture_output=True, text=True)
    if old.returncode != 0 or not config_moves_ok(json.loads(old.stdout), json.loads(config.read_text())):
        raise SystemExit(f"{rel} differs between {rec['commit'][:12]} and {head[:12]} in more than {', '.join(SAME_EXCEPT)}: not taken up here")
    with (out / "commit_moves.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "from": rec["commit"], "to": head, "why": why}) + "\n")
    f.write_text(json.dumps({"commit": head, "directory": str(ROOT)}))


# ---------------------------------------------------------------------------------------------- the report
def stats(xs: list[float]) -> dict:
    n = len(xs)
    if not n:
        return {"n": 0}
    m = sum(xs) / n
    if n < 2:
        return {"n": n, "mean": round(m, 4), "se": None, "ci95": None}
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    se = sd / math.sqrt(n)
    h = (T95[n - 1] if n - 1 < len(T95) else 1.96) * se
    return {"n": n, "mean": round(m, 4), "se": round(se, 4), "ci95": [round(m - h, 4), round(m + h, 4)]}


def server_cost(run_dir: Path, r: dict, prices: Any) -> float:
    """The cost by the service's token counts (completion tokens with the reasoning tokens) and the same price list."""
    from survival import cost as COST

    models = r.get("models") or {}
    by_role = ((r.get("cost") or {}).get("by_role") or {})
    tot = 0
    for e in json.loads((run_dir / "ledger.json").read_text())["events"]:
        if e.get("event") != "charge":
            continue
        acc = str(e.get("account") or "executor")
        m = (by_role.get(acc) or {}).get("model") or models.get(acc) or models.get("executor")
        tot += prices.cost(m, int(e.get("prompt_tokens") or 0), int(e.get("completion_tokens") or 0))
    return float(COST.shown(tot))


def runs_of(cfg: dict, out: Path, prices: Any) -> list[dict]:
    from survival import cb_files as FILES
    from survival import cb_run as RUN

    C = C_of(cfg, out)
    rows = []
    for g in [*cfg["groups"], None]:
        for lv, x in cfg["levels"].items():
            for t in ([CAL] if g is None else list(cfg["tiers"])):
                name = "pi0" if g is None else g["name"]
                for ln in [y for s in x["seeds"] for y in lines(out, name, lv, t, int(s))]:
                    d = RUN.OUT / round_id(out, name, lv, t, int(ln["seed"])) / ln["run"]
                    r = json.loads((d / "result.json").read_text())
                    k, comp = r.get("constraints") or {}, r.get("compliance") or {}
                    c = C.get(lv, {}).get(int(ln["seed"]))
                    br = {fn: {m: v["calls"] for m, v in marks.items() if v.get("calls")} for fn, marks in (r.get("branches") or {}).items()}
                    rows.append({"group": "pi0 (C)" if g is None else name, "level": lv, "kind": x["kind"], "tier": t, "seed": int(ln["seed"]), "run": ln["run"],
                                 "score": float(r["reward"]), "delivered": r["ops_delivered"], "operations": r["ops_total"],
                                 "cost": float(r["cost"]["total"]), "server_cost": server_cost(d, r, prices), "cost_limit": k.get("cost_limit"),
                                 "C": c, "cost_share_of_C": round(float(r["cost"]["total"]) / c, 4) if c else None,
                                 "used_up_cost_limit": bool(k.get("cost_exhausted")), "folds": r["counts"]["compactions"],
                                 "handoffs": (r.get("handoff") or {}).get("handoffs", 0), "fell_back": (r.get("policy") or {}).get("fallbacks", 0),
                                 **FILES.counts(d), "broke_task_instructions": bool(comp.get("violation")), "branches": br,
                                 "prompt_tokens": int(ln["prompt_tokens"]), "warning": int(ln.get("warning") or 0), "critical": int(ln.get("critical") or 0)})
    return rows


def report(cfg: dict, out: Path) -> dict:
    from survival import cost as COST

    prices = COST.load()
    rows = runs_of(cfg, out, prices)
    groups = [g["name"] for g in cfg["groups"]]
    kinds = sorted({x["kind"] for x in cfg["levels"].values()})
    tiers = list(cfg["tiers"])
    unit = lambda r: (r["level"], r["seed"], r["tier"])  # noqa: E731 - an instance under one limit: the unit of pairing

    def means(g: str) -> dict[tuple, float]:
        per: dict[tuple, list[float]] = {}
        for r in rows:
            if r["group"] == g:
                per.setdefault(unit(r), []).append(r["score"])
        return {u: sum(v) / len(v) for u, v in per.items()}
    M = {g: means(g) for g in [*groups, "pi0 (C)"]}

    def select(u: tuple, kind: str = "", tier: str = "", level: str = "") -> bool:
        lv, _, t = u
        return (not kind or cfg["levels"][lv]["kind"] == kind) and (not tier or t == tier) and (not level or lv == level)

    def summary(g: str, **sel: str) -> dict | None:
        rs = [r for r in rows if r["group"] == g and select(unit(r), **sel)]
        us = [u for u in M[g] if select(u, **sel)]
        if not rs:
            return None
        n = len(rs)
        br: dict[str, dict[str, int]] = {}
        for r in rs:
            for fn, marks in r["branches"].items():
                for m, c in marks.items():
                    br.setdefault(fn, {})[m] = br.setdefault(fn, {}).get(m, 0) + c
        cs = [r["cost_share_of_C"] for r in rs if r["cost_share_of_C"] is not None]
        return {"instances_x_limits": len(us), "runs": n, "mean": round(sum(M[g][u] for u in us) / len(us), 4),
                "delivered_share": round(sum(r["delivered"] / r["operations"] for r in rs) / n, 4),
                "cost_share_of_C": round(sum(cs) / len(cs), 4) if cs else None, "used_up_cost_limit": sum(1 for r in rs if r["used_up_cost_limit"]),
                "folds": round(sum(r["folds"] for r in rs) / n, 2), "handoffs": round(sum(r["handoffs"] for r in rs) / n, 2),
                "fell_back": sum(r["fell_back"] for r in rs), "file_write_commands": round(sum(r["file_write_commands"] for r in rs) / n, 1),
                "file_look_commands": round(sum(r["file_look_commands"] for r in rs) / n, 1),
                "file_looks_without_result": round(sum(r["file_looks_without_result"] for r in rs) / n, 1),
                "broke_task_instructions": sum(1 for r in rs if r["broke_task_instructions"]), "branches_calls": br,
                "cost": round(sum(r["cost"] for r in rs), 1), "server_cost": round(sum(r["server_cost"] for r in rs), 1),
                "server_over_program": round(sum(r["server_cost"] for r in rs) / max(1e-9, sum(r["cost"] for r in rs)), 4),
                "over_limit_by_server_cost": sum(1 for r in rs if r["cost_limit"] and r["server_cost"] > float(r["cost_limit"])),
                "prompt_tokens": sum(r["prompt_tokens"] for r in rs)}

    rep: dict[str, Any] = {"C": {lv: {str(s): c for s, c in v.items()} for lv, v in C_of(cfg, out).items()},
                           "pi0_enough_budget": {k: summary("pi0 (C)", kind=k) for k in kinds}}
    rep["pi0_enough_budget"]["levels"] = {lv: summary("pi0 (C)", level=lv) for lv in cfg["levels"]}
    rep["groups"] = {}
    for g in groups:
        one = {"kinds": {k: summary(g, kind=k) for k in kinds}, "tiers": {t: summary(g, tier=t) for t in tiers},
               "kind_x_tier": {f"{k}{t}": summary(g, kind=k, tier=t) for k in kinds for t in tiers},
               "levels": {f"{lv}{t}": summary(g, level=lv, tier=t) for lv in cfg["levels"] for t in tiers}, "all": summary(g)}
        ks = [one["kinds"][k]["mean"] for k in kinds if one["kinds"][k]]
        one["score_mean_over_kinds"] = round(sum(ks) / len(ks), 4) if len(ks) == len(kinds) else None
        rep["groups"][g] = one

    def against(cand: str) -> dict:
        res = {}
        for g in groups:
            if g == cand:
                continue
            one = {}
            sels = [("all", {}), *[(f"kind {k}", {"kind": k}) for k in kinds], *[(f"tier {t}", {"tier": t}) for t in tiers],
                    *[(f"kind {k} tier {t}", {"kind": k, "tier": t}) for k in kinds for t in tiers],
                    *[(f"level {lv}", {"level": lv}) for lv in cfg["levels"]],
                    ("all but the unseen level", {"_not": cfg["unseen_level"]})]
            for label, sel in sels:
                nt = sel.pop("_not", "") if "_not" in sel else ""
                us = [u for u in M[cand] if u in M[g] and select(u, **sel) and u[0] != nt]
                d = [M[cand][u] - M[g][u] for u in us]
                if d:
                    s = stats(d)
                    if label == "all" or label.startswith("kind ") and " tier " not in label:
                        a = sum(M[cand][u] for u in us) / len(us)
                        b = sum(M[g][u] for u in us) / len(us)
                        s["gap_closed"] = None if b >= 1.0 else round((a - b) / (1.0 - b), 4)
                    one[label] = s
            res[g] = one
        return res
    rep["paired"] = {c: against(c) for c in cfg["candidates"]}
    scatter = {}
    for g in groups:
        sds = []
        per: dict[tuple, list[float]] = {}
        for r in rows:
            if r["group"] == g:
                per.setdefault(unit(r), []).append(r["score"])
        for u, v in per.items():
            if len(v) > 1:
                m = sum(v) / len(v)
                sds.append({"unit": f"{u[0]}-{u[1]}-{u[2]}", "scores": [round(x, 4) for x in v], "sd": round(math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)), 4)})
        scatter[g] = {"units": sds, "pooled_sd": round(math.sqrt(sum(x["sd"] ** 2 for x in sds) / len(sds)), 4) if sds else None}
    rep["scatter_between_runs"] = scatter
    rep["prompt_tokens_used"] = used(cfg, out)
    rep["lost"] = lost_tokens(cfg, out)
    st = out / "state.json"
    rep["state"] = json.loads(st.read_text()) if st.is_file() else {}
    rep["runs"] = rows
    (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


# ---------------------------------------------------------------------------------------------- running
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "cb_test_e10.json"))
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--resume", default="", help="why the test is taken up again (recorded)")
    ap.add_argument("--move-commit", default="", help="why the test is taken up at a later commit (recorded; the run code must be the same)")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    check(cfg)
    set_reuse(cfg)
    out = Path(a.out).resolve()
    cal, main_jobs = plan(cfg)
    if a.plan:
        exp = lambda j: int(cfg["levels"][j["level"]]["expect"][j["tier"]])  # noqa: E731
        todo = [j for j in cal + main_jobs if j["group"] not in _HOME]
        print(json.dumps({"calibration_runs": len(cal), "group_runs": len(main_jobs), "expected_prompt_tokens": sum(map(exp, cal + main_jobs)),
                          "of_them_calibration": sum(map(exp, cal)), "cap": cfg["max_tokens"],
                          "runs_made_here": len(todo), "expected_here": sum(map(exp, todo))}))
        return 0
    if a.report:
        rep = report(cfg, out)
        print(json.dumps({k: v for k, v in rep.items() if k not in ("runs",)}, indent=1)[:20000])
        return 0

    if a.move_commit:
        move_commit(out, Path(a.config), a.move_commit)
    import cb_e7 as DRIVER
    from adamas_unit.model import load_env
    from orchestra.sandbox import breach
    from orchestra.sandbox.guard import require_sandbox
    from survival import cb as CB
    from survival import cb_e10 as E10
    from survival import cb_policy as POLICY
    from survival import cb_run as RUN
    from survival import cost as COST
    from survival.skills import load_skillset

    head = DRIVER.commit_guard(out)
    load_env()
    os.environ["UNIT_MODEL"] = cfg["models"]["executor"]
    os.environ["SURVIVAL_EXECUTOR_MODEL"] = cfg["models"]["executor"]
    require_sandbox("ContextBench test after e10: " + out.name)
    CB.ensure()
    prices = COST.load()
    prices.of(cfg["models"]["executor"])
    groups = {g["name"]: g for g in cfg["groups"]}
    for g in groups.values():
        if g["skills"]:
            POLICY.functions_of(load_skillset(ROOT / g["skills"]))
    for lv, x in cfg["levels"].items():
        for s in x["seeds"]:
            CB.instance(x["family"], lv, int(s))
    stf = out / "state.json"
    st = json.loads(stf.read_text()) if stf.is_file() else {"commit": head, "prices": prices.sha256, "stopped": "", "resumed": [], "warnings": [],
                                                              "over_limit": [], "failures": []}
    COST.same_list(st["prices"], prices, str(stf))
    if stf.is_file() and a.resume:
        st["resumed"].append({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "why": a.resume})
    st["stopped"] = ""
    lock = threading.Lock()
    save = lambda: stf.write_text(json.dumps(st, indent=1), encoding="utf-8")  # noqa: E731
    save()
    print(json.dumps({"commit": head, "prices": prices.sha256[:16], "models": cfg["models"], "calibration_runs": len(cal), "group_runs": len(main_jobs)}), flush=True)
    flying: dict[int, int] = {}
    C: dict[str, dict[int, float]] = {}

    def stop(why: str) -> None:
        with lock:
            if not st["stopped"]:
                st["stopped"] = why
                save()
                print("STOPPING: " + why, flush=True)

    def one(j: dict) -> None:
        if st["stopped"] or have(out, j) >= j["n"]:
            return
        if j["group"] in _HOME:
            stop(f"{j['group']} {j['level']}-{j['seed']} {j['tier']} #{j['n']}: reused from {_HOME[j['group']]}, which does not hold this run; not run here")
            return
        g = groups[j["group"]]
        x = cfg["levels"][j["level"]]
        exp = int(x["expect"][j["tier"]])
        lim = limit_of(cfg, C, j)
        rid = round_id(out, j["group"], j["level"], j["tier"], j["seed"])
        cmd = [sys.executable, str(ROOT / "scripts" / "cb_run.py"), "--round", rid, "--arm", g["arm"], "--tokens", str(int(x["run_tokens"])),
               "--batch-tokens", str(int(x["run_tokens"])), "--cost-limit", str(lim), "--run", f"{x['family']}:{j['level']}:{j['seed']}"]
        if g["skills"]:
            cmd += ["--handoff", "--skills", str(ROOT / g["skills"]), "--skills-id", g["name"], "--max-handoffs", str(int(cfg["max_handoffs"])),
                    "--numeric-cost", "--branches"]
        fails = 0
        while not st["stopped"]:
            with lock:
                now = used(cfg, out)
                cap = cap_of(cfg)
                if cap is not None and cap - now - sum(flying.values()) < exp:
                    stop(f"token cap: {now} of {cfg['max_tokens']} used, {sum(flying.values())} expected by the runs in flight; the next run "
                         f"({j['group']} {j['level']}-{j['seed']} {j['tier']}) is expected to use about {exp}")
                    return
                key = id(j)
                flying[key] = exp
            n0 = have(out, j)
            before = {d.name for d in (RUN.OUT / rid).glob("r*")}
            print(f"START {j['group']} {j['level']}-{j['seed']} {j['tier']} #{j['n']} limit {lim} (expected {exp}; used {now} of {cap if cap is not None else 'no cap'})", flush=True)
            p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
            with lock:
                flying.pop(key, None)
            (out / "batches").mkdir(parents=True, exist_ok=True)
            with (out / "batches" / f"{rid}.log").open("a", encoding="utf-8") as fh:
                fh.write(p.stdout + "\n" + p.stderr + "\n")
            new = lines(out, j["group"], j["level"], j["tier"], j["seed"])[n0:]
            if new:
                for ln in new:
                    r = result_of(out, j["group"], j["level"], j["tier"], j["seed"], ln["run"])
                    k = r.get("constraints") or {}
                    print("RESULT " + json.dumps({"group": j["group"], "level": j["level"], "seed": j["seed"], "tier": j["tier"], "n": j["n"], "run": ln["run"],
                                                  "score": round(float(r["reward"]), 4), "cost": r["cost"]["total"], "limit": lim,
                                                  "used_up": k.get("cost_exhausted"), "folds": r["counts"]["compactions"], "prompt_tokens": ln["prompt_tokens"],
                                                  "warning": ln.get("warning"), "critical": ln.get("critical"), "at": time.strftime("%H:%M:%SZ", time.gmtime())}), flush=True)
                    with lock:
                        if ln.get("warning"):
                            st["warnings"].append({"round": rid, "run": ln["run"], "warning": ln["warning"]})
                        if float(r["cost"]["total"]) > lim:
                            st["over_limit"].append({"round": rid, "run": ln["run"], "cost": r["cost"]["total"], "limit": lim})
                        save()
                    if ln.get("critical"):
                        stop(f"{rid} run {ln['run']}: {ln['critical']} CRITICAL")
                return
            fresh = [RUN.OUT / rid / n for n in {d.name for d in (RUN.OUT / rid).glob("r*")} - before]
            if E10.quota_exhausted(fresh):
                E10.wait_for_quota(out / "pauses.jsonl", rid, [str(d) for d in fresh], int(cfg["quota_probe_seconds"]), E10.probe_model)
                continue
            fails += 1
            with lock:
                st["failures"].append({"round": rid, "seed": j["seed"], "n": j["n"], "code": p.returncode, "runs": [d.name for d in fresh],
                                       "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tail": p.stderr[-400:]})
                save()
            print(f"FAILED {rid} seed {j['seed']} (try {fails}): exit code {p.returncode}", flush=True)
            if fails >= int(cfg["fail_in_a_row"]):
                stop(f"{rid} seed {j['seed']}: no result {fails} times in a row, not for the usage limit (see state.json failures)")
                return
            time.sleep(60)

    def phase(jobs: list[dict]) -> None:
        # a job whose turn comes waits for an earlier job of the same (group, instance, limit): its count of results
        # decides whether it is still needed
        order: dict[tuple, list[dict]] = {}
        for j in jobs:
            order.setdefault((j["group"], j["level"], j["seed"], j["tier"]), []).append(j)
        chains = [v for v in order.values()]
        heads = sorted(chains, key=lambda v: jobs.index(v[0]))
        with ThreadPoolExecutor(max_workers=int(cfg["parallel"])) as pool:
            list(pool.map(lambda chain: [one(j) for j in chain], heads))

    phase(cal)
    C.update(C_of(cfg, out))
    if not st["stopped"]:
        missing = [f"{lv}-{s}" for lv, x in cfg["levels"].items() for s in x["seeds"] if int(s) not in C.get(lv, {})]
        if missing:
            stop("C is not known for " + ", ".join(missing))
    if not st["stopped"]:
        st["C"] = {lv: {str(s): c for s, c in v.items()} for lv, v in C.items()}
        save()
        print("C " + json.dumps(st["C"]), flush=True)
        # the repeats of round n begin only when round n-1 is done for every group (they take turns as planned)
        for n in range(1, int(cfg["reps_of_repeated"]) + 1):
            phase([j for j in main_jobs if j["n"] == n])
            if st["stopped"]:
                break
    rep = report(cfg, out)
    print(json.dumps({g: {"score": v["score_mean_over_kinds"], "kinds": {k: (s or {}).get("mean") for k, s in v["kinds"].items()}} for g, v in rep["groups"].items()},
                     indent=1), flush=True)
    dirs = [RUN.OUT / rd / ln["run"] for rd in sorted(p.name for p in RUN.OUT.glob(f"{out.name}-*")) for ln in
            ([json.loads(x) for x in (RUN.OUT / rd / "runs.jsonl").read_text().splitlines()] if (RUN.OUT / rd / "runs.jsonl").is_file() else [])]
    print(breach.report_section([breach.scan_run(d, run_id=f"cb-{d.parent.name}-{d.name}", write=False) for d in dirs]))
    print("STOPPED: " + st["stopped"] if st["stopped"] else "DONE: every run of the test is made")
    return 1 if st["stopped"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
