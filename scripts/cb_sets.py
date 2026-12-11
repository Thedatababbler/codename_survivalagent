#!/usr/bin/env python3
"""Fixed groups on a frozen set of instances under hard limits: the reference lines of an evolution and the test
after it (user decision 2026-12-07; docs/survival_local_handoff.md section 18, docs/CONTEXTBENCH.md sections 33-34).
SPENDS QUOTA unless --plan / --report.

    python scripts/cb_sets.py --config <settings.json> --out outputs/cb_test/<name>            # the runs; can be taken up again
    python scripts/cb_sets.py --config <settings.json> --out outputs/cb_test/<name> --report
    python scripts/cb_sets.py --config <settings.json> --plan

The settings name the groups (arm, skill set, flags, whether they may fold and hand off) and the instances (family,
level, seed, kind, the three limits, how many runs each group makes of it). A batch is one group on the instances
of one level that still lack a run of the current round, run side by side; ``first`` names the batches that go
before all others (to set the expected use against the real one). Before every batch its expected use is set
against what is left of the cap (ESTIMATE); a batch the rest cannot hold is not started. A run without a result is
made once more. It stops at a void run, a CRITICAL breach, a run not graded from snapshots, a run whose cost is
above its cost limit, and a batch that stopped for a reason of its own; a WARNING (an attempt the sandbox refused) is counted
and reported, and the runs go on. From a fixed commit.

A set with ``"test": true`` is the only one that may name the test's level and seeds (from 4001); every other set
is refused them.

The report: per group the mean of every kind of task (an instance's figure is the mean of its runs) and the mean
over the kinds; the candidate against every other group paired by instance (difference, standard error, 95%
interval), per kind and over all instances; the share of the gap to a full score that it closes; cost, folds,
handoffs; the scatter between runs of one instance (from the instances with several runs).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

TEST_LEVELS, TEST_SEED_FROM = {"K8-C60"}, 4001
T95 = [0, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
       2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def check(cfg: dict) -> None:
    test = bool(cfg.get("test"))
    ids = [x["id"] for x in cfg["items"]]
    if len(set(ids)) != len(ids) or len({(x["level"], x["seed"]) for x in cfg["items"]}) != len(ids):
        raise SystemExit("an instance stands twice in the set")
    for x in cfg["items"]:
        is_test = x["level"] in TEST_LEVELS or int(x["seed"]) >= TEST_SEED_FROM
        if is_test and not test:
            raise SystemExit(f"{x['id']}: the test's level or a test seed in a set that is not the test")
        if test and not (TEST_SEED_FROM <= int(x["seed"]) < 5000):
            raise SystemExit(f"{x['id']}: the test uses the seeds from 4001 only")
        if not (x["cost_limit"] > 0 and x["max_folds"] > 0 and x["max_handoffs"] > 0 and x["token_cap"] > 0 and x["expect"] > 0 and x["reps"] >= 1 and x["kind"]):
            raise SystemExit(f"{x['id']}: an instance needs its kind, its three limits, a token cap, the expected use and the number of runs")
    names = [g["name"] for g in cfg["groups"]]
    if len(set(names)) != len(names) or any(c not in names for c in [*(cfg.get("candidates") or []), *([cfg["candidate"]] if cfg.get("candidate") else [])]):
        raise SystemExit("the groups' names differ, and the candidate is one of them")


def flags_of(g: dict, x: dict) -> list[str]:
    f = [*g["flags"], "--cost-limit", str(x["cost_limit"])]
    if g["fold"]:
        f += ["--max-folds", str(x["max_folds"])]
    if g["handoff"]:
        f += ["--max-handoffs", str(x["max_handoffs"])]
    return f


def round_of(out: Path, group: str, level: str) -> str:
    return f"{out.name}-{group}-{level}"


def lines_of(out: Path, group: str, level: str) -> list[dict]:
    from survival import cb_run as RUN

    f = RUN.OUT / round_of(out, group, level) / "runs.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.is_file() else []


def have(out: Path, group: str, x: dict) -> int:
    return sum(1 for ln in lines_of(out, group, x["level"]) if ln["seed"] == x["seed"])


FLYING: dict[str, set[str]] = {}       # round in flight -> the runs its index held when the batch began (the others are not lost: they are running)


def plan(cfg: dict, out: Path | None = None, busy: set[tuple[str, str]] | None = None) -> list[dict]:
    """The batches still to run, in order: those of ``first``, then round by round, group by group, level by level."""
    done = (lambda g, x: have(out, g, x)) if out is not None else (lambda g, x: 0)  # noqa: E731
    by_id = {x["id"]: x for x in cfg["items"]}
    out_list, planned = [], {k: 1 for k in (busy or set())}        # a run in flight is not planned again

    def add(g: dict, items: list[dict], rnd: int, why: str) -> None:
        by_level: dict[str, list[dict]] = {}
        for x in items:
            k = (g["name"], x["id"])
            if x["reps"] >= rnd and done(g["name"], x) + planned.get(k, 0) < rnd:
                by_level.setdefault(x["level"], []).append(x)
                planned[k] = planned.get(k, 0) + 1
        for level, xs in by_level.items():
            out_list.append({"group": g["name"], "level": level, "items": xs, "round": rnd, "why": why})
    groups = {g["name"]: g for g in cfg["groups"]}
    for f in cfg.get("first") or []:
        add(groups[f["group"]], [by_id[i] for i in f["items"]], 1, "first: to set the expected use against the real one")
    for rnd in range(1, max(x["reps"] for x in cfg["items"]) + 1):
        if cfg.get("interleave"):
            # 2026-12-11 (user): the groups take turns, so that a change of the service's state does not fall on one
            # group. The instances of a level are cut into fixed chunks (as many as run side by side); the chunks of
            # the levels take turns; every group runs a chunk before the next chunk begins, and the group that goes
            # first moves on by one with every chunk.
            n = max(2, int(cfg.get("chunk") or cfg["parallel"]))
            per: dict[str, list[list[dict]]] = {}
            for x in cfg["items"]:
                if x["reps"] >= rnd:
                    cs = per.setdefault(x["level"], [])
                    if not cs or len(cs[-1]) >= n:
                        cs.append([])
                    cs[-1].append(x)
            chunks = [cs[i] for i in range(max((len(cs) for cs in per.values()), default=0)) for cs in per.values() if i < len(cs)]
            gs = list(cfg["groups"])
            for ci, chunk in enumerate(chunks):
                for g in gs[ci % len(gs):] + gs[:ci % len(gs)]:
                    add(g, chunk, rnd, f"round {rnd}")
            continue
        for g in cfg["groups"]:
            add(g, cfg["items"], rnd, f"round {rnd}")
    return out_list


def lost_runs(cfg: dict, out: Path) -> list[dict]:
    """The runs of the set that were started and have no result (2026-12-11: counted by what they really used, from
    their own ledger; before, by the expected use). Not to be called while a batch is running."""
    from survival import cb_run as RUN
    from survival import service as SERVICE

    rows = []
    for g in cfg["groups"]:
        for lv in sorted({x["level"] for x in cfg["items"]}):
            d = RUN.OUT / round_of(out, g["name"], lv)
            if not (d / "index.jsonl").is_file():
                continue
            got = {ln["run"] for ln in lines_of(out, g["name"], lv)}
            for row in (json.loads(x) for x in (d / "index.jsonl").read_text().splitlines()):
                if row["run"] in got or (d.name in FLYING and row["run"] not in FLYING[d.name]):
                    continue
                led = d / row["run"] / "ledger.json"
                real = int(json.loads(led.read_text())["state"]["used"]) if led.is_file() else 0
                sv = SERVICE.read(d / row["run"])
                rows.append({"group": g["name"], "item": f"{lv}-{row['seed']}", "run": row["run"], "tokens_counted": real,
                             "service_retries": sv["retries"], "service_gave_up": sv["gave_up"]})
    return rows


def service_rows(cfg: dict, out: Path) -> list[dict]:
    """Every failed try of a model call in the set's runs (with and without a result): time, role, group, run."""
    from survival import cb_run as RUN
    from survival import service as SERVICE

    rows = []
    for g in cfg["groups"]:
        for lv in sorted({x["level"] for x in cfg["items"]}):
            d = RUN.OUT / round_of(out, g["name"], lv)
            for f in sorted(d.glob(f"*/{SERVICE.FILE}")):
                rows += [{**r, "group": g["name"], "level": lv, "run": f.parent.name} for r in SERVICE.read(f.parent)["rows"]]
    return rows


def used(cfg: dict, out: Path) -> int:
    st = state(out)
    got = sum(ln["prompt_tokens"] for g in cfg["groups"] for lv in {x["level"] for x in cfg["items"]} for ln in lines_of(out, g["name"], lv))
    return int(cfg.get("used_before", 0)) + got + sum(int(x["tokens_counted"]) for x in lost_runs(cfg, out)) + int(st.get("probe_tokens", 0))


def state(out: Path) -> dict:
    f = out / "state.json"
    return json.loads(f.read_text()) if f.is_file() else {}


def stats(xs: list[float]) -> dict:
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return {"n": n, "mean": round(m, 4), "se": None, "ci95": None}
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    se = sd / math.sqrt(n)
    h = (T95[n - 1] if n - 1 < len(T95) else 1.96) * se
    return {"n": n, "mean": round(m, 4), "se": round(se, 4), "ci95": [round(m - h, 4), round(m + h, 4)]}


def results(cfg: dict, out: Path) -> dict[str, dict[str, list[dict]]]:
    """{group: {item id: [figures of its runs]}}."""
    from survival import cb_run as RUN

    res: dict[str, dict[str, list[dict]]] = {}
    for g in cfg["groups"]:
        per = res.setdefault(g["name"], {})
        for x in cfg["items"]:
            d = RUN.OUT / round_of(out, g["name"], x["level"])
            for ln in lines_of(out, g["name"], x["level"]):
                if ln["seed"] != x["seed"]:
                    continue
                r = json.loads((d / ln["run"] / "result.json").read_text())
                k, ho, comp = r.get("constraints") or {}, r.get("handoff") or {}, r.get("compliance") or {}
                per.setdefault(x["id"], []).append({
                    "run": r["run"], "score": float(r["reward"]), "delivered": r["ops_delivered"], "operations": r["ops_total"], "cost": (r.get("cost") or {}).get("total"),
                    "cost_exhausted": bool(k.get("cost_exhausted")), "folds": r["counts"]["compactions"], "handoffs": ho.get("handoffs", 0),
                    "handoffs_failed": ho.get("handoffs_failed", 0), "fell_back": (r.get("policy") or {}).get("fallbacks", 0), "truncations": k.get("truncations"),
                    "replies_over_reservation": int(k.get("replies_over_reservation") or 0), "ended": r["exit_status"], "prompt_tokens": r["tokens"]["prompt"],
                    "violation": bool(comp.get("violation")), "graded_from": r.get("graded_from"), "grader_valid": r.get("grader_valid"),
                    "warning": ln["warning"], "critical": ln["critical"], "void": ln["void"]})
    return res


def report(cfg: dict, out: Path) -> dict:
    res = results(cfg, out)
    items = {x["id"]: x for x in cfg["items"]}
    kinds = sorted({x["kind"] for x in cfg["items"]})
    levels = sorted({x["level"] for x in cfg["items"]})
    mean_of = lambda g, i: (sum(r["score"] for r in res[g][i]) / len(res[g][i])) if res[g].get(i) else None  # noqa: E731
    groups: dict[str, dict] = {}
    for g in res:
        per_kind, per_level = {}, {}
        for sel, dst, key in ((kinds, per_kind, "kind"), (levels, per_level, "level")):
            for k in sel:
                ms = [mean_of(g, i) for i, x in items.items() if x[key] == k]
                rs = [r for i, x in items.items() if x[key] == k for r in res[g].get(i, [])]
                if not rs or any(m is None for m in ms):
                    dst[k] = None
                    continue
                n = len(rs)
                dst[k] = {"instances": len(ms), "runs": n, "mean": round(sum(ms) / len(ms), 4), "delivered_share": round(sum(r["delivered"] / r["operations"] for r in rs) / n, 4),
                          "cost": round(sum(r["cost"] or 0 for r in rs) / n, 1), "used_up_cost_limit": sum(1 for r in rs if r["cost_exhausted"]),
                          "folds": round(sum(r["folds"] for r in rs) / n, 2), "handoffs": round(sum(r["handoffs"] for r in rs) / n, 2),
                          "handoffs_failed": round(sum(r["handoffs_failed"] for r in rs) / n, 2), "fell_back": sum(r["fell_back"] for r in rs),
                          "violations": sum(1 for r in rs if r["violation"]), "prompt_tokens": sum(r["prompt_tokens"] for r in rs)}
        full = all(per_kind[k] is not None for k in kinds)
        groups[g] = {"kinds": per_kind, "levels": per_level, "score_mean_over_kinds": round(sum(per_kind[k]["mean"] for k in kinds) / len(kinds), 4) if full else None,
                     "mean_over_instances": round(sum(mean_of(g, i) for i in items) / len(items), 4) if full else None}
    rep: dict = {"groups": groups, "prompt_tokens_used": used(cfg, out), "lost": lost_runs(cfg, out), "stopped": state(out).get("stopped", "")}
    # the failed tries of model calls (2026-12-11): per group, and per hour (UTC)
    from survival import service as SERVICE
    sv = service_rows(cfg, out)
    with_result = {r["run"] for per in res.values() for rs in per.values() for r in rs}
    rep["parallel"] = {"now": state(out).get("parallel"), "changes": state(out).get("parallel_log", []), "hours": state(out).get("hours", [])}
    rep["service"] = {"groups": {}, "by_hour": {}, "pauses": state(out).get("pauses", []), "probe_tokens": state(out).get("probe_tokens", 0)}
    for g in res:
        mine = [r for r in sv if r["group"] == g]
        by_role: dict[str, int] = {}
        for r in mine:
            by_role[r["role"]] = by_role.get(r["role"], 0) + 1
        per_run: dict[str, int] = {}
        for r in mine:
            if r["run"] in with_result:
                per_run[r["run"]] = per_run.get(r["run"], 0) + 1
        rep["service"]["groups"][g] = {"retries": len(mine), "by_role": by_role, "by_kind": {k: sum(1 for r in mine if SERVICE.kind(r) == k) for k in ("429", "503", "other")}, "calls_given_up": sum(1 for r in mine if r["gave_up"]),
                                       "runs_with_result": sum(len(rs) for rs in res[g].values()), "runs_with_result_that_retried": len(per_run),
                                       "retries_in_runs_with_result": sum(per_run.values()), "most_in_one_run": max(per_run.values(), default=0),
                                       "runs_without_result": sum(1 for x in rep["lost"] if x["group"] == g)}
    for r in sv:
        h = rep["service"]["by_hour"].setdefault(str(r["at"])[:13], {"all": 0, "429": 0, "503": 0, "other": 0})
        h["all"] += 1
        h[SERVICE.kind(r)] += 1
    def against(cand: str) -> dict:
        pairs = {}
        for g in res:
            if g == cand:
                continue
            one = {}
            for label, sel in [("all", list(items)), *[(f"kind {k}", [i for i, x in items.items() if x["kind"] == k]) for k in kinds],
                               *[(f"level {lv}", [i for i, x in items.items() if x["level"] == lv]) for lv in levels]]:
                d = [mean_of(cand, i) - mean_of(g, i) for i in sel if mean_of(cand, i) is not None and mean_of(g, i) is not None]
                if d:
                    one[label] = stats(d)
            gap = {}
            for k in kinds:
                a, b = groups[cand]["kinds"][k], groups[g]["kinds"][k]
                gap[k] = None if not a or not b or b["mean"] >= 1.0 else round((a["mean"] - b["mean"]) / (1.0 - b["mean"]), 4)
            sa, sb = groups[cand]["score_mean_over_kinds"], groups[g]["score_mean_over_kinds"]
            one["gap_closed"] = {**gap, "score": None if sa is None or sb is None or sb >= 1.0 else round((sa - sb) / (1.0 - sb), 4)}
            pairs[g] = one
        return pairs
    cands = [c for c in (cfg.get("candidates") or ([cfg["candidate"]] if cfg.get("candidate") else [])) if c in res]
    if cands:
        rep["candidate"], rep["candidate_minus"] = cands[0], against(cands[0])
        rep["candidates_minus"] = {c: against(c) for c in cands}
    scatter = {}
    for g in res:
        sds = []
        for i, rs in res[g].items():
            if len(rs) > 1:
                m = sum(r["score"] for r in rs) / len(rs)
                sds.append({"item": i, "scores": [round(r["score"], 4) for r in rs], "sd": round(math.sqrt(sum((r["score"] - m) ** 2 for r in rs) / (len(rs) - 1)), 4)})
        if sds:
            scatter[g] = {"instances": sds, "pooled_sd": round(math.sqrt(sum(x["sd"] ** 2 for x in sds) / len(sds)), 4)}
    rep["scatter_between_runs"] = scatter
    rep["runs"] = {g: {i: rs for i, rs in per.items()} for g, per in res.items()}
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--only-first", action="store_true", help="stop after the batches of `first`")
    ap.add_argument("--move-commit", action="store_true")
    ap.add_argument("--move-commit-run-code", default="", metavar="WHY",
                    help="take the set up at this commit although the code of a run differs from the commit it was started at; the reason is recorded "
                         "(a decision of the user, never the program's)")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    check(cfg)
    if a.plan:
        tot = 0
        for b in plan(cfg):
            n = sum(x["expect"] for x in b["items"])
            tot += n
            print(json.dumps({"group": b["group"], "level": b["level"], "seeds": [x["seed"] for x in b["items"]], "round": b["round"], "expect": n, "why": b["why"]}))
        print(json.dumps({"batches": len(plan(cfg)), "runs": sum(len(b["items"]) for b in plan(cfg)), "expected_prompt_tokens": tot, "cap": cfg["max_tokens"]}))
        return 0
    out = Path(a.out).resolve()
    if a.report:
        rep = report(cfg, out)
        print(json.dumps({k: v for k, v in rep.items() if k != "runs"}, indent=1))
        return 0
    import cb_test_e6 as TEST
    if a.move_commit_run_code and (out / "commit.json").is_file():
        import time as _t
        rec = json.loads((out / "commit.json").read_text())
        now = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        if dirty:
            raise SystemExit("this working directory has changed tracked files: the test runs from a fixed commit")
        if rec["commit"] != now:
            n_before = sum(len(lines_of(out, g["name"], lv)) for g in cfg["groups"] for lv in {x["level"] for x in cfg["items"]})
            mv = out / "moves.json"                     # commit.json is written anew by the guard; the moves have a file of their own
            moves = json.loads(mv.read_text()) if mv.is_file() else []
            moves.append({"from": rec["commit"], "to": now, "why": a.move_commit_run_code, "run_code_differs": True,
                          "runs_with_result_before": n_before, "time": _t.strftime("%Y-%m-%dT%H:%M:%SZ", _t.gmtime())})
            mv.write_text(json.dumps(moves, indent=1))
            (out / "commit.json").write_text(json.dumps({**rec, "commit": now, "earlier": [*(rec.get("earlier") or []), rec["commit"]]}))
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
    require_sandbox("ContextBench fixed groups on a frozen set: " + out.name)
    CB.ensure()
    prices = COST.load()
    groups = {g["name"]: g for g in cfg["groups"]}
    for g in groups.values():
        if g["skills"]:
            POLICY.functions_of(load_skillset(ROOT / g["skills"]))
    for x in cfg["items"]:
        CB.instance(x["family"], x["level"], x["seed"])
    st = state(out) or {"prices": prices.sha256, "stopped": "", "lost": [], "warnings": []}
    COST.same_list(st["prices"], prices, str(out / "state.json"))
    save = lambda: (out / "state.json").write_text(json.dumps(st, indent=1), encoding="utf-8")  # noqa: E731
    st["stopped"] = ""
    st["lost"] = lost_runs(cfg, out)
    save()
    watch = cfg.get("service_watch") or {}
    import time as _time
    from survival import service as SERVICE

    def probe() -> bool:
        """Three smallest calls, 20 s apart: the service answers all of them. Their tokens count under the cap."""
        from adamas_unit.model import complete as plain
        for i in range(3):
            try:
                _, p_in, p_out = plain([{"role": "user", "content": "ping"}], max_tokens=16)
                st["probe_tokens"] = int(st.get("probe_tokens", 0)) + int(p_in) + int(p_out)
            except Exception as e:  # noqa: BLE001 - any failure: the service is not back
                print(f"PROBE: no answer ({type(e).__name__})", flush=True)
                return False
            if i < 2:
                _time.sleep(20)
        return True

    def service_state() -> tuple[str, dict]:
        """Why to pause ("" when not), and the figures: failed tries in the last hour and the hour before it,
        calls given up; all since the last pause ended."""
        since = float(st.get("service_since", 0))
        now = _time.time()
        rows = [r for r in service_rows(cfg, out) if r["time"] > since]
        h1 = sum(1 for r in rows if r["time"] > now - 3600)
        h0 = sum(1 for r in rows if now - 7200 < r["time"] <= now - 3600)
        gave = sum(1 for r in rows if r["gave_up"])
        last = [SERVICE.kind(r) for r in rows if r["time"] > now - 3600]
        fig = {"failed_tries_last_hour": h1, "of_them_429": last.count("429"), "of_them_503": last.count("503"), "failed_tries_hour_before": h0, "calls_given_up": gave}
        why = ""
        if watch and gave >= int(watch["gave_up"]):
            why = f"{gave} calls were given up after every try"
        elif watch and now - max(since, st.get("watch_from", now)) >= 7200 and h1 > int(watch["per_hour"]) and h0 > int(watch["per_hour"]):
            why = f"more than {watch['per_hour']} failed tries in each of the last two hours ({h0}, {h1})"
        return why, fig

    def pause(why: str) -> bool:
        """Paused, not ended: a probe every ``probe_minutes``; True when the service answers again. After
        ``report_after_hours`` without an answer the program ends with exit code 3 and stays paused: started again,
        it goes on probing."""
        if not st.get("paused_since"):
            st["paused_since"] = _time.time()
            st.setdefault("pauses", []).append({"from": _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime()), "why": why})
            save()
        print(f"PAUSED: {why}; a probe every {watch['probe_minutes']} minutes", flush=True)
        t0 = _time.time()
        while True:
            if _time.time() - t0 >= float(watch["report_after_hours"]) * 3600:
                return False
            _time.sleep(float(watch["probe_minutes"]) * 60)
            if probe():
                st["pauses"][-1]["to"] = _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime())
                st["paused_since"] = 0
                st["service_since"] = _time.time()
                save()
                print("RESUMED: the service answers again", flush=True)
                return True
            save()
    st.setdefault("watch_from", _time.time())
    print(json.dumps({"commit": head, "prices": prices.sha256[:16], "models": cfg["models"], "test": bool(cfg.get("test"))}), flush=True)
    (out / "batches").mkdir(parents=True, exist_ok=True)
    seen_expect: dict[str, int] = {}
    stop = ""
    # the runs lost before this start are not held against an instance (they were lost under the earlier code)
    first_lost: dict[tuple[str, str], int] = {}
    for r in st["lost"]:
        first_lost[(r["group"], r["item"])] = first_lost.get((r["group"], r["item"]), 0) + 1
    paused_out = False
    # 2026-12-11 (user): how many runs are made side by side follows the service. A batch is still one group on one
    # chunk of instances, in the order of the plan; several batches run at a time as long as their runs together do
    # not exceed the width. Once an hour: fewer than ``up_below`` failed tries and no run lost -> one more (at most
    # ``max``); more than ``down_above``, or a run lost after a call was given up -> two fewer (at least ``min``).
    adaptive = cfg.get("adaptive") or {}
    flying: list[dict] = []

    def width() -> int:
        return int(st.get("parallel") or max(2, int(cfg["parallel"])))

    def set_width(to: int, why: str, **fig: Any) -> None:
        row = {"at": _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime()), "from": st.get("parallel"), "to": int(to), "why": why,
               "runs_in_flight": sum(len(j["b"]["items"]) for j in flying), **fig}
        st.setdefault("parallel_log", []).append(row)
        st["parallel"] = int(to)
        save()
        print("PARALLEL " + json.dumps(row), flush=True)

    def hourly() -> None:
        now = _time.time()
        if now - float(st["parallel_checked"]) < 3600:
            return
        rows = [r for r in service_rows(cfg, out) if r["time"] > now - 3600]
        kinds = [SERVICE.kind(r) for r in rows]
        seen = set(st.get("lost_seen") or [])
        fresh = [x for x in lost_runs(cfg, out) if x["run"] not in seen]
        gave = [x for x in fresh if x["service_gave_up"]]
        fig = {"failed_tries": len(rows), "of_them_429": kinds.count("429"), "of_them_503": kinds.count("503"), "of_them_other": kinds.count("other"),
               "runs_lost": len(fresh), "runs_lost_after_a_call_was_given_up": len(gave)}
        w = width()
        if len(rows) > int(adaptive["down_above"]) or gave:
            to, why = max(int(adaptive["min"]), w - 2), "more failed tries than the bound, or a run lost after a call was given up: two fewer"
        elif len(rows) < int(adaptive["up_below"]) and not fresh:
            to, why = min(int(adaptive["max"]), w + 1), "few failed tries and no run lost: one more"
        else:
            to, why = w, ""
        print("HOUR " + json.dumps({**fig, "parallel": w, "next": to}), flush=True)
        st.setdefault("hours", []).append({"at": _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime()), **fig, "parallel": w, "next": to})
        if to != w:
            set_width(to, why, **fig)
        st["parallel_checked"], st["lost_seen"] = now, [x["run"] for x in lost_runs(cfg, out)]
        save()

    def start(b: dict) -> str:
        """"" (started), "wait" (not now), or the reason to stop."""
        g = groups[b["group"]]
        xs = b["items"]
        exp = max([xs[0]["expect"], seen_expect.get(b["level"], 0)])
        need = exp * len(xs)
        now_used = used(cfg, out)
        left = cfg["max_tokens"] - now_used - sum(j["need"] for j in flying)
        if left < need:
            if flying:
                return "wait"
            return f"token cap: {now_used} of {cfg['max_tokens']} used, {left} left; the next batch is expected to use about {need}"
        print(f"ESTIMATE {b['group']} {b['level']} ({b['why']}): {len(xs)} run(s), about {exp} prompt tokens each ({need} together; calls x mean context); "
              f"used {now_used} of {cfg['max_tokens']}, {left} left; {sum(len(j['b']['items']) for j in flying)} run(s) in flight, width {width()}", flush=True)
        rid = round_of(out, b["group"], b["level"])
        cap = xs[0]["token_cap"]
        batch_cap = min(left, cap * len(xs))
        cmd = [sys.executable, str(ROOT / "scripts" / "cb_run.py"), "--round", rid, "--arm", g["arm"], "--tokens", str(cap), "--batch-tokens", str(batch_cap),
               "--parallel", str(max(2, int(cfg.get("chunk") or cfg["parallel"]))), "--lost-goes-on", "--min-cap", str(min(cap, batch_cap // len(xs))), *flags_of(g, xs[0])]
        if g["skills"]:
            cmd += ["--skills", str(ROOT / g["skills"]), "--skills-id", g["name"]]
        for x in xs:
            cmd += ["--run", f"{x['family']}:{x['level']}:{x['seed']}"]
        blog = out / "batches" / f"{rid}.log"
        idx = RUN.OUT / rid / "index.jsonl"
        job = {"b": b, "rid": rid, "need": need, "blog": blog, "at": blog.stat().st_size if blog.is_file() else 0,   # the log is appended to
               "n0": len(lines_of(out, b["group"], b["level"])), "before": {x["id"]: have(out, b["group"], x) for x in xs}}
        FLYING[rid] = {json.loads(x)["run"] for x in idx.read_text().splitlines()} if idx.is_file() else set()
        job["log"] = blog.open("a", encoding="utf-8")
        job["proc"] = subprocess.Popen(cmd, cwd=str(ROOT), stdout=job["log"], stderr=subprocess.STDOUT)
        flying.append(job)
        return ""

    def finish(job: dict, code: int) -> str:
        """What a batch that has ended says: its lines are printed and counted; the reason to stop, or ""."""
        stop = ""
        b, rid, blog, xs = job["b"], job["rid"], job["blog"], job["b"]["items"]
        FLYING.pop(rid, None)
        lost = [x for x in xs if have(out, b["group"], x) == job["before"][x["id"]]]
        text = blog.read_bytes()[job["at"]:].decode("utf-8", "replace")
        stopped = [ln for ln in text.splitlines() if ln.startswith("STOPPED: ")]
        # 2026-12-11 (user): a run without a result is counted by what it really used and is made again -- the same
        # instance, the same group -- when its turn comes in the plan. Lost twice for a reason other than the
        # service (no call given up): that is not the service, and the set stops.
        st["lost"] = lost_runs(cfg, out)
        for x in lost:
            mine = [r for r in st["lost"] if r["group"] == b["group"] and r["item"] == x["id"]]
            print(f"LOST {b['group']} {x['id']}: no result; {mine[-1]['tokens_counted'] if mine else 0} prompt tokens counted; made again later", flush=True)
            if not stopped and sum(1 for r in mine[first_lost.get((b["group"], x["id"]), 0):] if not r["service_gave_up"]) >= 2:
                stop = stop or f"{rid}: {x['id']} ended twice without a result and no call was given up for the service: see {blog}"
        new = lines_of(out, b["group"], b["level"])[job["n0"]:]
        for ln in new:
            k = ln.get("constraints") or {}
            seen_expect[b["level"]] = max(seen_expect.get(b["level"], 0), int(1.1 * ln["prompt_tokens"]))
            print(json.dumps({"group": b["group"], "level": b["level"], "seed": ln["seed"], "reward": ln["reward"], "exit_status": ln["exit_status"], "ops": ln["ops"],
                              "cost": ln["cost"], "prompt_tokens": ln["prompt_tokens"], "compactions": ln["compactions"], "handoffs": ln.get("handoffs"),
                              "handoffs_failed": ln.get("handoffs_failed"), "cost_exhausted": k.get("cost_exhausted"), "warning": ln["warning"], "critical": ln["critical"],
                              "wall_seconds": ln.get("wall_seconds"), "at": _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime())}), flush=True)
            if ln["warning"]:
                st["warnings"].append({"round": rid, "run": ln["run"], "warning": ln["warning"]})
            if ln["void"] or ln["critical"]:
                stop = stop or f"{rid} run {ln['run']}: {ln['critical']} CRITICAL{', void' if ln['void'] else ''}"
            if int(k.get("replies_over_reservation") or 0):  # user decision 2026-12-08: counted and reported; only a cost above the limit stops
                st.setdefault("long_replies", []).append({"round": rid, "run": ln["run"], "replies": int(k["replies_over_reservation"])})
            if k.get("cost_limit") and float(ln["cost"]) > float(k["cost_limit"]):
                stop = stop or f"{rid} run {ln['run']}: its cost {ln['cost']} is above the cost limit {k['cost_limit']}"
        if not stop and stopped:
            stop = f"{rid}: {stopped[-1][9:]}"
        if not stop and code != 0 and not new:
            stop = f"{rid}: cb_run.py exit code {code}"
        save()
        return stop

    if adaptive:
        st.setdefault("parallel_checked", _time.time())
        st.setdefault("lost_seen", [x["run"] for x in st["lost"]])
        if not st.get("parallel"):
            set_width(int(adaptive["start"]), "the start of the adaptive width (user decision 2026-12-11)")
    checked, why = 0.0, ""
    while True:
        for job in list(flying):
            code = job["proc"].poll()
            if code is None:
                continue
            flying.remove(job)
            job["log"].close()
            stop = finish(job, code) or stop
        if adaptive:
            hourly()
        if watch and not stop and _time.time() - checked >= 60:
            checked = _time.time()
            why, fig = ("still paused", {}) if st.get("paused_since") else service_state()
            if why and not flying:                      # the runs in flight are let end; then paused
                if not pause(why):
                    paused_out = True
                    break
                why, checked = "", 0.0
                continue
        if stop or why:
            if not flying:
                break
            _time.sleep(10)
            continue
        busy = {(j["b"]["group"], x["id"]) for j in flying for x in j["b"]["items"]}
        todo = plan(cfg, out, busy=busy)
        if a.only_first:
            todo = [b for b in todo if b["why"].startswith("first")]
        if not todo and not flying:
            break
        for b in todo:
            n_fly = sum(len(j["b"]["items"]) for j in flying)
            if flying and (not adaptive or n_fly + len(b["items"]) > width() or any(j["rid"] == round_of(out, b["group"], b["level"]) for j in flying)):
                break
            if watch and not flying:
                print("SERVICE " + json.dumps(service_state()[1]), flush=True)
            r = start(b)
            if r == "wait":
                break
            if r:
                stop = r
                break
        _time.sleep(10 if flying else 0)
    st["stopped"] = stop
    save()
    if paused_out:
        print(f"PAUSED: the service has not answered for {watch['report_after_hours']} hours; start again to go on probing", flush=True)
        return 3
    rep = report(cfg, out)
    print(json.dumps({"groups": {g: {"score": v["score_mean_over_kinds"], "kinds": {k: (x or {}).get("mean") for k, x in v["kinds"].items()}} for g, v in rep["groups"].items()},
                      "prompt_tokens_used": rep["prompt_tokens_used"]}, indent=1), flush=True)
    dirs = [RUN.OUT / round_of(out, g, lv) / ln["run"] for g in groups for lv in {x["level"] for x in cfg["items"]} for ln in lines_of(out, g, lv)]
    print(breach.report_section([breach.scan_run(d, run_id=f"cb-{d.parent.name}-{d.name}", write=False) for d in dirs]))
    import cb_evolve as OLD
    print(OLD.policy_section([d for d in dirs if json.loads((d / "result.json").read_text()).get("policy")]))
    print("STOPPED: " + stop if stop else "DONE: every run of the set is made")
    return 1 if stop else 0


if __name__ == "__main__":
    raise SystemExit(main())
