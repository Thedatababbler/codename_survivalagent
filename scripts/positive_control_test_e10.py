#!/usr/bin/env python3
"""Positive control of the test after e10 (scripts/cb_test_e10.py). Spends nothing.

    python scripts/positive_control_test_e10.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import cb_test_e10 as T  # noqa: E402

CFG = json.loads((ROOT / "configs" / "cb_test_e10.json").read_text())
results: list[tuple[str, bool, str]] = []


def ok(name: str, cond: bool, detail: str = "") -> None:
    results.append((name, bool(cond), detail))


def tree_hash(d: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in d.rglob("*") if p.is_file()):
        h.update(str(f.relative_to(d)).encode() + b"\0" + f.read_bytes())
    return h.hexdigest()


def main() -> int:
    T.check(CFG)
    cal, main_jobs = T.plan(CFG)
    groups = [g["name"] for g in CFG["groups"]]
    levels = CFG["levels"]
    n_inst = sum(len(x["seeds"]) for x in levels.values())
    n_rep = sum(len(x["repeat"]) for x in levels.values())
    ok("18 instances; 4 repeated, one each of K8-C60, t100, LI2400, KI2000", n_inst == 18 and n_rep == 4
       and {lv for lv, x in levels.items() if x["repeat"]} == {"K8-C60", "t100", "LI2400", "KI2000"})
    ok("groups pi0, none, g04, g05e9; candidates g04, g05e9", groups == ["pi0", "none", "g04", "g05e9"] and CFG["candidates"] == ["g04", "g05e9"])
    ok("the calibration: pi0 twice on every instance, under the limit never reached",
       len(cal) == 2 * n_inst and all(j["group"] == "pi0" and j["tier"] == "C" for j in cal)
       and T.limit_of(CFG, {}, cal[0]) == CFG["unlimited_cost"])
    keys = [(j["group"], j["level"], j["seed"], j["tier"], j["n"]) for j in main_jobs]
    ok("every job once", len(keys) == len(set(keys)))
    ok("every group runs every instance once under W and T",
       all((g, lv, s, t, 1) in set(keys) for g in groups for lv, x in levels.items() for s in x["seeds"] for t in ("W", "T")))
    ok("the repeated instances: three runs per group and limit; the others one",
       all(sum(1 for k in keys if k[:4] == (g, lv, s, t)) == (3 if s in x["repeat"] else 1)
           for g in groups for lv, x in levels.items() for s in x["seeds"] for t in ("W", "T")))
    ok("208 runs of the groups", len(main_jobs) == 4 * 18 * 2 + 4 * 4 * 2 * 2, str(len(main_jobs)))
    firsts = [main_jobs[i]["group"] for i in range(0, len(main_jobs), 4)]
    ok("the groups take turns: the first group moves on by one with every instance and limit",
       all(firsts[i] == groups[i % 4] for i in range(len(firsts)))
       and all(sorted(main_jobs[i + k]["group"] for k in range(4)) == sorted(groups) for i in range(0, len(main_jobs), 4)))
    ok("only seeds from 4101 (not e9's test 4001-4010)", all(4101 <= int(s) < 5000 for x in levels.values() for s in x["seeds"]))
    C = {"t100": {4101: 1000.0}}
    ok("W = 3 x C, T = 0.5 x C", T.limit_of(CFG, C, {"level": "t100", "seed": 4101, "tier": "W"}) == 3000.0
       and T.limit_of(CFG, C, {"level": "t100", "seed": 4101, "tier": "T"}) == 500.0)
    out = Path("/x/e10test")
    rids = {T.round_id(out, *k[:4]) for k in keys}
    ok("one round per group, instance and limit (runs side by side never share a round)",
       len(rids) == len({k[:4] for k in keys}) and all(r.startswith("e10test-") for r in rids))
    s = T.stats([0.1, 0.2, 0.3])
    ok("paired statistics: mean, standard error, t interval", s["mean"] == 0.2 and s["se"] == 0.0577 and s["ci95"] == [-0.0484, 0.4484], json.dumps(s))
    # the skill sets: g04 is e10's final frontier, unchanged; every set loads and its functions pass the checks
    from survival import cb_policy as POLICY
    from survival.skills import load_skillset
    src = Path("/root/projects/survival-test/outputs/cb_evo/e10/combos/g04")
    ok("g04 = e10's combination g04, byte for byte", not src.is_dir() or tree_hash(src) == tree_hash(ROOT / "configs" / "cb_skills_e10_g04"))
    for g in CFG["groups"]:
        if g["skills"]:
            POLICY.functions_of(load_skillset(ROOT / g["skills"]))
    ok("the skill sets of the managed groups load", True)
    # the cost by the service's token counts on a run of e10: the same price list, completion tokens with reasoning
    from survival import cost as COST
    run = next(iter(sorted(Path("/root/projects/survival-test/outputs/cb").glob("e10-g04-LI2400__T-s1001/r*/result.json"))), None)
    if run is not None:
        r = json.loads(run.read_text())
        sc = T.server_cost(run.parent, r, COST.load())
        hand = 0.0
        for e in json.loads((run.parent / "ledger.json").read_text())["events"]:
            if e.get("event") == "charge":
                hand += e.get("prompt_tokens", 0) * 0.2 + e.get("completion_tokens", 0) * 1.2
        ok("the cost by the service's tokens = sum of (prompt x 0.2 + completion x 1.2) of the ledger's charges",
           abs(sc - hand) < 1.0 and 1.0 < sc / float(r["cost"]["total"]) < 1.3, f"{sc:.1f} {hand:.1f} {r['cost']['total']}")
    # the report on runs made by hand: pairing, gap closed, cost ratio
    with tempfile.TemporaryDirectory() as tmp:
        from survival import cb_run as RUN
        old = RUN.OUT
        RUN.OUT = Path(tmp)
        try:
            o = Path(tmp) / "pc"
            o.mkdir()
            small = {**CFG, "levels": {"t100": {**CFG["levels"]["t100"], "seeds": [4101, 4102], "repeat": []}}, "candidates": ["g04"]}
            score = {"pi0": 0.5, "none": 0.2, "g04": 0.7, "g05e9": 0.5}
            i = 0
            for g, tier, sd in [("pi0", "C", 4101), ("pi0", "C", 4101), ("pi0", "C", 4102), ("pi0", "C", 4102),
                                *[(g, t, sd) for g in score for t in ("W", "T") for sd in (4101, 4102)]]:
                i += 1
                d = Path(tmp) / T.round_id(o, g, "t100", tier, sd)
                (d / f"r{i:012d}").mkdir(parents=True)
                sc_ = 1.0 if tier == "C" else score[g] + (0.1 if sd == 4102 else 0.0)
                (d / f"r{i:012d}" / "result.json").write_text(json.dumps({
                    "reward": sc_, "ops_delivered": 50, "ops_total": 100, "cost": {"total": 1000.0}, "counts": {"compactions": 3},
                    "constraints": {"cost_limit": 1e9 if tier == "C" else (3000.0 if tier == "W" else 500.0), "cost_exhausted": tier == "T"},
                    "models": {"executor": "gpt-5.6-luna", "summary": "gpt-5.6-luna"}, "branches": {"compact": {"4:11:body": {"calls": 2}}}}))
                (d / f"r{i:012d}" / "ledger.json").write_text(json.dumps({"state": {"used": 10}, "events": [
                    {"event": "charge", "account": "executor", "prompt_tokens": 3000, "completion_tokens": 400}]}))
                with (d / "runs.jsonl").open("a") as fh:
                    fh.write(json.dumps({"run": f"r{i:012d}", "seed": sd, "prompt_tokens": 10}) + "\n")
            rep = T.report(small, o)
            ok("C = the mean cost of pi0's two runs", rep["C"] == {"t100": {"4101": 1000.0, "4102": 1000.0}})
            p = rep["paired"]["g04"]
            ok("g04 against pi0: +0.2 on every instance and limit", p["pi0"]["all"]["mean"] == 0.2 and p["pi0"]["all"]["n"] == 4 and p["pi0"]["all"]["se"] == 0.0)
            ok("the share of the gap closed: (0.75 - 0.55) / (1 - 0.55)", p["pi0"]["kind B"]["gap_closed"] == round(0.2 / 0.45, 4), json.dumps(p["pi0"]["kind B"]))
            gs = rep["groups"]["g04"]["all"]
            ok("cost by the service / by the program: (3000 x 0.2 + 400 x 1.2) / 1000; above the limit: the two T runs (500), not the W runs (3000)", gs["server_over_program"] == 1.08 and gs["over_limit_by_server_cost"] == 2,
               json.dumps({k: gs[k] for k in ("server_over_program", "over_limit_by_server_cost")}))
            ok("the branches of the runs are summed", gs["branches_calls"] == {"compact": {"4:11:body": 8}})
            ok("pi0 with enough budget is reported apart", rep["pi0_enough_budget"]["B"]["runs"] == 4 and rep["pi0_enough_budget"]["B"]["mean"] == 1.0)
            ok("the tokens used: the results' prompt tokens", rep["prompt_tokens_used"] == 20 * 10)
            # a run without a result is counted from its ledger
            d = Path(tmp) / T.round_id(o, "g04", "t100", "W", 4101) / "rlost00000001"
            d.mkdir()
            (d / "ledger.json").write_text(json.dumps({"state": {"used": 777}, "events": []}))
            ok("a run without a result counts what its ledger booked", T.used(small, o) == 200 + 777 and len(T.lost_tokens(small, o)) == 1)
        finally:
            RUN.OUT = old
    # 2026-12-20: no cap, a later commit, and the same test with claude-sonnet-5-5
    ok("max_tokens null = no cap; a number stays a cap", T.cap_of(CFG) is None and T.cap_of({"max_tokens": 340000000}) == 340000000)
    S = json.loads((ROOT / "configs" / "cb_test_e10s.json").read_text())
    T.check(S)
    scal, smain = T.plan(S)
    strip = lambda c: {k: v for k, v in c.items() if k not in ("_comment", "models", "groups", "candidates", "levels")}  # noqa: E731
    same_items = all({k: v for k, v in S["levels"][lv].items() if k not in ("run_tokens", "expect")} == {k: v for k, v in x.items() if k not in ("run_tokens", "expect")}
                     for lv, x in CFG["levels"].items()) and S["levels"].keys() == CFG["levels"].keys()
    ok("Sonnet test: the luna test's instances, seeds, repeats, limits and rules; only models, groups, run_tokens and expect differ",
       same_items and strip(S) == strip(CFG) and all(S["levels"][lv]["run_tokens"] == 2 * x["run_tokens"] for lv, x in CFG["levels"].items()))
    ok("Sonnet test: claude-sonnet-5-5 runs and summarizes; groups pi0, none, g04s; candidate g04s",
       S["models"] == {"executor": "claude-sonnet-5-5", "summary": "claude-sonnet-5-5"} and [g["name"] for g in S["groups"]] == ["pi0", "none", "g04s"] and S["candidates"] == ["g04s"])
    ok("Sonnet test: 36 calibration runs and 3 x 18 x 2 + 3 x 4 x 2 x 2 = 156 group runs", len(scal) == 36 and len(smain) == 156, f"{len(scal)} {len(smain)}")
    ssrc = ROOT.parent / "survival-test" / "outputs" / "cb_evo" / "e10s" / "combos" / "g04"
    ok("g04s = e10s's combination g04 (Sonnet evolver), byte for byte", not ssrc.is_dir() or tree_hash(ssrc) == tree_hash(ROOT / "configs" / "cb_skills_e10s_g04"))
    from survival import cost as COST
    from survival.skills import load_skillset
    from survival import cb_policy as POLICY
    POLICY.functions_of(load_skillset(ROOT / "configs" / "cb_skills_e10s_g04"))
    COST.load().of("claude-sonnet-5-5")
    ok("g04s loads; claude-sonnet-5-5 has a price", True)
    ok("a later commit: the config may differ in its cap and comment only",
       T.config_moves_ok(CFG, {**CFG, "max_tokens": 340000000, "_comment": "x"}) and not T.config_moves_ok(CFG, {**CFG, "tiers": {"W": 3.0, "T": 0.4}})
       and not T.config_moves_ok(CFG, {**CFG, "models": S["models"]}))
    bad = [r for r in results if not r[1]]
    for name, good, detail in results:
        print(("PASS " if good else "FAIL ") + name + (f"  [{detail}]" if detail and not good else ""))
    print(f"{len(results) - len(bad)}/{len(results)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
