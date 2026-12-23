#!/usr/bin/env python3
"""Positive control of e11 (src/survival/cb_e11.py, scripts/cb_e11.py, the trial with branches of
src/survival/cb_trial.py). Spends nothing: the loop on made-up result records with a scripted evolver, the trial on
the recorded calls of one real run with a scripted executor, the shared width on made-up failed tries.

    python scripts/positive_control_e11.py
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import cb_policy_golden as G  # noqa: E402
import positive_control_e6 as PC6  # noqa: E402
import positive_control_e7 as PC7  # noqa: E402
from orchestra.sandbox.guard import require_sandbox  # noqa: E402
from survival import cb as CB  # noqa: E402
from survival import cb_e10 as E10  # noqa: E402
from survival import cb_e11 as E11  # noqa: E402
from survival import cb_policy as POLICY  # noqa: E402
from survival import cb_run as RUN  # noqa: E402
from survival import cb_trial as TRIAL  # noqa: E402
from survival import cost as COST  # noqa: E402
from survival import interface_doc as DOC  # noqa: E402
from survival import policy_child as CHILD  # noqa: E402
from survival.skills import load_skillset  # noqa: E402

A = {"A1": {"family": "needle_retention", "level": "K6-C36", "seeds": [1001, 1002], "kind": "A", "run_tokens": 5_200_000, "expect": {"C": 1_160_000, "W": 1_160_000, "T": 600_000}},
     "A2": {"family": "needle_retention", "level": "K8-C48", "seeds": [1001, 1002], "kind": "A", "run_tokens": 7_000_000, "expect": {"C": 1_600_000, "W": 1_600_000, "T": 820_000}}}
B = {"B": {"family": "sudoku_sketchpad", "level": "t100", "seeds": [1001, 1002, 1003, 1004], "kind": "B", "run_tokens": 15_400_000, "expect": {"C": 2_610_000, "W": 2_610_000, "T": 1_300_000}}}
CS = {("K6-C36", 1001): 100_000.0, ("K6-C36", 1002): 110_000.0, ("K8-C48", 1001): 200_000.0, ("K8-C48", 1002): 210_000.0,
      **{("t100", s): 400_000.0 + s for s in (1001, 1002, 1003, 1004)}}
FORBIDDEN = [ROOT / "configs" / x for x in ("cb_handoff_rule", "cb_skills_both", "cb_skills_e9_g05", "cb_skills_e9_g08", "cb_skills_e8_g02", "cb_skills_e10_g04", "cb_skills_e10s_g04")]
ALLOWED = [ROOT / "configs" / "cb_skills_pi0", ROOT / "configs" / "cb_policy_pi0"]


def fake_e10s(work: Path) -> tuple[Path, Path]:
    """A made-up e10s: its state with pi_0's runs on K6-C36 seed 1001 (C and baseline), and their run directories."""
    rounds = work / "rounds"
    st = {"combos": {"c0": {"runs": {}}, "p0": {"runs": {}}}}
    for cid, tier, cost, reward in (("c0", "C", 100_000.0, 0.7), ("p0", "W", 99_000.0, 0.7), ("p0", "T", 49_000.0, 0.5)):
        rs = []
        for i in range(2):
            run = f"r{cid}{tier}{i}"
            d = rounds / f"e10s-{cid}-K6-C36__{tier}-s1001" / run
            d.mkdir(parents=True)
            (d / "result.json").write_text(json.dumps({"models": {"executor": "m-exec"}, "cost": {"by_role": {"executor": {"model": "m-exec"}}}}))
            (d / "ledger.json").write_text(json.dumps({"events": [{"event": "charge", "account": "executor", "prompt_tokens": 1000, "completion_tokens": 100}]}))
            f = E10.figures(PC6.result("needle_retention", "K6-C36", 1001, reward, **{**PC7.LIMITED, "cost": {"total": cost, "by_role": {}}}))
            rs.append({**f, "run": run, "prompt_tokens": 777_000})
        st["combos"][cid]["runs"][f"K6-C36__{tier}:1001"] = rs
    f = work / "e10s" / "state.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps(st))
    return f, rounds


def loop_part(work: Path, checks: dict[str, bool], notes: dict[str, Any]) -> None:
    def evolution(name: str, plan: dict, replies: list, items: dict = A, kind: str = "A", settings: dict | None = None, adopt: tuple | None = None):
        """``plan``: {(cid, level__tier): {"rewards": [[per seed] per batch], "cost": share of C, "ratio": server/program,
        "branches": {fn: {mark: calls}}, "violation": seeds}}."""
        batches: list[tuple] = []
        asked: list[list[dict]] = []
        it = iter(replies)

        def run_batch(cid, sdir, family, plevel, seeds, cap, batch_cap, limits):
            batches.append((cid, plevel, tuple(seeds), dict(limits)))
            POLICY.functions_of(load_skillset(sdir))
            level, tier = plevel.split("__")
            spec = plan.get((cid, plevel), {})
            nth = sum(1 for b in batches if b[0] == cid and b[1] == plevel) - 1
            rw = spec.get("rewards", [[0.5] * 9])
            rw = rw[min(nth, len(rw) - 1)]
            out = []
            for i, seed in enumerate(seeds):
                c = CS[(level, seed)] * (1.0 if tier == "C" else (spec.get("cost", 0.9) if tier == "W" else 0.49))
                br = {fn: {m: {"calls": n, "line": "x"} for m, n in v.items()} for fn, v in spec.get("branches", {}).items()}
                r = PC6.result(family, level, seed, rw[i % len(rw)], **{**PC7.LIMITED, "cost": {"total": c, "by_role": {}},
                                                                         "constraints": {**PC7.LIMITED["constraints"], "cost_limit": limits[seed]}}, branches=br)
                r["server_cost"] = round(c * spec.get("ratio", 1.5), 1)
                if seed in spec.get("violation", ()):
                    r["compliance"] = {**r["compliance"], "violation": True}
                out.append(r)
            return out, ""

        def complete(msgs, **k):
            asked.append(msgs)
            return next(it), 9000, 1500
        kw = {"adopt_from": adopt[0], "adopt_rounds": adopt[1]} if adopt else {}
        evo = E11.E11(work / name, kind=kind, forbidden=FORBIDDEN, allowed=ALLOWED, complete=complete, run_batch=run_batch,
                      parent_skills=ROOT / "configs" / "cb_skills_pi0", prices=PC6.PRICES, models=PC6.MODELS, limits=PC6.LIMITS,
                      settings={"items": items, **(settings or {})}, log=lambda t: None, **kw)
        return evo, batches, asked

    lv = {n: x["level"] for n, x in A.items()}
    flat = lambda cid, v, n=2, **o: {(cid, f"{l_}__{t}"): {"rewards": [[v] * 2] * n, **o} for l_ in lv.values() for t in ("W", "T")}  # noqa: E731

    # ---- settings
    ok_b = evolution("lineB", {}, [], items=B, kind="B")[0]
    refused = 0
    for items, kind in (({**A, "B": B["B"]}, "A"), (A, "B"), ({**A, "A2": {**A["A2"], "level": "K8-C60"}}, "A"),
                        ({**A, "A2": {**A["A2"], "seeds": [4101, 1002]}}, "A"), ({**A, "A2": {**A["A2"], "seeds": [6001]}}, "A")):
        try:
            evolution(f"bad{refused}", {}, [], items=items, kind=kind)
        except ValueError:
            refused += 1
    checks["a line has one kind: line B with its four sudoku seeds is accepted; refused before anything runs -- a second kind on the line, items of another kind, K8-C60, a test seed (4101), a probe seed (6001)"] = (
        refused == 5 and ok_b.kinds == {"B": ["BW", "BT"]})

    # ---- e10s's runs on the same instances are taken over
    st_file, rounds = fake_e10s(work)
    evo, b, _ = evolution("adopt", flat("p0", 0.5), [], adopt=(st_file, rounds))
    base = evo.baseline()
    cal = [x for x in b if x[0] == "c0"]
    sel = [x for x in b if x[0] == "p0"]
    took = evo.state["combos"]["c0"]["runs"]["K6-C36__C:1001"]
    checks["e10s's runs of pi_0 on the same instance (K6-C36, seed 1001) are taken over: C of that instance is their mean, they are not run again, they do not count under the cap, their service cost is read from their ledgers"] = (
        evo.state["C"]["A1"]["1001"] == 100_000.0 and not any(x[1] == "K6-C36__C" and 1001 in x[2] for x in cal)
        and not any(x[1].startswith("K6-C36__W") and 1001 in x[2] for x in sel) and all(r.get("adopted") for r in took)
        and evo.used_tokens() == sum(r["prompt_tokens"] for c in evo.state["combos"].values() for rs in c["runs"].values() for r in rs if not r.get("adopted"))
        and took[0]["server_cost"] == round(float(COST.shown(PC6.PRICES.cost("m-exec", 1000, 100))), 1) and evo.state["adopted_from"]["runs"] == 6)
    checks["the others are run: every other instance twice under the calibration limit, then twice under each limit"] = (
        sorted({(x[1], s) for x in cal for s in x[2]}) == [("K6-C36__C", 1002), ("K8-C48__C", 1001), ("K8-C48__C", 1002)] and base["stopped"] == "")
    checks["the line's score is the mean over its instances under both limits; the baseline records the two limits and pi_0's server/program cost"] = (
        abs(evo.score("p0") - sum(v for t in evo.tasks for v in evo.item_means("p0", t)) / 8) < 1e-9 and set(base["tier_means"]) == {"W", "T"} and base["server_over_program"] is not None)

    good = lambda n: PC6.reply([("decide", PC6.FN_DECIDE.format(n=n))], analysis="A1W-I1-R1 scored lowest; I change decide.")  # noqa: E731
    mark = CHILD.marked(PC6.FN_DECIDE.format(n=60))[1]
    hit = {"decide": {m: 4 for m in mark}}
    never = {"decide": {m: 0 for m in mark}}

    def gates(name: str, cand: dict, replies: list | None = None, gens: int = 1, p0: dict | None = None):
        e, bb, asked = evolution(name, {**flat("p0", 0.5), **(p0 or {}), **cand}, replies or [good(60)])
        e.baseline()
        recs = [e.generation() for _ in range(gens)]
        return recs, (e, bb, asked)
    up = lambda v, n=2, **o: flat("g01", v, n, branches=hit, **o)  # noqa: E731
    (r_pass,), (e_pass, _, asked) = gates("pass", up(0.531))
    (r_low,), _ = gates("low", up(0.529))
    checks["gate 1 on the line's own score: 0.031 above the parent passes (and with gate 2 and the spending check it is on the frontier), 0.029 does not"] = (
        r_pass["gate1"]["passed"] and r_pass["outcome"] == "accepted: on the frontier" and e_pass.state["frontier"] == ["p0", "g01"]
        and not r_low["gate1"]["passed"] and "eliminated in gate 1" in r_low["outcome"])
    tier_low = {**{k: {"rewards": [[0.9] * 2] * 2, "branches": hit} for k in flat("g01", 0) if k[1].endswith("__W")},
                **{k: {"rewards": [[0.44] * 2] * 2, "branches": hit} for k in flat("g01", 0) if k[1].endswith("__T")}}
    (r_tier,), _ = gates("tier", tier_low)
    tier_ok = {**tier_low, **{k: {"rewards": [[0.46] * 2] * 2, "branches": hit} for k in flat("g01", 0) if k[1].endswith("__T")}}
    (r_tier_ok,), _ = gates("tierok", tier_ok)
    checks["neither limit more than 0.05 below the parent: W at 0.9 and T at 0.44 (0.06 below) is eliminated although the score is 0.17 above; T at 0.46 passes"] = (
        not r_tier["gate1"]["passed"] and r_tier["gate1"]["tiers_below_parent"] == ["T"] and r_tier["gate1"]["score_improvement"] > 0.1
        and r_tier_ok["gate1"]["passed"] and r_tier_ok["outcome"] == "accepted: on the frontier")
    (r_ratio,), _ = gates("ratio", up(0.9, ratio=1.61))
    (r_ratio_ok,), _ = gates("ratiook", up(0.9, ratio=1.59))
    checks["the cost by the service's counts over the program's: pi_0's 1.50, a candidate at 1.61 is eliminated far ahead in score, one at 1.59 passes"] = (
        not r_ratio["gate1"]["passed"] and r_ratio["gate1"]["ratio_ok"] is False and abs(r_ratio["gate1"]["pi0_server_over_program"] - 1.5) < 1e-3
        and "server/program cost" in r_ratio["outcome"] and r_ratio_ok["gate1"]["ratio_ok"] and r_ratio_ok["outcome"] == "accepted: on the frontier")
    viol = {**up(0.9), ("g01", "K6-C36__W"): {"rewards": [[0.9] * 2] * 2, "branches": hit, "violation": (1002,)}}
    (r_viol,), _ = gates("viol", viol)
    viol2 = {**up(0.9), ("g01", "K6-C36__W"): {"rewards": [[0.9] * 2] * 2, "branches": hit, "violation": ()}}
    checks["a run that broke its task's instructions: the candidate is eliminated whatever it scores"] = (
        not r_viol["gate1"]["passed"] and r_viol["gate1"]["runs_breaking_instructions"] == 1 and "breaking the task's instructions: 1" in r_viol["outcome"]
        and gates("viol2", viol2)[0][0]["outcome"] == "accepted: on the frontier")
    (r_dear,), _ = gates("dear", up(0.9, cost=0.9 * 1.06))
    (r_ok,), _ = gates("ok", up(0.9, cost=0.9 * 1.04))
    checks["the spending check on W: 6% above the parent's cost share is no parent, 4% above passes"] = (
        "did not pass the spending check" in r_dear["outcome"] and r_ok["outcome"] == "accepted: on the frontier")
    # ---- the stops
    plan_void = {**flat("g01", 0.9, 2, branches=never), **flat("g02", 0.9, 2, branches=never)}
    recs, (e_v1, _, _) = gates("void1", plan_void, [good(60)], gens=1)
    recs2, (e_v2, _, _) = gates("void2", plan_void, [good(60), good(61)], gens=2)
    checks["dropped after their runs (a block no call executed): one does not stop the line, two in a row do; neither counts as a generation that left the frontier as it was"] = (
        recs[0]["outcome"].startswith("dropped: in functions") and not e_v1.state["stopped"] and e_v1.state["no_change"] == 0
        and "2 generations in a row were dropped after their runs" in e_v2.state["stopped"] and e_v2.state["no_change"] == 0)
    bad = PC6.reply([("decide", "def decide(state):\n    import os\n    return 'none'\n")])
    _, (e_n3, _, _) = gates("norun3", {}, [bad] * 6, gens=3)
    _, (e_n4, _, _) = gates("norun4", {}, [bad] * 8, gens=4)
    checks["dropped before any run (not valid after its one return): three in a row do not stop the line, four do"] = (
        e_n3.state["norun_in_a_row"] == 3 and not e_n3.state["stopped"] and "4 generations in a row were dropped before any run" in e_n4.state["stopped"])
    mixed = {**flat("g02", 0.9, 2, branches=never), **flat("g04", 0.9, 2, branches=never)}
    _, (e_mix, _, _) = gates("mixed", mixed, [bad, bad, good(61), bad, bad, good(62)], gens=4)
    checks["a generation of another sort resets each count: void, not valid, void does not stop the line"] = (
        not e_mix.state["stopped"] and e_mix.state["void_in_a_row"] == 1)
    plan5 = {**{k: v for g in ("g01", "g02", "g03", "g04", "g05") for k, v in up(0.51).items() for k in [(g, k[1])]}}
    _, (e5, _, _) = gates("patience", plan5, [good(60 + i) for i in range(5)], gens=5)
    checks["five generations in a row that leave the frontier as it was stop the line"] = "5 generations in a row left the frontier" in e5.state["stopped"]
    # ---- what the evolver is shown
    req = "\n".join(str(m.get("content", "")) for m in asked[0])
    words = ["needle", "sudoku", "kv_", "log_", "LI2400", "KI2000", "K6-C36", "K8-C48", "t100", "1001", "1002", "interleaved", "retention", "e10", "e10s", "g04"]
    checks["the evolver's request names its line's kind (A) and tasks (A1W ... A2T) only; it says how the line is judged -- one kind, both limits, the service's counts, instructions, the trial with branches; nothing of four kinds"] = (
        not [w for w in words if w in req] and "There is one kind of task, A." in req and "A1W-I1-R1" in req and "four kinds" not in req
        and "reasoning tokens" in req and "break its task's instructions" in req and "none of those calls executes" in req)
    notes["words found in the request"] = [w for w in words if w in req]
    checks["the interface and the judging hold no advice"] = not DOC.advice_problems(e_pass.interface) and not DOC.advice_problems(e_pass.system)
    checks["the evolver's tokens count under the line's cap"] = e_pass.used_tokens() - sum(
        r["prompt_tokens"] for c in e_pass.state["combos"].values() for rs in c["runs"].values() for r in rs if not r.get("adopted")) == 9000 + 1500
    gone = E11.restart(e_pass.state, e_pass.used_tokens())
    checks["the restart of 2026-12-23: every generation out, C and pi_0's baseline kept, nothing used before counted, the evolver's history empty"] = (
        sorted(e_pass.state["combos"]) == ["c0", "p0"] and e_pass.state["frontier"] == ["p0"] and e_pass.state["generation"] == 0 and e_pass.state["history"] == []
        and "g01" in gone["combos"] and e_pass.state["C"] and e_pass.state["baseline"] and (setattr(e_pass, "dummy", 0) or True))
    e_pass.state["reset_tokens"] = e_pass.used_tokens()
    checks["... and after it the line's use starts at 0"] = e_pass.used_tokens() == 0


def trial_part(work: Path, checks: dict[str, bool], notes: dict[str, Any]) -> None:
    """The trial with branches on the recorded calls of one real run (scripted executor and summary)."""
    skills = load_skillset(ROOT / "configs" / "cb_skills_pi0")
    prices = COST.Prices({"scripted-exec": (COST.units(3), COST.units(15)), "scripted-sum": (COST.units(1), COST.units(5))}, sha256="control:e11", unit="control units")
    n = [0]

    def complete(msgs, **kw):
        n[0] += 1
        return G.stored_reply(n[0] - 1), len(json.dumps(msgs)), 50
    r = RUN.run("needle_retention", "K4-C24", G.SEED, arm="evolved", round_id="rec", cfg=RUN.RunConfig(tokens=30_000_000, handoff=True, allow_handoff=False,
                numeric_cost=True, branches=True, cost_limit=1e9), agent_model=G.Scripted, complete=complete, skills=skills, skills_id="pi0",
                out_root=work, models={"executor": "scripted-exec", "summary": "scripted-sum"}, prices=prices)
    sc = E11.server_cost(work / "rec" / r["run"], prices)
    notes["server cost of a real run"] = {"service": sc, "program": r["cost"]["total"]}
    checks["the cost by the service's counts is in the program's unit: on a scripted run (its service counts characters, the program o200k tokens) the two are of one order -- between 0.2 and 20 times -- where the error of 2026-12-22 made it 10,000 times"] = (
        sc is not None and 0.2 < sc / r["cost"]["total"] < 20)
    samples = TRIAL.load([work / "rec" / r["run"]])
    cur = POLICY.functions_of(skills)
    reach = 'def decide(state):\n    if state["context"] >= 0.75 and "compact" not in state["step_actions"]:\n        return "compact"\n    return "none"\n'
    unreach = 'def decide(state):\n    if state["context"] > 5:\n        return "compact"\n    if state["context"] >= 0.75 and "compact" not in state["step_actions"]:\n        return "compact"\n    return "none"\n'
    literal = 'def decide(state):\n    x = 1 if state["context"] >= 0 else None\n    if state["context"] >= 0.75 and "compact" not in state["step_actions"]:\n        return "compact"\n    return "none"\n'
    call = lambda src, br: TRIAL.run({**cur, "decide": src}, ["decide"], samples, work=work / "trial", branches=br)  # noqa: E731
    p_reach, p_un, p_lit, p_off = call(reach, True), call(unreach, True), call(literal, True), call(unreach, False)
    notes["trial"] = {"reach": p_reach, "unreachable": p_un, "literal": p_lit, "off": p_off, "decide samples": sum(len(x.get("decide") or []) for x in samples)}
    checks["the trial with branches: a decide whose blocks all run on the recorded calls passes; one with a block no recorded call reaches (context above 5) is returned, naming the block; a plain-literal side that never runs passes; without branches the same function passes as before"] = (
        p_reach == [] and len(p_un) == 1 and p_un[0].startswith("decide: in a trial run on") and "state[\"context\"] > 5" in p_un[0] and p_lit == [] and p_off == [])
    no_rows = TRIAL.run({**cur, "handoff": 'def handoff(messages, state, tools):\n    if state["handoffs"] > 3:\n        return messages\n    return messages\n'},
                        ["handoff"], [{"decide": []}], work=work / "trial2", branches=True)
    notes["no rows"] = no_rows
    checks["the trial with branches: a rewritten function with blocks and no recorded call to try it on is returned"] = any("no recorded call" in p for p in no_rows)


def width_part(work: Path, checks: dict[str, bool]) -> None:
    import cb_e11 as DRV
    from survival import service as SERVICE
    DRV.SLOTS = work / "slots"
    out = work / "cb"
    RUN.OUT, keep = out, RUN.OUT
    try:
        w = {"start": 8, "min": 4, "max": 12, "up_below": 20, "down_above": 60}
        DRV.adapt(w)
        first = DRV.width_now()
        st = json.loads((DRV.SLOTS / "width.json").read_text())

        def hour(rows: list[dict]) -> int:
            d = out / f"e11A-g01-x-s{len(st['log'])}-{time.time_ns()}" / "r1"
            d.mkdir(parents=True)
            (d / SERVICE.FILE).write_text("".join(json.dumps(r) + "\n" for r in rows))
            s = json.loads((DRV.SLOTS / "width.json").read_text())
            s["checked"] = time.time() - 3601
            (DRV.SLOTS / "width.json").write_text(json.dumps(s))
            DRV.adapt(w)
            shutil.rmtree(d.parent)
            return DRV.width_now()
        row = lambda **k: {"time": time.time(), "role": "executor", "status": 503, "error": "ServiceUnavailableError", "gave_up": False, **k}  # noqa: E731
        a = hour([])
        b = hour([row()] * 61)
        c = hour([row()] * 30)
        d = hour([row(gave_up=True)])
        e = [hour([]) for _ in range(12)][-1]
        f = [hour([row()] * 70) for _ in range(6)][-1]
        checks["the shared width: starts at 8; an hour with no failed try -> 9; 61 -> 7; 30 -> stays; a call given up -> 5; up to at most 12, down to at least 4"] = (
            (first, a, b, c, d, e, f) == (8, 9, 7, 7, 5, 12, 4))
        import threading
        bad: list = []
        stop = [False]
        def reader():
            while not stop[0]:
                try:
                    DRV.width_now()
                except Exception as e:  # noqa: BLE001
                    bad.append(type(e).__name__)
        th = [threading.Thread(target=reader) for _ in range(4)]
        for x in th:
            x.start()
        for _ in range(200):
            s = json.loads((DRV.SLOTS / "width.json").read_text())
            s["checked"] = 0
            (DRV.SLOTS / "w.tmp").write_text(json.dumps(s))
            import os
            os.replace(DRV.SLOTS / "w.tmp", DRV.SLOTS / "width.json")
            DRV.adapt(w)
        stop[0] = True
        for x in th:
            x.join()
        checks["the shared width is read while it is written (200 changes, four readers): no reader ever sees a half-written file"] = not bad
        with DRV.slot(w) as i:
            with DRV.slot(w) as j:
                two = (i, j)
        checks["the shared width: two runs at a time take two different places"] = two[0] != two[1]
    finally:
        RUN.OUT = keep
    drv = (ROOT / "scripts" / "cb_e11.py").read_text(encoding="utf-8")
    checks["the driver: every run with a cost limit, numeric cost readings and marked branches, inside a shared place; the trial with branches; e10s's runs taken over; the process number and log written"] = all(
        x in drv for x in ('"--numeric-cost"', '"--branches"', '"--cost-limit", str(limit)', "with slot(cfg[\"width\"])", "branches=True)", "adopt_from=ROOT / cfg[\"adopt_from\"]", '"pid": os.getpid()'))
    cfg = json.loads((ROOT / "configs" / "cb_evolution_e11.json").read_text())
    seeds = {k: sorted({s for x in v["items"].values() for s in x["seeds"]}) for k, v in cfg["lines"].items()}
    levels = sorted({x["level"] for v in cfg["lines"].values() for x in v["items"].values()})
    checks["the config: four lines A-D, seeds 1001-1004 only (A: two of each of its two levels), no K8-C60, 200M per line (from the restart of 2026-12-23), the models all claude-sonnet-5-5"] = (
        seeds == {"A": [1001, 1002], "B": [1001, 1002, 1003, 1004], "C": [1001, 1002, 1003, 1004], "D": [1001, 1002, 1003, 1004]}
        and "K8-C60" not in levels and cfg["settings"]["max_tokens"] == 200_000_000
        and {*cfg["models"].values(), cfg["evolver"]["model"]} == {"claude-sonnet-5-5"})


def main() -> int:
    require_sandbox("positive control e11")
    CB.ensure()
    work = Path(tempfile.mkdtemp(prefix="pc-e11-", dir=str(ROOT / "outputs")))
    checks: dict[str, bool] = {}
    notes: dict[str, Any] = {}
    try:
        loop_part(work, checks, notes)
        trial_part(work, checks, notes)
        width_part(work, checks)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    print(json.dumps(notes, indent=1, default=str)[:3000])
    bad = [k for k, v in checks.items() if not v]
    print(f"{len(checks) - len(bad)}/{len(checks)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
