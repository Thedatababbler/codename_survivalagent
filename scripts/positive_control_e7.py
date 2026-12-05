#!/usr/bin/env python3
"""Positive control of the e7 loop (src/survival/cb_e7.py). Spends nothing: the runs are made-up result records and
the evolver is a script, so the whole loop -- the start condition, two selection tasks, both gates, the frontier,
the stop conditions, what the evolver is shown -- is driven without a model.

    python scripts/positive_control_e7.py
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import positive_control_e6 as PC6  # noqa: E402
from survival import cb_e7 as E7  # noqa: E402
from survival import cb_evolve as EVO  # noqa: E402
from survival import cb_policy as POLICY  # noqa: E402
from survival import interface_doc as DOC  # noqa: E402
from survival.skills import load_skillset  # noqa: E402

PARENT = ROOT / "configs" / "cb_skills_both"
T1 = {"family": "needle_retention", "level": "K6-C36", "seeds": [1001, 1002, 1003], "cost_limit": 108499, "max_folds": 5, "max_handoffs": 18,
      "token_cap": 542_496, "expect_tokens": 400_000, "none_mean": 0.2}
T2 = {"family": "needle_retention", "level": "K8-C48", "seeds": [1001, 1002], "cost_limit": 400000, "max_folds": 9, "max_handoffs": 72,
      "token_cap": 2_000_001, "expect_tokens": 1_500_000, "none_mean": 0.0}
SPEND = {"family": "log_triage", "level": "L3200", "seeds": [1001], "token_cap": 4_500_000, "expect_tokens": 3_500_000}
SET = {"tasks": {"T1": T1, "T2": T2}, "spend": SPEND}
FREE = {"exit_status": "StreamEnded", "ops_delivered": 143, "ops_total": 143, "constraints": None, "cost_trace": [],
        "tokens": {"prompt": 3_000_000, "completion": 50000, "summary_prompt": 300_000, "cached": 0, "cap": 4_500_000}}
LIMITED = {"exit_status": "CostExhausted", "ops_delivered": 28, "ops_total": 36,
           "constraints": {"cost_limit": 108499, "cost_exhausted": True, "ops_undelivered": 8, "max_folds": 5, "max_handoffs": 18, "folds": 3,
                           "summaries_refused": 1, "refused": [{"why": "the cost limit does not hold the summary call"}, {"why": "no fold left"}]},
           "cost": {"total": 100000.0, "by_role": {"executor": {"cost": 85000.0, "input_tokens": 400000, "output_tokens": 4000, "calls": 28},
                                                   "summary": {"cost": 8000.0, "input_tokens": 30000, "output_tokens": 1500, "calls": 3},
                                                   "subagent": {"cost": 7000.0, "input_tokens": 60000, "output_tokens": 2000, "calls": 13}}},
           "cost_trace": [[i, 3500.0 * i] for i in range(1, 29)],
           "handoff": {"handoffs": 13, "handoffs_failed": 3, "diagnostics": [], "subagents": []},
           "tokens": {"prompt": 400_000, "completion": 5000, "summary_prompt": 30_000, "cached": 0, "cap": 542_496}}


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="pc-e7-"))
    checks: dict[str, bool] = {}
    notes: dict[str, object] = {}
    try:
        def evolution(name: str, plan: dict, replies: list[str], settings: dict | None = None):
            """``plan``: {(combination, level): {"rewards": [[per seed] per batch], "over": {...}, "why": ...}}; unknown: 0.5."""
            batches: list[tuple] = []
            asked: list[list[dict]] = []
            it = iter(replies)

            def run_batch(cid, sdir, family, level, seeds, cap, batch_cap):
                batches.append((cid, family, level, tuple(seeds), cap, batch_cap))
                POLICY.functions_of(load_skillset(sdir))
                spec = plan.get((cid, level), {})
                nth = sum(1 for b in batches if b[0] == cid and b[2] == level) - 1
                rw = spec.get("rewards", [[0.5] * 9])
                rw = rw[min(nth, len(rw) - 1)]
                out = [PC6.result(family, level, seed, rw[i % len(rw)], **{**(FREE if level == "L3200" else LIMITED), **spec.get("over", {})}) for i, seed in enumerate(seeds)]
                return out[:spec.get("only", len(out))], spec.get("why", "")

            def complete(msgs, **kw):
                asked.append(msgs)
                return next(it), 9000, 1500
            evo = E7.E7(work / name, run_batch=run_batch, complete=complete, parent_skills=PARENT, prices=PC6.PRICES, models=PC6.MODELS, limits=PC6.LIMITS,
                        settings={**SET, **(settings or {})}, log=lambda t: None)
            return evo, batches, asked

        good = lambda n: PC6.reply([("decide", PC6.FN_DECIDE.format(n=n))])  # noqa: E731
        P0 = {("p0", "K6-C36"): {"rewards": [[0.6, 0.7, 0.8]]}, ("p0", "K8-C48"): {"rewards": [[0.3, 0.5]]},        # T1 0.70, T2 0.40, score 0.55
              ("p0", "L3200"): {"rewards": [[0.9]], "over": {"cost": {"total": 1_000_000.0, "by_role": {}}}}}

        # ---------------------------------------------------------------- 1. settings, the baseline, the start condition
        refused = 0
        for bad in ({"tasks": {"T1": T1, "T2": {**T2, "level": "K8-C60"}}}, {"tasks": {"T1": {**T1, "seeds": [1001, 2001]}, "T2": T2}}, {"spend": {**SPEND, "seeds": [3001]}},
                    {"tasks": {"T1": {**T1, "cost_limit": 0}, "T2": T2}}, {"tasks": {"T1": T1, "T2": {**T2, "max_handoffs": 0}}}, {"tasks": {"T1": T1}},
                    {"spend": {**SPEND, "cost_limit": 5}}):
            try:
                evolution(f"forbid{refused}", {}, [], bad)
            except ValueError:
                refused += 1
        checks["never used: K8-C60, a seed from 2001 up, the probe seeds 3001-3002; a task without a cost limit, a fold limit or a handoff limit, or a single selection task, or a spending check with a cost limit, is refused before anything runs"] = refused == 7
        evo, b, _ = evolution("base", P0, [])
        base = evo.baseline()
        checks["baseline: the parent runs every instance of both selection tasks twice, each run with the token cap of its task, then the task of the spending check once without a limit; the task means, the share of the gap closed and the figures of the spending check are recorded"] = (
            sorted(x[:4] for x in b) == sorted([("p0", "needle_retention", "K6-C36", (1001, 1002, 1003)), ("p0", "needle_retention", "K8-C48", (1001, 1002))] * 2
                                               + [("p0", "log_triage", "L3200", (1001,))])
            and b[-1][2] == "L3200" and {x[2]: x[4] for x in b} == {"K6-C36": 542_496, "K8-C48": 2_000_001, "L3200": 4_500_000} and base["stopped"] == ""
            and abs(base["task_means"]["T1"] - 0.7) < 1e-9 and abs(base["task_means"]["T2"] - 0.4) < 1e-9
            and base["gap_closed"] == {"T1": 0.625, "T2": 0.4} and base["scores"]["T2"] == {"I1": [0.3, 0.3], "I2": [0.5, 0.5]}
            and base["spending_check"]["score"] == 0.9 and base["spending_check"]["cost"] == 1_000_000.0)
        # runs of the parent made before e7 under the same limits are taken over, one per instance
        old = lambda lv, seeds, rw, lim: [PC6.result("needle_retention", lv, sd, rw[i], **{**LIMITED, "constraints": {**LIMITED["constraints"], **lim}}) for i, sd in enumerate(seeds)]  # noqa: E731
        k1 = {"cost_limit": T1["cost_limit"], "max_folds": T1["max_folds"], "max_handoffs": T1["max_handoffs"]}
        k2 = {"cost_limit": T2["cost_limit"], "max_folds": T2["max_folds"], "max_handoffs": T2["max_handoffs"]}
        adopt = {"K6-C36": old("K6-C36", [1001, 1002, 1003], [1.0, 1.0, 1.0], k1), "K8-C48": old("K8-C48", [1001, 1002], [0.5, 0.5], k2)}
        evo_a, ba, _ = evolution("adopt", P0, [])
        base_a = evo_a.baseline(adopt)
        used_a = evo_a.used_tokens()
        base_a2 = evo_a.baseline(adopt)                  # taken up again: nothing runs twice, nothing is taken over twice
        notes["adopted baseline"] = {"batches": [x[:4] for x in ba], "task_means": base_a["task_means"], "used": used_a}
        checks["runs of the parent made before e7 under exactly the task's limits are taken over (one per instance), so the baseline adds only one more run per instance; they are marked, are no part of e7's tokens, and count in the parent's means; taken up again, nothing is run or taken over twice"] = (
            sorted(x[:4] for x in ba) == sorted([("p0", "needle_retention", "K6-C36", (1001, 1002, 1003)), ("p0", "needle_retention", "K8-C48", (1001, 1002)), ("p0", "log_triage", "L3200", (1001,))])
            and abs(base_a["task_means"]["T1"] - 0.85) < 1e-9 and abs(base_a["task_means"]["T2"] - 0.45) < 1e-9 and len(base_a["adopted_runs"]) == 5
            and used_a == 5 * 400_000 + 3_000_000 and base_a2["task_means"] == base_a["task_means"] and len(ba) == 3
            and all(len(v) == 2 for k_, v in evo_a.state["combos"]["p0"]["runs"].items() if not k_.startswith("L3200")))
        try:
            evolution("adopt-bad", P0, [])[0].baseline({"K6-C36": old("K6-C36", [1001], [1.0], {**k1, "cost_limit": 99999})})
            wrong = False
        except ValueError:
            wrong = True
        checks["a run made under another cost limit is not taken over: the evolution refuses to start with it"] = wrong
        outside = {}
        for name, plan in (("low", {**P0, ("p0", "K8-C48"): {"rewards": [[0.1, 0.2]]}}), ("high", {**P0, ("p0", "K6-C36"): {"rewards": [[0.9, 0.9, 0.9]]}}),
                           ("edge", {("p0", "K6-C36"): {"rewards": [[0.85, 0.85, 0.85]]}, ("p0", "K8-C48"): {"rewards": [[0.2, 0.2]]}})):
            e, _, asked = evolution("start-" + name, plan, [])
            st = e.baseline()["stopped"]
            outside[name] = (st, e.run()["generations"] if st else None, len(asked))
        notes["start condition"] = outside
        checks["the start condition: a parent whose mean on either selection task is below 0.2 or above 0.85 stops before any generation (the evolver is never asked); exactly 0.2 and 0.85 are inside"] = (
            "T2" in outside["low"][0] and "outside 0.2 .. 0.85" in outside["low"][0] and outside["low"][1:] == (0, 0)
            and "T1" in outside["high"][0] and outside["high"][1:] == (0, 0) and outside["edge"][0] == "")

        # ---------------------------------------------------------------- 2. the two gates
        plan = {**P0,
                ("g01", "K6-C36"): {"rewards": [[0.7, 0.8, 0.9]]}, ("g01", "K8-C48"): {"rewards": [[0.3, 0.5]]},                  # T1 +0.10, T2 +0: score +0.05, not above
                ("g02", "K6-C36"): {"rewards": [[1.0, 1.0, 1.0]]}, ("g02", "K8-C48"): {"rewards": [[0.3, 0.38]]},                 # score +0.12, T2 -0.06: out
                ("g03", "K6-C36"): {"rewards": [[0.9, 0.9, 0.9], [0.6, 0.6, 0.6]]}, ("g03", "K8-C48"): {"rewards": [[0.4, 0.4], [0.4, 0.4]]},   # gate 1 +0.10; both rounds +0.025: no
                ("g04", "K6-C36"): {"rewards": [[0.9, 0.9, 0.9], [0.8, 0.8, 0.8]]}, ("g04", "K8-C48"): {"rewards": [[0.4, 0.5], [0.3, 0.3]]},   # T1 0.85, T2 0.375 (-0.025): +0.0625
                ("g04", "L3200"): {"rewards": [[0.86]], "over": {"cost": {"total": 900_000.0, "by_role": {}}}},                  # 0.04 below the parent, cheaper: passes
                ("g05", "K6-C36"): {"rewards": [[0.9, 0.9, 0.9]]}, ("g05", "K8-C48"): {"rewards": [[0.4, 0.4]]},                  # against g04 (0.85, 0.375): +0.0375
                ("g06", "K6-C36"): {"rewards": [[1.0, 1.0, 1.0]]}, ("g06", "K8-C48"): {"rewards": [[0.5, 0.5]]},                  # both gates passed against g04
                ("g06", "L3200"): {"rewards": [[0.95]], "over": {"cost": {"total": 900_001.0, "by_role": {}}}},                  # dearer than g04's run
                ("g07", "K6-C36"): {"rewards": [[1.0, 1.0, 1.0]]}, ("g07", "K8-C48"): {"rewards": [[0.5, 0.5]]},
                ("g07", "L3200"): {"rewards": [[0.80]], "over": {"cost": {"total": 500_000.0, "by_role": {}}}}}                  # cheaper, but 0.06 below g04's 0.86
        evo, b, asked = evolution("gates", plan, [good(60 + i) for i in range(7)])
        evo.baseline()
        recs = [evo.generation() for _ in range(7)]
        g = {r["generation"]: r for r in recs}
        seq = [(x[0], x[2]) for x in b]
        notes["gates"] = {k: {x: v.get(x) for x in ("outcome",)} | {"g1": v["gate1"]["score_improvement"], "g2": (v.get("gate2") or {}).get("score_improvement")} for k, v in g.items()}
        checks["gate 1: the candidate runs every instance of both tasks once; the score is the mean of the two task means; an improvement of exactly 0.05 is not above 0.05, it is eliminated and runs nothing more"] = (
            not g["g01"]["gate1"]["passed"] and g["g01"]["gate1"]["score_improvement"] == 0.05 and g["g01"]["gate1"]["task_means"] == {"T1": 0.8, "T2": 0.4}
            and seq.count(("g01", "K6-C36")) == 1 and seq.count(("g01", "K8-C48")) == 1 and ("g01", "L3200") not in seq and "gate2" not in g["g01"])
        checks["gate 1: a candidate whose score is well above the parent's but whose mean on one task is more than 0.05 below the parent's is eliminated, and the record names the task"] = (
            g["g02"]["gate1"]["score_improvement"] > 0.05 and g["g02"]["gate1"]["tasks_below_parent"] == ["T2"] and not g["g02"]["gate1"]["passed"]
            and "T2" in g["g02"]["outcome"] and seq.count(("g02", "K6-C36")) == 1)
        checks["gate 2: a candidate that passed gate 1 runs every instance once more and nothing else; when its runs of both rounds together no longer meet the conditions it is not accepted and the parent stays"] = (
            g["g03"]["gate1"]["passed"] and seq.count(("g03", "K6-C36")) == 2 and seq.count(("g03", "K8-C48")) == 2 and ("g03", "L3200") not in seq
            and g["g03"]["gate2"]["score_improvement"] == 0.025 and not g["g03"]["gate2"]["accepted"] and g["g03"]["frontier_after"] == ["p0"]
            and g["g04"]["parent"] == "p0")
        checks["accepted: both rounds together are more than 0.05 above the parent and no task more than 0.05 below (a task 0.025 below is allowed); then the spending check, one run without a cost limit: a score 0.04 below the parent's and a lower cost pass, and it is the next generation's parent"] = (
            g["g04"]["gate2"]["accepted"] and g["g04"]["gate2"]["score_improvement"] == 0.0625 and g["g04"]["gate2"]["task_means"] == {"T1": 0.85, "T2": 0.375}
            and seq.count(("g04", "L3200")) == 1 and g["g04"]["spending_check"]["passed"] and g["g04"]["spending_check"]["parent"]["cost"] == 1_000_000.0
            and g["g04"]["frontier_after"] == ["p0", "g04"] and g["g05"]["parent"] == "g04"
            and g["g05"]["gate1"]["parent_task_means"] == {"T1": 0.85, "T2": 0.375} and not g["g05"]["gate1"]["passed"])
        checks["the spending check is set against the current parent's own run: a version that passed both gates but costs more there than the parent (by one unit), or scores more than 0.05 below it, is marked as not having passed the spending check, stays in the record, is not on the frontier and is no parent"] = (
            g["g06"]["gate2"]["accepted"] and not g["g06"]["spending_check"]["passed"] and g["g06"]["spending_check"]["parent"]["cost"] == 900_000.0
            and "did not pass the spending check" in g["g06"]["outcome"] and g["g06"]["frontier_after"] == ["p0", "g04"] and g["g07"]["parent"] == "g04"
            and g["g07"]["gate2"]["accepted"] and not g["g07"]["spending_check"]["passed"] and g["g07"]["spending_check"]["candidate"]["score"] == 0.8
            and evo.state["combos"]["g06"]["status"].startswith("accepted in gate 2; did not pass") and evo.state["no_change"] == 3 and "g06" in evo.state["combos"])
        checks["each generation's record: the changed functions in full, the evolver's analysis and prediction, every run's score by task and instance, the share of the gap closed for the candidate and the parent, and the totals (operations delivered and not, runs that used up the cost limit, calls the cost limit refused, handoffs and failed ones)"] = (
            all("def decide" in r["functions"]["decide"] and r["analysis"] and set(r["gap_closed"]) == {"candidate", "parent"}
                and {"operations_delivered", "operations_not_delivered", "runs_that_used_up_the_cost_limit", "calls_refused_by_cost_limit", "handoffs", "handoffs_failed"} <= set(r["totals"])
                for r in recs[:5])
            and g["g04"]["gap_closed"] == {"candidate": {"T1": 0.8125, "T2": 0.375}, "parent": {"T1": 0.625, "T2": 0.4}}
            and g["g04"]["totals"]["runs"] == 11 and g["g04"]["totals"]["operations_not_delivered"] == 80 and g["g04"]["totals"]["calls_refused_by_cost_limit"] == 20
            and (work / "gates" / "generations" / "g04" / "generation.json").is_file())

        # ---------------------------------------------------------------- 3. what the evolver is shown
        shown = "\n".join(m["content"] for m in asked[-1])
        figs = evo.state["combos"]["p0"]["runs"]["K6-C36:1001"][0]["note"]
        notes["evolver input"] = {"characters": len(shown), "figures of the limits": {k: figs[k] for k in (
            "operations_delivered", "operations_not_delivered", "cost_limit", "cost_limit_used_up", "cost_share_at_each_tenth_of_operations", "compactions",
            "compactions_limit", "handoffs", "handoffs_failed", "handoffs_limit", "subagent_cost_share", "calls_refused_by_cost_limit", "requests_refused_by_a_count_limit")}}
        checks["the diagnostic figures of a run under limits: operations delivered and not delivered, the share of the cost limit used at each tenth of the operations (only the tenths the run reached), compactions and handoffs used with their limits, failed handoffs, the sub-agents' share of the cost, the calls the cost limit refused"] = (
            figs["operations_delivered"] == 28 and figs["operations_not_delivered"] == 8 and figs["cost_limit_used_up"] is True
            and len(figs["cost_share_at_each_tenth_of_operations"]) == 8 and abs(figs["cost_share_at_each_tenth_of_operations"][-1] - 98000 / 108499) < 1e-3
            and (figs["compactions"], figs["compactions_limit"]) == (8, 5) and (figs["handoffs"], figs["handoffs_failed"], figs["handoffs_limit"]) == (13, 3, 18)
            and figs["subagent_cost_share"] == 0.07 and figs["calls_refused_by_cost_limit"] == 2 and figs["requests_refused_by_a_count_limit"] == 1)
        checks["what the evolver is shown: the interface description states the hard limit on cost and what happens when it is used up, the limits of each task by its label, the readings of cost and handoffs left; the parent's five functions; the note with the figures of the limits; e7's own earlier proposals"] = (
            DOC.advice_problems(asked[-1][0]["content"]) == [] and all(f"def {n}(" in shown for n in POLICY.ALL)
            and "has a hard limit on cost (by task -- T1: 108499; T2: 400000; T3: none)" in shown and "no further operation is delivered" in shown
            and '"cost_left": what is left' in shown and '"handoffs_left": the handoffs counted' in shown
            and "compactions: by task -- T1: 5; T2: 9; T3: none" in shown and "handoffs: by task -- T1: 18; T2: 72; T3: none" in shown
            and "T1-I1-R1" in shown and "T2-I2-R2" in shown and "T3-I1-R1" in shown and "without a cost limit" in shown and "spending_check" in shown and "delivered / not" in shown and "EARLIER PROPOSALS" in shown
            and "more than 0.05" in shown and "on neither task" in shown and '"generation":"g04"' in shown.replace('"generation": "g04"', '"generation":"g04"'))
        notes["shown: missing"] = [x for x in ("has a hard limit on cost (by task -- T1: 108499; T2: 400000; T3: none)", "no further operation is delivered", '"cost_left": what is left',
                                                '"handoffs_left": the handoffs counted', "compactions: by task -- T1: 5; T2: 9; T3: none", "handoffs: by task -- T1: 18; T2: 72; T3: none",
                                                "T1-I1-R1", "T2-I2-R2", "T3-I1-R1", "without a cost limit", "spending_check", "delivered / not", "EARLIER PROPOSALS",
                                                "more than 0.05", "on neither task") if x not in shown]
        words = sorted(set(m.group(0) for m in re.finditer(r"K6-C36|K8-C48|K8-C60|L3200|L6400|R4000|needle|kv_store|log_triage|triage|sudoku|\b100[123]\b|\be6\b|\be5\b", shown, re.I)))
        notes["evolver input"]["words found"] = words
        checks["... and nothing else: no task name, level name or seed, no tag of an operation, nothing of an earlier evolution"] = words == [] and not EVO._TAG.search(shown)

        # ---------------------------------------------------------------- 4. the stop conditions
        def stops(name: str, spec: dict, settings: dict | None = None, level: str = "K6-C36") -> str:
            e, _, _ = evolution(name, {**P0, ("g01", level): spec}, [good(60), good(61)], settings)
            e.baseline()
            e.generation()
            return e.state["stopped"]
        ho_fail = {"handoff": {"handoffs": 40, "handoffs_failed": 40, "diagnostics": [], "subagents": []}}
        many_fb = {"policy": {"calls": {"decide": 40, "compact": 8, "remind": 2, "observe": 0, "handoff": 0}, "fallbacks": 15, "fallback_reasons": {"compact: rule 5": 15},
                              "forced_compactions": 0, "asked_compactions": 0}}
        why = {"void": stops("s-void", {"over": {"void": True}}), "warning": stops("s-warn", {"over": {"warning": 1}}, level="K8-C48"),
               "ungraded": stops("s-grade", {"over": {"graded_from": "fallback"}}), "fallbacks": stops("s-fb", {"over": many_fb}),
               "handoffs": stops("s-ho", {"over": ho_fail}), "batch": stops("s-batch", {"why": "run r1 used its whole cap"}, level="K8-C48"),
               "over": stops("s-over", {"over": {"constraints": {**LIMITED["constraints"], "replies_over_reservation": 2}}}),
               "missing": stops("s-miss", {"only": 2}), "clean": stops("s-clean", {}),
               "tokens": stops("s-cap", {}, {"max_tokens": 10 * 400_000 + 2_000_000})}
        notes["stop reasons"] = why
        checks["stops: a void run; a breach warning; a run not graded from snapshots; more than 20% of a batch's function calls falling back; a reply longer than what was reserved under the cost limit; a batch that stopped on its own; a run without a result -- on either task; a run that used up its cost limit is an ordinary result and stops nothing"] = (
            "void" in why["void"] and "breach" in why["warning"] and "snapshots" in why["ungraded"] and "fell back" in why["fallbacks"]
            and "whole cap" in why["batch"] and "no result" in why["missing"] and why["clean"] == "" and "longer than what was reserved" in why["over"])
        checks["handoffs: when more than half of the handoffs of the evolution so far have failed it stops (the parent's own 3 failed of 13 per run do not)"] = "handoffs failed" in why["handoffs"]
        checks["the token cap of the evolution counts every run of e7, the baseline included; a batch that what is left cannot hold at its runs' caps is not started"] = "token cap" in why["tokens"]
        e, b2, _ = evolution("caps", P0, [])
        e.baseline()
        first = {x[2]: x for x in b2[:2]}
        notes["batch caps"] = {k: v[5] for k, v in first.items()}
        checks["the cap holds strictly: before a batch what its runs are expected to use is set against what is left (first the settings' figure, later 1.15 x the largest run of the level so far); the tasks of a batch divide what is left between them, and that share is passed down as the cap of the batch"] = (
            sum(v[5] for v in first.values()) <= 65_000_000 and abs(first["K6-C36"][5] / first["K8-C48"][5] - (3 * 400_000) / (2 * 1_500_000)) < 1e-3
            and e.expect("K6-C36") == int(1.15 * 400_000) and e.expect("L3200") == 3_500_000)
        evo_p, _, _ = evolution("patience", P0, [good(60 + i) for i in range(6)])
        evo_p.baseline()
        res_p = evo_p.run()
        checks["five generations in a row that leave the frontier as it was stop the evolution"] = (
            res_p["generations"] == 5 and "5 generations in a row" in res_p["stopped"] and res_p["frontier"] == ["p0"])

        # ---------------------------------------------------------------- 5. the settings file, when it is there
        cfg_file = ROOT / "configs" / "cb_evolution_e7.json"
        if cfg_file.is_file():
            c = json.loads(cfg_file.read_text())["settings"]
            groups = json.loads((ROOT / "configs" / "cb_constraint_groups.json").read_text())["groups"]
            full = json.loads(cfg_file.read_text())
            for x in c["tasks"].values():
                x["token_cap"] = 1
            E7.check_settings({**E7.SETTINGS, **c})
            checks["configs/cb_evolution_e7.json: five functions open from the fixed group with both actions; the two selection levels with seeds 1001-1003 under 0.5 x C (77,500 and 134,396), folds 5 and 10, handoffs 18 and 24; the parent's runs of 2026-12-05 taken over; the spending check on another task, one seed, no limit; margins 0.05, start range 0.2 .. 0.85, patience 5, a cap of 65M prompt tokens"] = (
                [(c["tasks"][t]["family"], c["tasks"][t]["level"], c["tasks"][t]["seeds"], c["tasks"][t]["cost_limit"], c["tasks"][t]["max_folds"], c["tasks"][t]["max_handoffs"]) for t in ("T1", "T2")]
                == [("needle_retention", "K6-C36", [1001, 1002, 1003], 77500, 5, 18), ("needle_retention", "K8-C48", [1001, 1002, 1003], 134396, 10, 24)]
                and (c["spend"]["family"], c["spend"]["level"], c["spend"]["seeds"]) == ("log_triage", "L3200", [1001]) and "cost_limit" not in c["spend"]
                and full["adopt"] == {"K6-C36": "c3-both-K6-C36-50", "K8-C48": "c3-both-K8-C48-50"}
                and (c["gate_margin"], c["task_drop"], c["spend_drop"], c["start_low"], c["start_high"], c["patience"], c["max_tokens"], c["baseline_reps"]) == (0.05, 0.05, 0.05, 0.2, 0.85, 5, 65_000_000, 2)
                and any(g_["name"] == "both" and g_["skills"] == "configs/cb_skills_both" for g_ in groups) and E7.FUNCTIONS == POLICY.ALL and EVO.MAX_FUNCTIONS == 2)
        else:
            notes["settings file"] = "configs/cb_evolution_e7.json is not there yet: not checked"
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for k, v in checks.items():
        print(("PASS  " if v else "FAIL  ") + k)
    print(json.dumps(notes, indent=1, default=str))
    print(f"positive control e7: {sum(checks.values())}/{len(checks)}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
