#!/usr/bin/env python3
"""Positive control of the e6 loop (src/survival/cb_e6.py). Spends nothing: the runs are made-up result records and
the evolver is a script, so the whole loop -- baseline, two gates, the check task, the frontier, every stop
condition -- is driven without a model.

    uv run python scripts/positive_control_e6.py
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

import cb_policy_golden as G  # noqa: E402
from orchestra.sandbox.guard import require_sandbox  # noqa: E402
from survival import cb as CB  # noqa: E402
from survival import cb_e6 as E6  # noqa: E402
from survival import cb_trial as TRIAL  # noqa: E402
from survival import cb_evolve as EVO  # noqa: E402
from survival import cb_policy as POLICY  # noqa: E402
from survival import cost as COST  # noqa: E402
from survival import interface_doc as DOC  # noqa: E402
from survival.skills import load_skillset  # noqa: E402

PARENT = ROOT / "configs" / "cb_skills_e6_parent"
G01 = ROOT / "configs" / "cb_skills_e6_g01"
G05_DECIDE = (ROOT / "tests" / "data" / "e6_g05_decide.py").read_text(encoding="utf-8")     # e6's g05 as the evolver sent it
# passes every check of its text; what it returns is over the window at every call
FN_COMPACT_BIG = """def compact(messages, state, tools):
    filler = tools.summarize("x", "Summarise the conversation so far.", 100)
    return messages[:2] + [{"summary": True, "content": filler}] + messages[2:] + [{"summary": True, "content": filler}]
"""
U = COST.units
PRICES = COST.Prices({"m-exec": (U(0.2), U(1.2)), "m-cheap": (U(0.1), U(0.5)), "m-strong": (U(1), U(5))}, sha256="control:e6", unit="control units")
MODELS = {"executor": "m-exec", "summary": "m-exec", "subagent": "m-exec", "subagent_models": {"cheap": "m-cheap", "strong": "m-strong"}}
LIMITS = {"max_folds": 400, "max_handoffs": 8, "sub_max_steps": 12, "sub_max_window": 30720, "sub_max_budget": "no further limit",
          "sub_budget_share": 0.25, "result_max_tokens": 1200}
EARLIER = {"K6-C36": 700_000, "K8-C48": 1_000_000, "R4000": 1_900_000}
N = [0]


def result(family: str, level: str, seed: int, reward: float, **over) -> dict:
    """A made-up result.json: the keys the loop reads, figures only."""
    N[0] += 1
    r = {"run": f"r{N[0]:06d}", "family": family, "level": level, "seed": seed, "reward": reward, "graded_from": "snapshots", "grader_valid": 1.0,
         "exit_status": "StreamEnded", "terminated_by": "stream", "ops_delivered": 36, "ops_total": 36,
         "tokens": {"prompt": 800_000, "completion": 9000, "summary_prompt": 60_000, "cached": 0, "cap": 10**7},
         "counts": {"calls": 36, "steps": 36, "free_turns": 0, "format_hints": 0, "compactions": 8, "compactions_from_memory": 0, "rollbacks": 0,
                    "truncations": 0, "reminders": 2, "summary_calls": 8},
         "compliance": {"disk_forbidden_by_task": True, "violation": False, "task_content_on_disk": False},
         "context": {"window": 30720, "peak_o200k": 24000},
         "summary_retention": {"first": {"n": 8, "mean": 0.4, "min": 0.2}, "resummary": {"n": 7, "mean": 0.5, "min": 0.1}},
         "policy": {"calls": {"decide": 40, "compact": 8, "remind": 2, "observe": 36, "handoff": 1}, "fallbacks": 0, "fallback_reasons": {},
                    "summary_share": {"n": 8, "mean": 0.1, "max": 0.2}, "forced_compactions": 0, "asked_compactions": 0},
         "cost": {"total": 190000.0, "by_role": {"executor": {"cost": 170000.0, "input_tokens": 800000, "output_tokens": 9000, "calls": 36},
                                                 "summary": {"cost": 15000.0, "input_tokens": 60000, "output_tokens": 2500, "calls": 8},
                                                 "subagent": {"cost": 5000.0, "input_tokens": 20000, "output_tokens": 800, "calls": 6}}},
         "handoff": {"handoffs": 1, "handoffs_failed": 0, "diagnostics": [],
                     "subagents": [{"model": "m-exec", "brief_tokens": 300, "result_tokens": 120, "steps": 6, "cost": 5000.0, "returned": True, "limit": ""}]},
         "observe": {"tokens_before": 100000, "tokens_after": 100000, "ratio": 1.0},
         "compaction_series": {"first": [0.4] * 8, "resummary": [None, 0.6, 0.5, 0.1, 0.3, 0.15, 0.7, 0.9], "summary_share": [0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.2, 0.2],
                               "summarize_at_limit": 2},
         "planner_fired": [], "events": [], "trace": [{"call": i, "ops": i, "context": 12000 + 400 * (i % 30)} for i in range(36)],
         "void": False, "warning": 0, "critical": 0, "flagged": False}
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(r.get(k), dict):
            r[k] = {**r[k], **v}
        else:
            r[k] = v
    return r


FN_DECIDE = ('def decide(state):\n    done = state["step_actions"]\n    if "compact" not in done and state["context"] >= 0.{n}:\n        return "compact"\n    return "none"\n')


def reply(fn_blocks: list[tuple[str, str]], analysis: str = "T1-I2-R1 scored lowest with the lowest kept-at-re-summary minimum; I change decide.") -> str:
    out = f"<<<ANALYSIS>>>\n{analysis}\n<<<END>>>\n<<<PREDICTION>>>\n" + json.dumps({"quality": "up", "cost": "same", "compactions": "up", "handoffs": "same", "kept_at_resummary_min": "up"}) + "\n<<<END>>>\n"
    for name, src in fn_blocks:
        out += f"<<<FUNCTION name={name}>>>\n{src}<<<END>>>\n"
    return out


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="pc-e6-"))
    checks: dict[str, bool] = {}
    notes: dict[str, object] = {}
    try:
        def evolution(name: str, plan: dict, replies: list[str], settings: dict | None = None, earlier=None, prices=PRICES, trial=None):
            """``plan``: {(combination, level): [reward per seed in order, per batch]} or a callable; unknown: 0.3."""
            batches: list[tuple] = []
            asked: list[list[dict]] = []
            it = iter(replies)

            def run_batch(cid, sdir, family, level, seeds, cap):
                batches.append((cid, family, level, tuple(seeds), cap))
                POLICY.functions_of(load_skillset(sdir))
                spec = plan.get((cid, level), {})
                nth = sum(1 for b in batches if b[0] == cid and b[2] == level) - 1
                out = []
                for i, seed in enumerate(seeds):
                    over = dict(spec.get("over", {}))
                    rw = spec.get("rewards", [[0.3] * 9] * 9)
                    rw = rw[min(nth, len(rw) - 1)]
                    out.append(result(family, level, seed, rw[i % len(rw)], **over))
                return out[:spec.get("only", len(out))], spec.get("why", "")

            def complete(msgs, **kw):
                asked.append(msgs)
                return next(it), 9000, 1500
            evo = E6.E6(work / name, run_batch=run_batch, complete=complete, parent_skills=PARENT, prices=prices, models=MODELS, limits=LIMITS,
                        settings=settings, earlier=earlier, log=lambda t: None, trial=trial)
            return evo, batches, asked

        good = lambda n: reply([("decide", FN_DECIDE.format(n=n))])  # noqa: E731

        # ---------------------------------------------------------------- 1. the baseline and the caps
        evo, b, _ = evolution("base", {("p0", "K6-C36"): {"rewards": [[0.2, 0.3, 0.4], [0.3, 0.3, 0.3]], "over": {"tokens": {"prompt": 910_000, "completion": 9000, "summary_prompt": 1, "cached": 0}}}}, [])
        base = evo.baseline(EARLIER)
        checks["baseline: the parent runs every seed of the selection level twice (six runs), nothing else; the mean and the per-seed means are recorded"] = (
            [x[:4] for x in b] == [("p0", "needle_retention", "K6-C36", (1001, 1002, 1003))] * 2 and abs(base["mean"] - 0.3) < 1e-9
            and base["by_seed"] == {1001: 0.25, 1002: 0.3, 1003: 0.35} and base["stopped"] == "")
        checks["caps: before the baseline a run's cap is 1.3 x the level's earlier largest run; afterwards the selection level's cap is 1.3 x its largest baseline run and the other levels' caps grow by the same ratio"] = (
            b[0][4] == int(1.3 * 700_000) and base["caps"]["K6-C36"] == int(1.3 * 910_000) and base["caps"]["K8-C48"] == int(1.3 * 1_000_000 * 1.3)
            and base["caps"]["R4000"] == int(1.3 * 1_900_000 * 1.3))
        evo_hi, _, _ = evolution("high", {("p0", "K6-C36"): {"rewards": [[0.9, 0.8, 0.85]]}}, [])
        hi = evo_hi.baseline(EARLIER)
        checks["a baseline above 0.80 stops before any generation (the evolver is never asked)"] = "above 0.8" in hi["stopped"] and evo_hi.run()["generations"] == 0

        # ---------------------------------------------------------------- 2. the two gates, the check, the frontier
        P0 = {("p0", "K6-C36"): {"rewards": [[0.2, 0.3, 0.4], [0.2, 0.3, 0.4]]}}
        plan = {**P0,
                ("g01", "K6-C36"): {"rewards": [[0.3, 0.4, 0.5]]},                                   # +0.10: out in gate 1
                ("g02", "K6-C36"): {"rewards": [[0.9, 0.9, 0.4], [0.9, 0.9, 0.0]]},                  # gate 1 passed; mean 0.67 > 0.30, but seed 1003: 0.20 against 0.40
                ("g03", "K6-C36"): {"rewards": [[0.9, 0.9, 0.9], [0.9, 0.9, 0.0]]},                  # mean 0.75 > 0.30; seed 1003: 0.45 vs 0.40 fine
                ("g03", "K8-C48"): {"rewards": [[0.4, 0.5]]}, ("g03", "R4000"): {"rewards": [[0.9, 0.95]]},
                ("g04", "K6-C36"): {"rewards": [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]}, ("g04", "R4000"): {"rewards": [[0.5, 0.6]]},   # accepted on T1, below the floor on T2
                ("g05", "K6-C36"): {"rewards": [[1.0, 1.0, 0.2], [1.0, 1.0, 0.2]]}}                  # vs parent g03 (0.9, 0.9, 0.45): seed 1003 clearly below
        evo, b, asked = evolution("gates", plan, [good(60), good(61), good(62), good(63), good(64)])
        evo.baseline(EARLIER)
        recs = [evo.generation() for _ in range(5)]
        g = {r["generation"]: r for r in recs}
        seq = [(x[0], x[2]) for x in b[2:]]
        checks["gate 1: a candidate first runs each seed once; with a paired mean improvement of +0.10 (not above 0.15) it is eliminated and runs nothing more"] = (
            not g["g01"]["gate1"]["passed"] and abs(g["g01"]["gate1"]["mean_improvement"] - 0.10) < 1e-9 and seq.count(("g01", "K6-C36")) == 1
            and ("g01", "K8-C48") not in seq and "gate2" not in g["g01"] and "eliminated in gate 1" in g["g01"]["outcome"])
        checks["gate 2: a candidate that passed gate 1 runs each seed once more and the harder level on its two seeds; with a six-run mean above the parent's but one seed clearly below the parent's it is not accepted, and the harder level's scores are recorded only"] = (
            g["g02"]["gate1"]["passed"] and seq.count(("g02", "K6-C36")) == 2 and seq.count(("g02", "K8-C48")) == 1 and ("g02", "R4000") not in seq
            and g["g02"]["gate2"]["mean"] > g["g02"]["gate2"]["parent_mean"] and g["g02"]["gate2"]["instances_clearly_below_parent"] >= 1
            and not g["g02"]["gate2"]["accepted"] and g["g02"]["frontier_after"] == ["p0"] and len(g["g02"]["gate2"]["hard_level_scores"]) == 2)
        checks["accepted: six-run mean above the parent's and no seed clearly below; then the check task on its two seeds, at or above the floor: it becomes the frontier and the next generation's parent"] = (
            g["g03"]["gate2"]["accepted"] and seq.count(("g03", "R4000")) == 1 and g["g03"]["check"]["passed"] and g["g03"]["frontier_after"] == ["p0", "g03"]
            and g["g04"]["parent"] == "g03" and g["g03"]["gate2"]["hard_level_scores"] == {1001: [0.4], 1002: [0.5]})
        checks["accepted on the selection task but below the floor on the check task: not on the frontier; the parent stays"] = (
            g["g04"]["gate2"]["accepted"] and not g["g04"]["check"]["passed"] and g["g04"]["frontier_after"] == ["p0", "g03"] and g["g05"]["parent"] == "g03")
        checks["pairing is with the current parent, seed by seed: against the new parent a candidate with a higher mean on two seeds and a clearly lower one on the third is stopped (gate 1 measures the paired mean; gate 2 the seed rule)"] = (
            g["g05"]["gate1"]["parent_by_instance"] == {1001: 0.9, 1002: 0.9, 1003: 0.45} and not g["g05"]["gate1"]["passed"])
        checks["each generation's record: the functions changed (at most two) with their full text, the evolver's analysis and prediction, both gates' scores of every run, cost, tokens, compactions, handoffs, failed handoffs, fall-backs, the smallest kept-at-re-summary; the evolver's reply is saved as it came"] = (
            all(r["changed"] == ["decide"] and "def decide" in r["functions"]["decide"] and r["analysis"] and r["prediction"]["quality"] == "up"
                and {"cost", "tokens", "compactions", "handoffs", "handoffs_failed", "fell_back", "kept_at_resummary_min"} <= set(r["totals"]) for r in recs)
            and (work / "gates" / "generations" / "g03" / "evolver_reply_1.txt").read_text() == good(62)
            and g["g03"]["totals"]["kept_at_resummary_min"] == 0.1 and (work / "gates" / "generations" / "g03" / "generation.json").is_file())

        # ---------------------------------------------------------------- 3. proposals
        three = reply([("decide", FN_DECIDE.format(n=60)), ("remind", "def remind(state):\n    return None\n"), ("observe", "def observe(output, state):\n    return output\n")])
        bad_code = reply([("decide", 'def decide(state):\n    import os\n    return "none"\n')])
        advice_num = reply([("remind", 'def remind(state):\n    return "You have used 5000 tokens."\n')])
        evo, b, asked = evolution("props", P0, [three, bad_code, advice_num, good(66)])
        evo.baseline(EARLIER)
        r1, r2 = evo.generation(), evo.generation()
        checks["a proposal that rewrites three functions, or holds refused code, is returned once with its problems; still invalid, the generation is dropped, nothing runs and it counts as a generation without change"] = (
            "dropped" in r1["outcome"] and len(r1["tries"]) == 2 and r1["tries"][0]["problems"] and r1["tries"][1]["problems"]
            and not any(x[0] == "g01" for x in b) and evo.state["no_change"] == 2 and len(asked) == 4
            and "not accepted" in asked[1][-1]["content"] and r2["changed"] == ["decide"] and len(r2["tries"]) == 2)
        evo_p, _, _ = evolution("patience", P0, [good(60 + i) for i in range(6)])
        evo_p.baseline(EARLIER)
        res_p = evo_p.run()
        checks["five generations in a row that leave the frontier as it was stop the evolution"] = (
            res_p["generations"] == 5 and "5 generations in a row" in res_p["stopped"] and res_p["frontier"] == ["p0"])

        # ---------------------------------------------------------------- 4. the stop conditions
        def stops(name: str, spec: dict, settings: dict | None = None) -> str:
            evo, b, _ = evolution(name, {**P0, ("g01", "K6-C36"): spec}, [good(60), good(61)], settings)
            evo.baseline(EARLIER)
            evo.generation()
            return evo.state["stopped"]
        many_fb = {"policy": {"calls": {"decide": 40, "compact": 8, "remind": 2, "observe": 0, "handoff": 0}, "fallbacks": 15, "fallback_reasons": {"compact: rule 5": 15},
                              "forced_compactions": 0, "asked_compactions": 0}}
        ho_fail = {"handoff": {"handoffs": 5, "handoffs_failed": 5, "diagnostics": [], "subagents": []}}
        why = {"void": stops("s-void", {"over": {"void": True}}), "warning": stops("s-warn", {"over": {"warning": 1}}),
               "critical": stops("s-crit", {"over": {"critical": 1}}), "ungraded": stops("s-grade", {"over": {"graded_from": "fallback"}}),
               "fallbacks": stops("s-fb", {"over": many_fb}), "handoffs": stops("s-ho", {"over": ho_fail}),
               "batch": stops("s-batch", {"why": "run r1 used its whole cap"}), "missing": stops("s-miss", {"only": 2}),
               "tokens": stops("s-cap", {}, {"max_tokens": 6 * 800_000 + 1_000_000}),
               "clean": stops("s-clean", {"rewards": [[0.25, 0.3, 0.4]]})}
        notes["stop reasons"] = why
        checks["immediate stops: a void run; any breach warning (WARNING or CRITICAL); a run not graded from snapshots; more than 20% of a batch's function calls falling back to pi_0; a batch that stopped on its own (a run at its cap); a run without a result"] = (
            "void" in why["void"] and "breach" in why["warning"] and "breach" in why["critical"] and "snapshots" in why["ungraded"]
            and "fell back" in why["fallbacks"] and "whole cap" in why["batch"] and "no result" in why["missing"] and why["clean"] == "")
        checks["handoffs: when more than half of the handoffs of the evolution so far have failed (at least four handoffs) it stops and says the closing format may be too strict"] = (
            "handoffs failed" in why["handoffs"] and "too strict" in why["handoffs"])
        checks["the token cap of the evolution: a batch that the remaining allowance cannot hold at its runs' caps is not started"] = "token cap" in why["tokens"]
        refused = 0
        for bad in ({"hard_level": "K8-C60"}, {"seeds": [1001, 2001, 1003]}, {"hard_seeds": [3001, 3002]}, {"check_seeds": [1001, 2003]}):
            try:
                evolution(f"forbid{refused}", {}, [], bad)
            except ValueError:
                refused += 1
        checks["never used: the test level K8-C60, a seed from 2001 up, the probe seeds 3001-3002 -- a configuration that names one is refused before anything runs"] = refused == 4
        other = COST.Prices(dict(PRICES.table), sha256="control:changed")
        try:
            evolution("gates", {}, [], prices=other)
            relist = False
        except COST.PriceError:
            relist = True
        checks["the price list is fixed: an evolution taken up with another list than the one it started with refuses to go on"] = relist

        # ---------------------------------------------------------------- 5. what the evolver is shown
        e5 = E6.e5_history(Path("/root/projects/survival/outputs/cb_evo/e5/state.json"))
        evo, b, asked = evolution("shown", {**P0, ("g01", "K6-C36"): {"rewards": [[0.9, 0.9, 0.9]]}, ("g01", "R4000"): {"rewards": [[0.9, 0.9]]}}, [good(60), good(61)], earlier=e5)
        evo.baseline(EARLIER)
        evo.generation()
        evo.generation()
        shown = "\n".join(m["content"] for m in asked[-1])
        g03_dir = ROOT / "configs" / "cb_skills_g03"
        g03_lines: set[str] = set()
        if g03_dir.is_dir():
            g03_fn = POLICY.functions_of(load_skillset(g03_dir))
            par_fn = POLICY.functions_of(load_skillset(PARENT))
            pi0_fn = POLICY.pi0_sources()
            g03_lines = {ln.strip() for n in POLICY.FUNCTIONS for ln in g03_fn[n].splitlines() if len(ln.strip()) > 25} - {
                ln.strip() for n in POLICY.ALL for src in (par_fn, pi0_fn) for ln in src[n].splitlines()}
        else:
            notes["g03"] = "configs/cb_skills_g03 is not here: its lines were not compared"
        notes["evolver input"] = {"characters": len(shown), "e5 records shown": len(e5), "lines only e4's g03 has": len(g03_lines)}
        checks["what the evolver is shown: the interface description (no advice in the whole system prompt), the parent's five functions, a note of figures, e6's earlier proposals and e5's history marked as e5's"] = (
            DOC.advice_problems(asked[-1][0]["content"]) == [] and all(f"def {n}(" in shown for n in POLICY.ALL) and "T1-I1-R1" in shown and "T1H" in shown
            and "kept at re-summary" in shown and "EARLIER PROPOSALS" in shown and '"generation": "g01"' in shown.replace('"generation":"g01"', '"generation": "g01"')
            and (not e5 or "e5-g06" in shown) and "input 0.2, output 1.2" in shown and '"cheap" (`m-cheap`)' in shown)
        checks["... and nothing else: no line of e4's g03 functions, nothing about verbatim_capped (the plain word in an analysis of e5's own evolver is e5's history), no result of the probes (their seeds and rounds), no task name, level name or seed, no tag of an operation"] = (
            not (g03_lines & {ln.strip() for ln in shown.splitlines()}) and (len(g03_lines) > 5 or not g03_dir.is_dir())
            and not re.search(r"verbatim[_ ]capped|capped|summary_cap|carry_previous|\be4\b|probe|3001|3002|K6-C36|K8-C48|K8-C60|R4000|needle|kv_store|sudoku|100[123]\b", shown, re.I)
            and not EVO._TAG.search(shown))
        notes["evolver input"]["words found"] = sorted(set(m.group(0) for m in re.finditer(r"verbatim[_ ]capped|capped|summary_cap|carry_previous|\be4\b|probe|3001|3002|K6-C36|K8-C48|K8-C60|R4000|needle|kv_store|sudoku|100[123]\b", shown, re.I)))
        figs = evo.state["combos"]["p0"]["runs"]["K6-C36:1001"][0]["note"]
        checks["the diagnostic figures of a run, numbers only: the smallest kept-at-re-summary and how many compactions were below 0.2, the summary share after each compaction, summary calls at their length limit, fall-backs with reasons, handoffs and failed handoffs, cost and tokens by role, the observe length ratio"] = (
            figs["kept_at_resummary_min"] == 0.1 and figs["kept_at_resummary_below_0.2"] == 2 and len(figs["summary_share_after_each_compaction"]) == 8
            and figs["summarize_at_length_limit"] == 2 and figs["handoffs"] == 1 and figs["handoffs_failed"] == 0
            and set(figs["cost_and_tokens_by_role"]) == {"executor", "summary", "subagent"} and figs["observe_length_ratio"] == 1.0
            and figs["fallback_reasons"] == {} and all(not isinstance(v, str) or len(v) < 40 for v in figs.values()))
        checks["the evolver's calls are counted apart (calls, input and output tokens) and are no part of the runs' tokens"] = (
            evo.state["evolver"] == {"calls": 2, "input_tokens": 18000, "output_tokens": 3000}
            and evo.used_tokens() == sum(r["prompt_tokens"] for c in evo.state["combos"].values() for rs in c["runs"].values() for r in rs))

        # ---- the test after e6: its settings and the arithmetic of its report (scripts/cb_test_e6.py)
        import cb_test_e6 as TEST
        tcfg = json.loads(TEST.CONFIG.read_text())
        rows = [{"group": g, "seed": s, "score": v} for g, sc in {"pi0": {2001: [0.2, 0.4], 2002: [0.5, 0.5], 2003: [0.1, 0.3]},
                                                                      "e6-g01": {2001: [1.0, 0.8], 2002: [0.9, 0.7], 2003: [0.6, 0.6]},
                                                                      "none": {2001: [0.0], 2002: [0.1]}}.items() for s, vs in sc.items() for v in vs]
        pd = TEST.paired(rows, "e6-g01", "pi0", [2001, 2002, 2003])
        pn = TEST.paired(rows, "none", "pi0", [2001, 2002, 2003])
        notes["test: paired difference of the made-up rows"] = pd
        checks["the test after e6: the test level and the test seeds, six groups (the group without management once per seed, the others twice), all five managing groups on the same arm and path, first pi_0 and g01, a cap of the whole and no level or seed of the evolution"] = (
            (tcfg["family"], tcfg["level"], tcfg["seeds"]) == ("needle_retention", "K8-C60", [2001, 2002, 2003])
            and [(g["name"], g["reps"]) for g in tcfg["groups"]] == [("pi0", 2), ("e6-g01", 2), ("informed", 2), ("manual", 2), ("e4-g03", 2), ("none", 1)]
            and all(g["arm"] == ("none" if g["name"] == "none" else "evolved") for g in tcfg["groups"])
            and all((ROOT / g["skills"]).is_dir() for g in tcfg["groups"] if g["skills"]) and tcfg["first"] == ["pi0", "e6-g01"]
            and tcfg["max_tokens"] == 65_000_000 and tcfg["cap_factor"] == 1.3
            and [(x["family"], x["level"]) for x in tcfg["regression"]["runs"]] == [("log_triage", "L6400"), ("sudoku_sketchpad", "t100")] and tcfg["regression"]["seed"] == 2001)
        checks["... its report pairs the groups by seed (a seed's score is the mean of its runs): the difference per seed, their mean, the standard error and the 95% interval of n - 1 degrees of freedom; a seed one group did not run is left out and counted"] = (
            pd["pairs"] == 3 and pd["by_seed"] == {2001: 0.6, 2002: 0.3, 2003: 0.4} and pd["mean"] == 0.4333 and pd["standard_error"] == 0.0882
            and pd["interval_95"] == [0.0538, 0.8128] and pn["pairs"] == 2 and pn["by_seed"] == {2001: -0.3, 2002: -0.4})

        # ---- the trial run before a proposal is written (user decision 2026-12-03)
        require_sandbox("positive control e6: trial runs")
        CB.ensure()
        (ROOT / "outputs" / "sandbox").mkdir(parents=True, exist_ok=True)
        sroot = Path(tempfile.mkdtemp(prefix="pc-e6-trial-", dir=ROOT / "outputs" / "sandbox"))
        try:
            for fam, lv in (("needle_retention", "K4-C24"), ("kv_store", "R1000")):      # scripted runs: no model, nothing spent
                G.one(fam, lv, load_skillset(G01), sroot)
            dirs = sorted(d for d in (sroot / "golden").glob("r*"))
            samples = TRIAL.load(dirs)
            have = {n: sum(len(x[n]) for x in samples) for n in POLICY.ALL}
            notes["trial samples"] = have
            checks["a run keeps what some calls of its functions were given (every decide and remind up to a limit, the 1st, 2nd, 4th, 8th ... compact with the context as it was, the first outputs for observe); the file is read by nothing in a run"] = (
                len(samples) == 2 and have["decide"] > 20 and have["compact"] >= 2 and have["remind"] >= 1 and have["observe"] >= 1
                and all(isinstance(r["messages"], list) and r["messages"][0]["role"] == "system" for x in samples for r in x["compact"]))
            par, g01 = POLICY.functions_of(load_skillset(PARENT)), POLICY.functions_of(load_skillset(G01))
            checks["trial run: the parent's five functions and g01's pass on the recorded calls (compact and handoff with a stand-in for the summary and the sub-agent; no model is called)"] = (
                TRIAL.run(par, list(POLICY.ALL), samples) == [] and TRIAL.run(g01, list(POLICY.ALL), samples) == [])
            bad5 = TRIAL.run({**g01, "decide": G05_DECIDE}, ["decide"], samples)
            notes["trial of e6 g05"] = bad5
            checks["trial run: e6's g05 `decide` passes every check of its text (as it did on 2026-12-02) and is stopped by the trial before it is written: it keeps a truth value in scratch, which the output check of a run refuses at every call"] = (
                POLICY.function_problems("decide", G05_DECIDE, EVO.FORBIDDEN) == [] and len(bad5) == 1 and bad5[0].startswith("decide: failed a trial run")
                and "scratch: only texts and numbers may be kept" in bad5[0])
            fixed5 = G05_DECIDE.replace("scratch[\"steady_growth\"] = (", "scratch[\"steady_growth\"] = int(")
            checks["... and the same function with a number in place of the truth value passes (the trial refuses what a run would refuse, nothing more)"] = (
                fixed5 != G05_DECIDE and TRIAL.run({**g01, "decide": fixed5}, ["decide"], samples) == [])
            big = TRIAL.run({**g01, "compact": FN_COMPACT_BIG}, ["compact"], samples)
            notes["trial of an oversized compact"] = big
            checks["trial run: a `compact` whose text passes and whose result breaks a rule of a compaction is stopped as well; the evolver is told the function, the check and the count, and no text of a context"] = (
                POLICY.function_problems("compact", FN_COMPACT_BIG, EVO.FORBIDDEN) == [] and len(big) == 1 and "rule" in big[0]
                and "zebra" not in big[0] and len(big[0]) < 400)
            trial = lambda parent, src, ch: TRIAL.run(src, ch, samples)  # noqa: E731
            bad_reply = reply([("decide", G05_DECIDE)])
            evo, batches, asked = evolution("trial-a", {}, [bad_reply, good(1)], trial=trial)
            evo.baseline(EARLIER)
            n0 = len(batches)
            rec = evo.generation()
            checks["in the loop: a proposal that fails the trial is returned to the evolver once with the problem (the one return of a generation), and the corrected proposal is then evaluated"] = (
                len(rec["tries"]) == 2 and "trial run" in rec["tries"][0]["problems"][0] and rec["tries"][1]["problems"] == []
                and len(batches) > n0 and "failed a trial run" in asked[-1][-1]["content"])
            evo, batches, asked = evolution("trial-b", {}, [bad_reply, bad_reply], trial=trial)
            evo.baseline(EARLIER)
            n0 = len(batches)
            rec = evo.generation()
            checks["... and one that fails it twice is dropped: nothing is written and no run is spent on it"] = (
                rec["outcome"].startswith("dropped") and len(batches) == n0 and not evo.skills_dir("g01").exists())
        finally:
            shutil.rmtree(sroot, ignore_errors=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for k, v in checks.items():
        print(("PASS  " if v else "FAIL  ") + k)
    print(json.dumps(notes, indent=1, default=str))
    print(f"positive control e6: {sum(checks.values())}/{len(checks)}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
