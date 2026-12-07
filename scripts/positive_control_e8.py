#!/usr/bin/env python3
"""Positive control of the e8 loop (src/survival/cb_e8.py). Spends nothing: made-up result records and a scripted
evolver, as the control of e7 (which covers the gates and the stop conditions the two share).

    python scripts/positive_control_e8.py [--e7 <directory of e7's record>]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import positive_control_e6 as PC6  # noqa: E402
import positive_control_e7 as PC7  # noqa: E402
from survival import cb_e8 as E8  # noqa: E402
from survival import cb_evolve as EVO  # noqa: E402
from survival import cb_policy as POLICY  # noqa: E402
from survival.skills import load_skillset  # noqa: E402

PARENT = ROOT / "configs" / "cb_skills_pi0"
ALLOWED = [ROOT / "configs" / "cb_skills_pi0", ROOT / "configs" / "cb_policy_pi0"]
OLD = [ROOT / "configs" / x for x in ("cb_handoff_rule", "cb_skills_both", "cb_skills_handoff_only", "cb_skills_e6_g01", "cb_skills_g03")]
strip = lambda t: {k: v for k, v in t.items() if k != "none_mean"}  # noqa: E731
SET = {"tasks": {"T1": strip(PC7.T1), "T2": strip(PC7.T2)}, "spend": PC7.SPEND}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e7", default=str(ROOT / "outputs" / "cb_evo" / "e7"))
    a = ap.parse_args()
    e7 = Path(a.e7)
    old = [*OLD, *([e7 / "combos", *sorted((e7 / "generations").glob("*/evolver_reply_*.txt"))] if (e7 / "combos").is_dir() else [])]
    work = Path(tempfile.mkdtemp(prefix="pc-e8-"))
    checks: dict[str, bool] = {}
    notes: dict[str, object] = {"e7's record": str(e7) if (e7 / "combos").is_dir() else "not here: the check runs on the files of configs/ only"}
    try:
        def evolution(name: str, plan: dict, replies: list[str], settings: dict | None = None, parent: Path = PARENT, forbidden: list[Path] | None = None):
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
                return [PC6.result(family, level, seed, rw[i % len(rw)], **{**(PC7.FREE if level == "L3200" else PC7.LIMITED), **spec.get("over", {})})
                        for i, seed in enumerate(seeds)], spec.get("why", "")

            def complete(msgs, **kw):
                asked.append(msgs)
                return next(it), 9000, 1500
            evo = E8.E8(work / name, forbidden=old if forbidden is None else forbidden, allowed=ALLOWED, run_batch=run_batch, complete=complete, parent_skills=parent,
                        prices=PC6.PRICES, models=PC6.MODELS, limits=PC6.LIMITS, settings={**SET, **(settings or {})}, log=lambda t: None)
            return evo, batches, asked

        good = lambda n: PC6.reply([("decide", PC6.FN_DECIDE.format(n=n))])  # noqa: E731
        P0 = {("p0", "K6-C36"): {"rewards": [[0.3, 0.3, 0.3]]}, ("p0", "K8-C48"): {"rewards": [[0.1, 0.1]]}}        # T1 0.30, T2 0.10: below e7's start range

        # ---------------------------------------------------------------- 1. the parent and its baseline
        fns = POLICY.functions_of(load_skillset(PARENT))
        src = {n: f if isinstance(f, str) else getattr(f, "source", str(f)) for n, f in fns.items()} if isinstance(fns, dict) else {}
        texts = {d.name: (d / "SKILL.md").read_text() for d in PARENT.iterdir() if (d / "SKILL.md").is_file()}
        cur = EVO.current_functions({d: texts[d] for d in E8.E7.DOCS}, E8.FUNCTIONS)
        notes["parent"] = {n: len(cur[n].splitlines()) for n in cur}
        checks["the parent is pi_0 on the unified interface: `handoff` and `observe` are the empty functions, `decide` never returns a handoff, and nothing in it starts a sub-agent"] = (
            cur["handoff"].strip() == "def handoff(messages, state, tools):\n    return messages" and cur["observe"].strip().endswith("return output")
            and len(cur["observe"].strip().splitlines()) == 2 and "handoff" not in cur["decide"] and all("spawn" not in v for v in cur.values()))
        evo, b, _ = evolution("base", P0, [])
        base = evo.baseline()
        checks["baseline: two runs of every instance of both tasks, measured anew; nothing is taken over and a run made before e8 is refused; no start range (a parent at 0.30 and 0.10 starts); the run of the spending check is not made yet; no share of a gap is computed"] = (
            sorted(x[:4] for x in b) == sorted([("p0", "needle_retention", "K6-C36", (1001, 1002, 1003)), ("p0", "needle_retention", "K8-C48", (1001, 1002))] * 2)
            and base["stopped"] == "" and base["adopted_runs"] == [] and base["spending_check"] is None and base["gap_closed"] == {"T1": None, "T2": None}
            and abs(base["task_means"]["T1"] - 0.3) < 1e-9)
        refused = 0
        for bad in ({"tasks": {"T1": PC7.T1, "T2": strip(PC7.T2)}}, {"spend_baseline": True}, {"tasks": {"T1": strip(PC7.T1), "T2": {**strip(PC7.T2), "level": "K8-C60"}}}):
            try:
                evolution(f"bad{refused}", {}, [], bad)
            except ValueError:
                refused += 1
        try:
            evolution("adopt", P0, [])[0].baseline({"K6-C36": []} | {"K8-C48": [PC6.result("needle_retention", "K8-C48", 1001, 0.5, **PC7.LIMITED)]})
        except ValueError:
            refused += 1
        try:
            evolution("nolist", P0, [], forbidden=[work / "not-there"])
        except ValueError:
            refused += 1
        checks["refused before anything runs: settings that hold a result of a fixed group, a baseline run of the spending check, the test level, runs to take over, and a list of forbidden material that is not there"] = refused == 5

        # ---------------------------------------------------------------- 2. the loop: gates, the late run of the spending check, the new parent
        plan = {**P0,
                ("g01", "K6-C36"): {"rewards": [[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]}, ("g01", "K8-C48"): {"rewards": [[0.2, 0.2], [0.2, 0.2]]},
                ("p0", "L3200"): {"rewards": [[0.9]], "over": {"cost": {"total": 1_000_000.0, "by_role": {}}}},
                ("g01", "L3200"): {"rewards": [[0.9]], "over": {"cost": {"total": 900_000.0, "by_role": {}}}},
                ("g02", "K6-C36"): {"rewards": [[0.5, 0.5, 0.5]], "over": {"handoff": {"handoffs": 400, "handoffs_failed": 400, "diagnostics": [], "subagents": []}}},
                ("g02", "K8-C48"): {"rewards": [[0.2, 0.2]]}}
        evo, b, asked = evolution("loop", plan, [good(60 + i) for i in range(8)])
        evo.baseline()
        r1 = evo.generation()
        r2 = evo.generation()
        seq = [(x[0], x[2]) for x in b]
        notes["loop"] = {"g01": r1["outcome"], "g02": r2["outcome"], "stopped": evo.state["stopped"], "handoffs failed": [evo.state["handoffs_failed"], evo.state["handoffs"]]}
        checks["a candidate that passes both gates reaches the spending check: the parent's run of it is made then (once), then the candidate's; accepted, it is the next generation's parent"] = (
            r1["gate2"]["accepted"] and seq.index(("p0", "L3200")) > seq.index(("g01", "K8-C48")) and seq.index(("g01", "L3200")) > seq.index(("p0", "L3200"))
            and seq.count(("p0", "L3200")) == 1 and r1["spending_check"]["passed"] and r1["frontier_after"] == ["p0", "g01"] and r2["parent"] == "g01")
        checks["failed handoffs stop nothing: a generation whose every handoff failed (well over half of all so far) is judged by its score like any other, the counts are kept, and the evolution goes on"] = (
            evo.state["stopped"] == "" and evo.state["handoffs_failed"] > evo.state["handoffs"] / 2 and "eliminated in gate 1" in r2["outcome"]
            and r2["totals"]["handoffs_failed"] == 1200 + 3 * 2)
        evo_p, _, _ = evolution("patience", {}, [good(60 + i) for i in range(6)])          # every run 0.5: no candidate is better than the parent
        evo_p.baseline()
        res_p = evo_p.run()
        notes["patience"] = res_p
        checks["five generations in a row that leave the frontier as it was stop the evolution; every other stop of e7 (a void run, a breach warning, a reply longer than reserved, the token cap) is e7's code unchanged"] = (
            res_p["generations"] == 5 and "5 generations in a row" in res_p["stopped"] and E8.E8.batches is E8.E7.E7.batches and E8.E8.evaluate is E8.E7.E7.evaluate)

        # ---------------------------------------------------------------- 3. what the evolver may not read
        prints = evo.prints()
        shown = ["\n".join(m["content"] for m in msgs) for msgs in asked]
        notes["forbidden"] = {"files": len(E8.files_of(old)), "lines the check knows": len(prints), "requests checked": len(shown), "characters of the last": len(shown[-1])}
        rule = (ROOT / "configs" / "cb_handoff_rule" / "handoff.py").read_text()
        rule_lines = E8.lines_of(rule) - E8.fingerprints(ALLOWED, [])
        checks["the check knows the material: the lines of the fixed handoff rule and its wording, of the fixed groups with a handoff, of e6's g01 and of e4's g03 that are not pi_0's (and, where e7's record is, of every proposal of e7)"] = (
            len(prints) > 100 and rule_lines <= prints
            and 'if "handoff" not in done and "compact" not in done and state["allow_handoff"] and state["handoffs_left"] > 0:' in prints
            and all(E8.fingerprints([p], ALLOWED) <= prints and E8.fingerprints([p], ALLOWED) for p in OLD)
            and not (prints & E8.fingerprints(ALLOWED, [])))
        checks["every request of the loop (the interface description, pi_0's five functions, the note, e8's own earlier proposals) holds none of it: no such line, none of the groups' names"] = (
            len(shown) == 2 and all(E8.leaks(t, prints) == [] for t in shown) and all(f"def {n}(" in shown[0] for n in POLICY.ALL)
            and "EARLIER PROPOSALS" in shown[-1] and "T1-I1-R1" in shown[0])
        words = sorted({w for w in ("K6-C36", "K8-C48", "L3200", "needle", "log_triage", "1001", "none_mean", "0.194", "0.146", "0.657", "0.794", "0.722") if w in shown[-1]})
        notes["words found"] = words
        checks["... and no task name, level, seed, or figure of a fixed group's result"] = words == []
        planted = {}
        for name, parent in (("both", ROOT / "configs" / "cb_skills_both"), ("g01", ROOT / "configs" / "cb_skills_e6_g01")):
            e, _, asked_p = evolution("leak-" + name, P0, [good(60)], parent=parent)
            e.baseline()
            try:
                e.generation()
                planted[name] = "sent"
            except E8.Leak as x:
                planted[name] = (len(asked_p), e.state["stopped"], str(x)[:160])
        notes["planted"] = planted
        checks["planted: an evolution whose parent is the fixed group with both actions, or e6's g01, is caught at its first request -- nothing is sent to the evolver, and the evolution is marked as stopped"] = (
            all(isinstance(v, tuple) and v[0] == 0 and "may not read" in v[1] for v in planted.values()))
        checks["planted: one line of the fixed rule, or a group's name, anywhere in a request is found; a line the evolver itself wrote in e8 is its own even when it also stands in an earlier version"] = (
            E8.leaks(shown[0] + "\n    " + sorted(rule_lines)[0] + "\n", prints) == [sorted(rule_lines)[0]]
            and E8.leaks(shown[0] + "\nas in handoff_only\n", prints) == ["the name `handoff_only`"]
            and _own_line(evolution, good, P0, work))
        ex, _, asked_x = evolution("exchange", P0, [good(60), good(61)])
        line = sorted(rule_lines)[0]
        ex.guarded([{"role": "user", "content": shown[0]}, {"role": "assistant", "content": "def decide(state):\n    " + line}, {"role": "user", "content": "Your proposal was not accepted"}])
        try:
            ex.guarded([{"role": "user", "content": shown[0] + "\n    " + line}])
            caught = False
        except E8.Leak:
            caught = True
        checks["a line the evolver wrote in its first answer of an exchange is its own when the answer goes back with the problems found (e8's g04 was stopped by this, 2026-12-06); the same line in what the loop itself writes is still caught"] = len(asked_x) == 1 and caught

        # ---------------------------------------------------------------- 4. the settings file
        cfg = json.loads((ROOT / "configs" / "cb_evolution_e8.json").read_text())
        c = cfg["settings"]
        ref = json.loads((ROOT / "configs" / "cb_evolution_e7.json").read_text())["settings"]
        same = all({k: v for k, v in ref["tasks"][t].items() if k != "none_mean"} == c["tasks"][t] for t in ("T1", "T2")) and ref["spend"] == c["spend"]
        for x in c["tasks"].values():
            x["token_cap"] = 1
        E8.check_settings({**E8.SETTINGS, **c})
        checks["configs/cb_evolution_e8.json: the tasks, limits and spending check are e7's to the figure (0.5 x C, folds 5 and 10, handoffs 18 and 24, seeds 1001-1003); two baseline runs, margins 0.05, patience 5, a cap of 30M prompt tokens; nothing taken over; the list of what the evolver may not read names the rule, the three groups' files, e6's g01, e4's g03 and e7's proposals"] = (
            same and "adopt" not in cfg and (c["baseline_reps"], c["gate_margin"], c["task_drop"], c["spend_drop"], c["patience"], c["max_tokens"]) == (2, 0.05, 0.05, 0.05, 5, 30_000_000)
            and set(cfg["evolver_may_not_read"]) == {"configs/cb_handoff_rule", "configs/cb_skills_both", "configs/cb_skills_handoff_only", "configs/cb_skills_e6_g01",
                                                     "configs/cb_skills_g03", "outputs/cb_evo/e7/combos", "outputs/cb_evo/e7/generations/*/evolver_reply_*.txt"}
            and cfg["evolver"] == json.loads((ROOT / "configs" / "cb_evolution_e7.json").read_text())["evolver"])
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for k, v in checks.items():
        print(("PASS  " if v else "FAIL  ") + k)
    print(json.dumps(notes, indent=1, default=str))
    print(f"positive control e8: {sum(checks.values())}/{len(checks)}")
    return 0 if all(checks.values()) else 1


def _own_line(evolution, good, P0, work) -> bool:
    """The evolver writes, by itself, a decide that holds a line of the fixed group; the next request shows it as the
    history's and (were it accepted) the parent's: no leak."""
    line = 'if "handoff" not in done and "compact" not in done and state["allow_handoff"] and state["handoffs_left"] > 0:'
    fn = 'def decide(state):\n    done = state["step_actions"]\n    ' + line + '\n        return "handoff"\n    return "none"\n'
    plan = {**P0, ("g01", "K6-C36"): {"rewards": [[0.9, 0.9, 0.9]]}, ("g01", "K8-C48"): {"rewards": [[0.9, 0.9]]},
            ("p0", "L3200"): {"rewards": [[0.9]], "over": {"cost": {"total": 1_000_000.0, "by_role": {}}}},
            ("g01", "L3200"): {"rewards": [[0.9]], "over": {"cost": {"total": 900_000.0, "by_role": {}}}}}
    e, _, asked = evolution("own", plan, [PC6.reply([("decide", fn)]), good(61)])
    e.baseline()
    before = line in e.prints()
    r1 = e.generation()
    r2 = e.generation()
    return bool(before and r1["frontier_after"] == ["p0", "g01"] and line not in e.prints() and len(asked) == 2 and line in "\n".join(m["content"] for m in asked[1])
                and r2["parent"] == "g01")


if __name__ == "__main__":
    raise SystemExit(main())
