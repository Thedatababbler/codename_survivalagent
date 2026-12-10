#!/usr/bin/env python3
"""Positive control of the e9 loop (src/survival/cb_e9.py). Spends nothing: made-up result records and a scripted
evolver, as the controls of e7 and e8 (which cover what the loops share).

    python scripts/positive_control_e9.py [--e7 <directory of e7's record>] [--e8 <directory of e8's record>]
"""

from __future__ import annotations

import argparse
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
import positive_control_e7 as PC7  # noqa: E402
from survival import cb_e8 as E8  # noqa: E402
from survival import cb_e9 as E9  # noqa: E402
from survival import cb_policy as POLICY  # noqa: E402
from survival.skills import load_skillset  # noqa: E402

PARENT = ROOT / "configs" / "cb_skills_e8_g02"
ALLOWED = [ROOT / "configs" / "cb_skills_pi0", ROOT / "configs" / "cb_policy_pi0"]
OLD = [ROOT / "configs" / x for x in ("cb_handoff_rule", "cb_skills_both", "cb_skills_handoff_only", "cb_skills_e6_g01", "cb_skills_g03")]
LIM = {"cost_limit": 100000, "max_folds": 5, "max_handoffs": 18, "token_cap": 600000, "expect_tokens": 400000}
TASKS = {"T1": {"family": "needle_retention", "level": "K6-C36", "seeds": [1001, 1002, 1003], "kind": "A", **LIM},
         "T2": {"family": "needle_retention", "level": "K8-C48", "seeds": [1001, 1002, 1003], "kind": "A", **LIM},
         "T4": {"family": "kv_store", "level": "R4000", "seeds": [1001, 1002], "kind": "B", **LIM},
         "T5": {"family": "sudoku_sketchpad", "level": "t100", "seeds": [1001, 1002], "kind": "C", **LIM}}
SET = {"tasks": TASKS, "spend": PC7.SPEND}
LEVELS = {x["level"]: t for t, x in TASKS.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e7", default=str(ROOT / "outputs" / "cb_evo" / "e7"))
    ap.add_argument("--e8", default=str(ROOT / "outputs" / "cb_evo" / "e8"))
    a = ap.parse_args()
    e7, e8 = Path(a.e7), Path(a.e8)
    old = [*OLD, *([e7 / "combos", *sorted((e7 / "generations").glob("*/evolver_reply_*.txt"))] if (e7 / "combos").is_dir() else [])]
    own = [PARENT, *([*sorted((e8 / "combos").glob("g*")), *sorted((e8 / "generations").glob("*/evolver_reply_*.txt"))] if (e8 / "combos").is_dir() else [])]
    work = Path(tempfile.mkdtemp(prefix="pc-e9-"))
    checks: dict[str, bool] = {}
    notes: dict[str, object] = {"e7's record": (e7 / "combos").is_dir(), "e8's record": (e8 / "combos").is_dir()}
    earlier = work / "e8-state.json"
    if (e8 / "state.json").is_file():
        shutil.copy(e8 / "state.json", earlier)
    else:
        earlier.write_text(json.dumps({"history": [{"generation": "g01", "parent": "p0", "changed": ["decide"], "analysis": "T1-I1-R1 stopped early.",
                                                    "functions": {"decide": "def decide(state):\n    return 'none'\n"}, "outcome": "accepted: on the frontier"}]}))
    try:
        def evolution(name: str, plan: dict, replies: list, settings: dict | None = None, **kw):
            """``plan``: {(combination, level): {"rewards": [[per seed] per call], "lose": {call number: [seeds]}, "why": str, "over": {...}}}."""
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
                lose = set(spec.get("lose", {}).get(nth, []))
                x = TASKS.get(LEVELS.get(level, ""), PC7.SPEND)
                return [PC6.result(family, level, seed, rw[x["seeds"].index(seed) % len(rw)], **{**(PC7.FREE if level == "L3200" else PC7.LIMITED), **spec.get("over", {})})
                        for seed in seeds if seed not in lose], spec.get("why", "")

            def complete(msgs, **k):
                asked.append(msgs)
                r = next(it)
                if isinstance(r, Exception):
                    raise r
                return r, 9000, 1500
            evo = E9.E9(work / name, forbidden=kw.pop("forbidden", old), allowed=ALLOWED, own=own, earlier=earlier, run_batch=run_batch, complete=complete,
                        parent_skills=PARENT, prices=PC6.PRICES, models=PC6.MODELS, limits=PC6.LIMITS, settings={**SET, **(settings or {})}, log=lambda t: None, **kw)
            return evo, batches, asked

        good = lambda n: PC6.reply([("decide", PC6.FN_DECIDE.format(n=n))])  # noqa: E731
        flat = lambda cid, v, n=2: {(cid, x["level"]): {"rewards": [[v] * 3] * n} for x in TASKS.values()}  # noqa: E731
        spend = {("p0", "L3200"): {"rewards": [[0.9]], "over": {"cost": {"total": 1_000_000.0, "by_role": {}}}},
                 ("g01", "L3200"): {"rewards": [[0.9]], "over": {"cost": {"total": 900_000.0, "by_role": {}}}}}

        # ---------------------------------------------------------------- 1. the baseline and the score
        P0 = {("p0", "K6-C36"): {"rewards": [[0.6, 0.6, 0.6]]}, ("p0", "K8-C48"): {"rewards": [[0.8, 0.8, 0.8]]},
              ("p0", "R4000"): {"rewards": [[0.2, 0.4]]}, ("p0", "t100"): {"rewards": [[0.5, 0.5]]}}
        evo, b, _ = evolution("base", P0, [])
        base = evo.baseline()
        want = sorted([("p0", x["family"], x["level"], tuple(x["seeds"])) for x in TASKS.values()] * 2)
        checks["baseline: the parent (e8's frontier) runs every one of the 10 instances twice, measured anew; nothing is taken over; the run of the spending check is not made yet"] = (
            sorted(x[:4] for x in b) == want and base["stopped"] == "" and not any(x[2] == "L3200" for x in b))
        checks["the score: per kind the mean over its instances, then the mean over the kinds -- the six instances of the two levels of one family are one kind (0.7), not two, and do not outweigh the kinds with two instances: (0.7 + 0.3 + 0.5) / 3 = 0.50, where the mean over the ten instances would be 0.58"] = (
            abs(base["score"] - 0.5) < 1e-9 and abs(base["kind_means"]["A"] - 0.7) < 1e-9 and abs(base["kind_means"]["B"] - 0.3) < 1e-9
            and abs(sum(r for x in [[0.6] * 3, [0.8] * 3, [0.2, 0.4], [0.5, 0.5]] for r in x) / 10 - 0.58) < 1e-9)
        refused = 0
        for bad in ({"tasks": {**TASKS, "T2": {**TASKS["T2"], "level": "K8-C60"}}}, {"tasks": {**TASKS, "T4": {**TASKS["T4"], "seeds": [4001, 1002]}}},
                    {"tasks": {**TASKS, "T5": {**TASKS["T5"], "seeds": [5001, 5002]}}}, {"tasks": {**TASKS, "T1": {**TASKS["T1"], "none_mean": 0.19}}},
                    {"tasks": {**TASKS, "T3": TASKS["T4"]}}, {"spend_baseline": True}, {"tasks": {**TASKS, "T4": {k: v for k, v in TASKS["T4"].items() if k != "kind"}}}):
            try:
                evolution(f"bad{refused}", {}, [], bad)
            except ValueError:
                refused += 1
        try:
            evolution("adopt", P0, [])[0].baseline({"K6-C36": [PC6.result("needle_retention", "K6-C36", 1001, 0.5, **PC7.LIMITED)]})
        except ValueError:
            refused += 1
        checks["refused before anything runs: the test level, a test seed (4001), a probe seed (5001), a result of a fixed group in the settings, a selection task named like the spending check, a baseline run of the spending check, a task without its kind, runs to take over"] = refused == 8

        # ---------------------------------------------------------------- 2. the gates
        def gates(name: str, cand: dict, settings: dict | None = None) -> dict:
            e, bb, _ = evolution(name, {**flat("p0", 0.5), **spend, **cand}, [good(60)], settings)
            e.baseline()
            r = e.generation()
            r["_batches"] = [(x[0], x[2]) for x in bb if x[0] != "p0" or x[2] == "L3200"]
            r["_state"] = e.state
            return r
        up = lambda v, n=2: flat("g01", v, n)  # noqa: E731
        r_pass, r_low = gates("g-pass", up(0.531)), gates("g-low", up(0.529))
        notes["margin"] = [r_pass["outcome"], r_low["outcome"]]
        checks["gate 1: every instance once; a score 0.031 above the parent's passes, 0.029 above does not (the margin is 0.03)"] = (
            r_pass["gate1"]["passed"] and len([x for x in r_pass["_batches"][:4]]) == 4 and not r_low["gate1"]["passed"] and "eliminated in gate 1" in r_low["outcome"]
            and len(r_low["_batches"]) == 4)
        r_kind = gates("g-kind", {**up(0.9), ("g01", "t100"): {"rewards": [[0.44, 0.44]] * 2}})
        r_edge = gates("g-edge", {**up(0.9), ("g01", "t100"): {"rewards": [[0.46, 0.46]] * 2}})
        checks["... and no kind may be more than 0.05 below the parent's: a candidate far ahead on two kinds and 0.06 behind on the third is eliminated; 0.04 behind passes"] = (
            not r_kind["gate1"]["passed"] and r_kind["gate1"]["kinds_below_parent"] == ["C"] and r_edge["gate1"]["passed"])
        r_g2 = gates("g-two", {**flat("g01", 0.5), ("g01", "K6-C36"): {"rewards": [[0.9, 0.9, 0.9], [0.1, 0.1, 0.1]]}, ("g01", "K8-C48"): {"rewards": [[0.9, 0.9, 0.9], [0.1, 0.1, 0.1]]}})
        checks["gate 2: every instance once more; the two runs together must still meet both conditions (a candidate ahead in the first round and behind in the second is not accepted, and does not reach the spending check)"] = (
            r_g2["gate1"]["passed"] and not r_g2["gate2"]["accepted"] and r_g2["outcome"] == "not accepted in gate 2" and not any(lv == "L3200" for _, lv in r_g2["_batches"])
            and r_pass["gate2"]["accepted"])
        seq = r_pass["_batches"]
        checks["an accepted candidate reaches the spending check: the parent's run of it is made then (once), then the candidate's; it becomes the parent"] = (
            seq.index(("p0", "L3200")) > 7 and seq[-1] == ("g01", "L3200") and seq.count(("p0", "L3200")) == 1 and r_pass["spending_check"]["passed"]
            and r_pass["frontier_after"] == ["p0", "g01"])
        r_cost = gates("g-cost", {**up(0.6), ("g01", "L3200"): {"rewards": [[0.9]], "over": {"cost": {"total": 1_100_000.0, "by_role": {}}}}})
        checks["... and a candidate whose run of the spending check costs more than the parent's is recorded and is no parent"] = (
            r_cost["gate2"]["accepted"] and not r_cost["spending_check"]["passed"] and r_cost["frontier_after"] == ["p0"])

        # ---------------------------------------------------------------- 3. patience, lost runs, an interrupted generation
        evo_p, _, _ = evolution("patience", flat("p0", 0.5), [good(60 + i) for i in range(6)])
        evo_p.baseline()
        res_p = evo_p.run()
        checks["five generations in a row that leave the frontier as it was stop the evolution"] = res_p["generations"] == 5 and "5 generations in a row" in res_p["stopped"]
        evo_l, bl, _ = evolution("lost", {**flat("p0", 0.5), **up(0.6), **spend, ("g01", "R4000"): {"rewards": [[0.6, 0.6]] * 3, "lose": {0: [1002]}}}, [good(60)])
        evo_l.baseline()
        used0 = evo_l.used_tokens()
        r_l = evo_l.generation()
        kv = [x[3] for x in bl if x[0] == "g01" and x[2] == "R4000"]
        checks["a run that ends without a result is made once more (that instance only); the start without a result is counted under the cap by the level's expected use; the evolution goes on"] = (
            kv[:2] == [(1001, 1002), (1002,)] and r_l["gate1"]["passed"] and len(evo_l.state["lost"]) == 1 and evo_l.state["stopped"] == ""
            and evo_l.used_tokens() - used0 == sum(r["prompt_tokens"] for rs in evo_l.state["combos"]["g01"]["runs"].values() for r in rs)
            + sum(r["prompt_tokens"] for rs in evo_l.state["combos"]["p0"]["runs"].values() for r in rs if r["level"] == "L3200") + evo_l.state["lost"][0]["tokens_counted"])
        long_k = {"constraints": {**PC7.LIMITED["constraints"], "replies_over_reservation": 2}}
        evo_o, _, _ = evolution("long", {**flat("p0", 0.5), **up(0.6), **spend, ("g01", "t100"): {"rewards": [[0.6, 0.6]] * 2, "over": long_k}}, [good(60)])
        evo_o.baseline()
        r_o = evo_o.generation()
        evo_a, ba, _ = evolution("above", {**flat("p0", 0.5), **up(0.6), **spend,
                                           ("g01", "t100"): {"rewards": [[0.6, 0.6]] * 2, "over": {**long_k, "cost": {"total": PC7.LIMITED["constraints"]["cost_limit"] + 1.0, "by_role": {}}}}}, [good(60)])
        evo_a.baseline()
        evo_a.generation()
        notes["long replies"] = {"counted": evo_o.state.get("long_replies"), "stopped": evo_o.state["stopped"], "above": evo_a.state["stopped"]}
        checks["user decision 2026-12-08: a reply longer than what was reserved stops nothing when the run's cost is within its limit -- it is counted per run and the candidate goes through both gates; a run whose real cost is above its cost limit stops the evolution after that round"] = (
            r_o["gate1"]["passed"] and r_o["gate2"]["accepted"] and evo_o.state["stopped"] == "" and len(evo_o.state["long_replies"]) == 4
            and all(x["replies"] == 2 and x["combination"] == "g01" for x in evo_o.state["long_replies"])
            and "above the cost limit" in evo_a.state["stopped"] and sum(1 for x in ba if x[0] == "g01") == 4)
        many_fb = {"policy": {"calls": {"decide": 40, "compact": 8, "remind": 2, "observe": 0, "handoff": 10}, "fallbacks": 20, "fallback_reasons": {"handoff: no_spawn": 20}}}
        evo_f, _, _ = evolution("fellback", {**flat("p0", 0.5), **up(0.6), **spend, ("g01", "t100"): {"rewards": [[0.6, 0.6]] * 2, "over": many_fb}}, [good(60)])
        evo_f.baseline()
        r_f = evo_f.generation()
        notes["fallback batches"] = evo_f.state.get("fallback_batches")
        checks["user decision 2026-12-10: a batch in which more than 20% of the function calls fell back to pi_0 stops nothing -- it is counted per batch (40 of 120 calls, twice) and the candidate goes through the gates as any other"] = (
            r_f["gate1"]["passed"] and r_f["gate2"]["accepted"] and evo_f.state["stopped"] == "" and len(evo_f.state["fallback_batches"]) == 2
            and all(x == {"combination": "g01", "task": LEVELS["t100"], "fell_back": 40, "function_calls": 120} for x in evo_f.state["fallback_batches"]))

        # ---- warnings of denied attempts, dropped proposals, the lengths (user decision 2026-12-10, second)
        den = {"event": "read_denied", "level": "WARNING", "role": "executor", "target": "/tmp", "command": "cat > /tmp/x"}
        outs = {}
        for nm, over in (("denied", {"warning": 1, "breach_events": [den]}), ("other", {"warning": 1, "breach_events": [{**den, "event": "read_outside"}]}),
                         ("unread", {"warning": 1}), ("crit", {"warning": 1, "critical": 1, "breach_events": [den, {**den, "level": "CRITICAL"}]}),
                         ("void", {"warning": 1, "void": True, "breach_events": [den]})):
            ev, _, _ = evolution("warn-" + nm, {**flat("p0", 0.5), **up(0.6), **spend, ("g01", "t100"): {"rewards": [[0.6, 0.6]] * 2, "over": over}}, [good(60)])
            ev.baseline()
            rr = ev.generation()
            outs[nm] = (ev.state["stopped"], ev.state.get("warnings") or [], rr.get("outcome"))
        notes["warnings"] = {k: (v[0], len(v[1])) for k, v in outs.items()}
        checks["user decision 2026-12-10: a run whose breach log holds only WARNINGs of attempts that were denied stops nothing -- it is recorded per run with the event and its target and the candidate goes through the gates; a WARNING of another kind, a log that cannot be read, a CRITICAL and a void run stop the evolution"] = (
            outs["denied"][0] == "" and len(outs["denied"][1]) == 4 and outs["denied"][2] == "accepted: on the frontier"
            and outs["denied"][1][0]["events"] == [{"event": "read_denied", "role": "executor", "target": "/tmp"}]
            and all("breach warnings" in outs[k][0] and not outs[k][1] for k in ("other", "unread", "crit")) and outs["void"][0] and not outs["void"][1])
        junk = "no blocks here"
        evo_d, _, _ = evolution("dropped", flat("p0", 0.5), [junk, junk, good(60), junk, junk, junk, junk, junk, junk, good(61)])
        evo_d.baseline()
        res_d = evo_d.run()
        notes["dropped"] = {"stopped": res_d["stopped"], "generations": res_d["generations"], "no_change": evo_d.state["no_change"]}
        checks["a generation whose proposal was dropped is not counted among those that left the frontier as it was (one dropped, one eliminated: the count is 1); three dropped in a row stop the evolution"] = (
            res_d["generations"] == 5 and "3 generations in a row were dropped" in res_d["stopped"] and evo_d.state["no_change"] == 1)
        from survival import policy_ast as AST
        note_d = evo_d.note_of("p0")
        checks["the evolver is told the largest length of a function's text (interface description, no advice in it) and the length of each of the parent's five functions (the note)"] = (
            f"at most {AST.MAX_CHARS} characters" in evo_d.interface and f"largest length of a function's text is {AST.MAX_CHARS}" in note_d
            and all(re.search(rf"{n}: \d+", note_d.split("### The length of the current functions")[1]) for n in E9.FUNCTIONS))

        # ---- user decision 2026-12-11: the spending check's allowance on cost; a recorded generation judged again
        costly = {("g01", "L3200"): {"rewards": [[0.9]], "over": {"cost": {"total": 1_040_000.0, "by_role": {}}}}}
        r_strict = gates("slack-0", {**up(0.6), **costly})
        r_slack = gates("slack-5", {**up(0.6), **costly}, {"spend_cost_slack": 0.05})
        r_far = gates("slack-far", {**up(0.6), ("g01", "L3200"): {"rewards": [[0.9]], "over": {"cost": {"total": 1_060_000.0, "by_role": {}}}}}, {"spend_cost_slack": 0.05})
        import cb_e9_rejudge as REJ
        bare = lambda r: json.loads(json.dumps({k: v for k, v in r.items() if not k.startswith("_")}))  # noqa: E731
        st_r = {"history": [bare(r_strict)], "frontier": ["p0"], "combos": {"g01": {}}}
        rec_r = REJ.rejudge(st_r, "g01", 0.05, "control")
        refused_r = 0
        for st_bad, slack_bad in (({"history": [bare(r_far)], "frontier": ["p0"], "combos": {"g01": {}}}, 0.05),
                                  ({"history": [bare(r_slack)], "frontier": ["p0", "g01"], "combos": {"g01": {}}}, 0.05)):
            try:
                REJ.rejudge(st_bad, "g01", slack_bad, "control")
            except SystemExit:
                refused_r += 1
        checks["user decision 2026-12-11: a candidate whose run of the spending check costs 4% more than the parent's does not pass without the allowance and passes with 5%; 6% more does not pass; a recorded generation is judged again without a run -- the earlier outcome stays in the record, the change is written to the state's interventions, and one that does not pass under the changed rule or was no such case is refused"] = (
            not r_strict["spending_check"]["passed"] and r_strict["frontier_after"] == ["p0"] and r_slack["spending_check"]["passed"] and r_slack["frontier_after"] == ["p0", "g01"]
            and not r_far["spending_check"]["passed"] and rec_r["outcome"] == "accepted: on the frontier" and "did not pass the spending check" in rec_r["outcome_before"]
            and st_r["frontier"] == ["p0", "g01"] and len(st_r["interventions"]) == 1 and rec_r["spending_check"]["passed_before"] is False and refused_r == 2)

        # ---- user decision 2026-12-11: the diagnostic group of the test (g08 whose handoff starts no sub-agent)
        import subprocess as SP
        G8, NS = ROOT / "configs" / "cb_skills_e9_g08", ROOT / "configs" / "cb_skills_e9_g08_nospawn"
        f8, fn = POLICY.functions_of(load_skillset(G8)), POLICY.functions_of(load_skillset(NS))
        differ = sorted(n for n in f8 if f8[n] != fn[n])
        lines8, linesn = f8["handoff"].splitlines(), fn["handoff"].splitlines()
        gone = [ln for ln in lines8 if ln not in linesn]
        came = [ln for ln in linesn if ln not in lines8]
        built = SP.run([sys.executable, str(ROOT / "scripts" / "cb_build_e9_nospawn.py"), "--check"], capture_output=True, text=True).returncode == 0
        notes["g08 without the sub-agent"] = {"functions that differ": differ, "lines gone": gone, "lines new": came}
        checks["the diagnostic group is g08 with one change: only `handoff` differs, the lines gone are the call of tools.spawn, the checks on its result and the result's place in the new context (6 lines), the new lines hold no call of a tool that g08 does not make (2 lines); the directory is what its script builds; `tools.spawn` is not called"] = (
            differ == ["handoff"] and len(gone) == 6 and len(came) == 2 and "tools.spawn" not in fn["handoff"] and "tools.spawn" in f8["handoff"] and built
            and all("tools." not in ln for ln in came))

        # ---- the trial run of a rewritten handoff on a made-up context (user decision 2026-12-10)
        from survival import cb_trial as TRIAL
        from survival import interface_doc as DOC
        from orchestra.sandbox.guard import require_sandbox

        require_sandbox("positive control e9: trial runs")
        par = POLICY.functions_of(load_skillset(PARENT))
        direct = ("def handoff(messages, state, tools):\n    if len(messages) < 6:\n        return messages\n"
                  "    keep = messages[2]['content'].splitlines()[:2]\n"
                  "    return messages[:2] + [{'summary': True, 'content': '\\n'.join(keep)}] + messages[4:]\n")
        primed = ("def handoff(messages, state, tools):\n    if not state['scratch'].get('ready') or len(messages) < 6:\n        return messages\n"
                  "    keep = messages[2]['content'].splitlines()[:2]\n"
                  "    return messages[:2] + [{'summary': True, 'content': '\\n'.join(keep)}] + messages[4:]\n")
        primer = "def compact(messages, state, tools):\n    state['scratch']['ready'] = 1\n    return messages\n"
        tw = ROOT / "outputs" / "cb_trial"
        t_par = TRIAL.run(par, ["handoff"], [], work=tw)
        t_direct = TRIAL.run({**par, "handoff": direct}, ["handoff"], [], work=tw)
        t_primed = TRIAL.run({**par, "handoff": primed, "compact": primer}, ["handoff"], [], work=tw)
        t_unprimed = TRIAL.run({**par, "handoff": primed}, ["handoff"], [], work=tw)
        notes["trial on a made-up context"] = {"parent": t_par, "direct": t_direct, "primed": t_primed, "unprimed": t_unprimed}
        checks["trial run, no recorded call of handoff: a rewritten handoff is called on a made-up context after the candidate's own compact (one scratch); one that returns another context without having called tools.spawn is sent back to the evolver -- also when it acts only on what compact left in scratch; the parent's handoff passes, and so does one whose condition nothing sets"] = (
            t_par == [] and t_unprimed == [] and len(t_direct) == 1 and len(t_primed) == 1
            and all(x.startswith("handoff: failed a trial run on a made-up context") and "no_spawn" in x for x in t_direct + t_primed))
        doc = DOC.text("stream", prices={}, models=PC6.MODELS, limits=PC6.LIMITS)
        checks["the interface description states the rule on a handoff's rewrite (only in a call that has called tools.spawn; without it the whole call falls back; a rewrite from pieces of the original text without a sub-agent is a compact) and holds no advice"] = (
            "only in a call that has called `tools.spawn`" in " ".join(doc.split()) and "uses no sub-agent is a `compact`" in " ".join(doc.split()) and DOC.advice_problems(doc) == [])
        plan_i = {**flat("p0", 0.5), **up(0.6), **spend, ("g01", "t100"): {"rewards": [[0.6, 0.6]] * 4, "lose": {0: [1001], 1: [1001]}}}
        evo_i, bi, asked_i = evolution("interrupted", plan_i, [good(60), good(61)])
        evo_i.baseline()
        r_i = evo_i.generation()
        stopped_i, n_asked, pending = evo_i.state["stopped"], len(asked_i), bool(evo_i.state.get("pending"))
        n_before = len(bi)
        evo_j = E9.E9(work / "interrupted", forbidden=old, allowed=ALLOWED, own=own, earlier=earlier, run_batch=evo_i.run_batch, complete=evo_i.asked, parent_skills=PARENT,
                      prices=PC6.PRICES, models=PC6.MODELS, limits=PC6.LIMITS, settings=SET, log=lambda t: None, resume="the model service failed for a moment")
        res_j = evo_j.run(max_generations=1)
        after = [(x[0], x[2], x[3]) for x in bi[n_before:]]
        notes["interrupted"] = {"stopped": stopped_i, "after": after[:3], "resumed": evo_j.state["resumed"], "history": [h["outcome"] for h in evo_j.state["history"]]}
        checks["a run lost twice stops the evolution inside the generation; taken up again (--resume, the reason recorded) the generation goes on where it stopped: only the missing run is made, the runs it had are kept, the evolver is not asked again, and the generation is judged as any other"] = (
            "no result" in stopped_i and pending and "stopped" in r_i and after[0] == ("g01", "t100", (1001,)) and len(asked_i) == n_asked == 1
            and len(evo_j.state["history"]) == 1 and evo_j.state["history"][0]["gate2"]["accepted"] and evo_j.state["frontier"] == ["p0", "g01"]
            and not evo_j.state.get("pending") and len(evo_j.state["lost"]) == 2 and evo_j.state["resumed"][0]["why"].startswith("the model service")
            and all(len(v) == 2 for k, v in evo_j.state["combos"]["g01"]["runs"].items() if not k.startswith("L3200")) and res_j["stopped"] == "")

        # ---------------------------------------------------------------- 4. the evolver: replies on disk, what it reads, what it may not
        evo_r, _, asked_r = evolution("replies", flat("p0", 0.5), ["this is not a proposal", RuntimeError("the service failed")])
        evo_r.baseline()
        try:
            evo_r.generation()
            crashed = False
        except RuntimeError:
            crashed = True
        g1 = work / "replies" / "generations" / "g01"
        checks["every reply of the evolver is on disk the moment it arrives: when the exchange breaks at the second request, the first reply is there as it came"] = (
            crashed and (g1 / "evolver_reply_1.txt").read_text() == "this is not a proposal" and not (g1 / "evolver_reply_2.txt").exists()
            and len((g1 / "evolver_calls.jsonl").read_text().splitlines()) == 1)
        evo_s, _, asked_s = evolution("shown", {**flat("p0", 0.5), **up(0.6), **spend}, [good(60), good(61)])
        evo_s.baseline()
        evo_s.generation()
        evo_s.generation()
        shown = ["\n".join(m["content"] for m in msgs) for msgs in asked_s]
        hist = json.loads(earlier.read_text())["history"]
        prints = evo_s.prints()
        checks["the evolver reads all of the evolution before this one: every proposal of e8 with its reasons, its functions and what became of it stands in every request; the judging names the kinds and the margins of e9"] = (
            len(shown) == 2 and all(all(h["analysis"][:60] in t for h in hist) and "The evolution before this one" in t for t in shown)
            and all(str(h.get("functions", {}).get(n, ""))[:40].splitlines()[0] in shown[0] for h in hist for n in h.get("functions", {}))
            and "of 3 kinds" in shown[0] and "more than 0.03" in shown[0] and "T1 and T2 (sizes of one kind of task)" in shown[0] and "T5 (a kind of its own)" in shown[0])
        words = sorted({w for w in ("K6-C36", "K8-C48", "R4000", "t100", "L3200", "needle", "kv_store", "sudoku", "log_triage", "1001", "none_mean", "0.146", "0.526", "0.625", "0.660", "0.761") if w in shown[-1]})   # 0.194 is left out: also a score of e8's own first parent
        notes["words found"] = words
        checks["no request holds a line of what the evolver may not read (the fixed rule, the fixed groups, e6, e7, e4), a group's name, a task name, a level, a seed or a figure of a fixed group; e8's own lines are not counted against it"] = (
            all(E8.leaks(t, prints) == [] for t in shown) and words == [] and len(prints) > 100
            and not (prints & E8.fingerprints(own, [])))
        rule_line = sorted(E8.lines_of((ROOT / "configs" / "cb_handoff_rule" / "handoff.py").read_text()) - E8.fingerprints(ALLOWED, []))[0]
        planted = {}
        for name, parent in (("both", ROOT / "configs" / "cb_skills_both"), ("g01", ROOT / "configs" / "cb_skills_e6_g01")):
            e, _, asked_p = evolution("leak-" + name, flat("p0", 0.5), [good(60)])
            shutil.rmtree(e.skills_dir("p0"))
            shutil.copytree(parent, e.skills_dir("p0"))
            e.baseline()
            try:
                e.generation()
                planted[name] = "sent"
            except E8.Leak:
                planted[name] = (len(asked_p), e.state["stopped"])
        notes["planted"] = planted
        checks["planted: a parent that is the fixed group with both actions, or e6's best, is caught at the first request (nothing is sent, the evolution is marked as stopped); so is one line of the fixed rule anywhere in a request"] = (
            all(isinstance(v, tuple) and v[0] == 0 and "may not read" in v[1] for v in planted.values())
            and E8.leaks(shown[0] + "\n    " + rule_line + "\n", prints) == [rule_line])

        # ---------------------------------------------------------------- 5. the settings file
        f = ROOT / "configs" / "cb_evolution_e9.json"
        if f.is_file():
            cfg = json.loads(f.read_text())
            c = cfg["settings"]
            for x in c["tasks"].values():
                x["token_cap"] = 1
            E9.check_settings({**E9.SETTINGS, **c})
            n_items = sum(len(x["seeds"]) for x in c["tasks"].values())
            e8cfg = json.loads((ROOT / "configs" / "cb_evolution_e8.json").read_text())
            ref_cap = json.loads((ROOT / "configs" / "cb_sets_e9_reference.json").read_text())["max_tokens"]   # the reference lines count under the step's cap
            needle = all({k: v for k, v in c["tasks"][t].items() if k not in ("kind", "token_cap")} == {k: v for k, v in e8cfg["settings"]["tasks"][t].items()} for t in ("T1", "T2"))
            checks["configs/cb_evolution_e9.json: 10 instances; the two needle levels are e8's to the figure and one kind; margins 0.03 and 0.05, two baseline runs, patience 5, a cap of 120M prompt tokens together with the reference lines' set; the spending check is e8's; what the evolver may not read is e8's list; nothing taken over"] = (
                n_items == 10 and needle and c["tasks"]["T1"]["kind"] == c["tasks"]["T2"]["kind"] and c["spend"] == e8cfg["settings"]["spend"]
                and (c["baseline_reps"], c["gate_margin"], c["task_drop"], c["spend_drop"], c["patience"], c["max_tokens"] + ref_cap) == (2, 0.03, 0.05, 0.05, 5, 120_000_000)
                and cfg["evolver_may_not_read"] == e8cfg["evolver_may_not_read"] and "adopt" not in cfg and cfg["evolver"] == e8cfg["evolver"])
        else:
            notes["settings file"] = "configs/cb_evolution_e9.json is not written yet"
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for k, v in checks.items():
        print(("PASS  " if v else "FAIL  ") + k)
    print(json.dumps(notes, indent=1, default=str))
    print(f"positive control e9: {sum(checks.values())}/{len(checks)}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
