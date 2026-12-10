#!/usr/bin/env python3
"""Positive control of the hard limits of a ContextBench run (docs/CONTEXTBENCH.md section 31). Spends nothing: a
scripted executor, stored summary replies, a scripted sub-agent.

    uv run python scripts/positive_control_constraints.py

What is shown: the cost limit is never exceeded, whoever spends (executor, summaries, sub-agents); when it is used up
no further operation is delivered and the run is graded on the context as it then is; an action the run does not
allow does not happen; the limits on the number of folds and of handoffs hold; the fixed handoff rule does what it
says; a run without any limit carries no trace of all this (its word-for-word identity is the golden replay of
scripts/positive_control_policy.py).
"""

from __future__ import annotations

import json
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
from survival import cb_evolve as EVO  # noqa: E402
from survival import cb_policy as POLICY  # noqa: E402
from survival import cb_run as RUN  # noqa: E402
from survival import cost as COST  # noqa: E402
from survival.lh.backends import Client, Ledger, Role  # noqa: E402
from survival.skills import load_skillset  # noqa: E402

U = COST.units
PRICES = COST.Prices({"scripted-exec": (U(3), U(15)), "scripted-sum": (U(1), U(5)), "fake-subagent": (U(0.5), U(2.5)), "fake-small": (U(0.25), U(1))},
                     sha256="control:constraints", unit="control units")
DEAR_SUMMARY = COST.Prices({"scripted-exec": (U(3), U(15)), "scripted-sum": (U(60), U(300)), "fake-subagent": (U(0.5), U(2.5)), "fake-small": (U(0.25), U(1))},
                           sha256="control:constraints-2", unit="control units")
MODELS = {"executor": "scripted-exec", "summary": "scripted-sum"}
SUB_ROLE = Role("subagent", "fake", "vllm", "fake-subagent", "tiktoken:o200k_base", {"temperature": 0.0, "top_p": 1.0}, 400)
FAMILY, LEVEL = "needle_retention", "K4-C24"
CARRIED = "[Carried over from the sender's context]"
MADE_UP = "made-up line that the material never held"


def main() -> int:
    require_sandbox("positive control: hard limits of a ContextBench run")
    CB.ensure()
    (ROOT / "outputs" / "sandbox").mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="pc-constraints-", dir=ROOT / "outputs" / "sandbox"))
    checks: dict[str, bool] = {}
    notes: dict[str, object] = {}
    seen_by_sub: list[list[dict]] = []
    try:
        mode = ["real"]                                  # what the scripted sub-agent answers with
        picked: list[list[str]] = []

        def sub_script(req):
            seen_by_sub.append(req["messages"])
            sent = req["messages"][1]["content"]
            body = [ln for ln in sent[sent.index(CARRIED):].split("\n")[1:] if ln.strip()]
            if mode[0] == "fake":
                return "FINAL ANSWER: " + MADE_UP + "\n" + MADE_UP + " (second)"
            if mode[0] == "long":                        # far longer than what a sub-agent's reply is granted
                return "FINAL ANSWER: " + "\n".join(body * 40)
            if mode[0] == "nothing":
                return "FINAL ANSWER: Nothing in this material has to be kept."
            short = [ln for ln in body if len(ln) < 400] or body
            a, b = short[0], short[-1]
            picked.append([a, b])
            return "FINAL ANSWER: " + b + "\n" + MADE_UP + "\n" + a      # out of order, with a line of its own

        def run(name: str, skills_dir: str | None, *, prices=PRICES, **cfg):
            n_sum = [0]

            def complete(msgs, **kw):
                n_sum[0] += 1
                return G.stored_reply(n_sum[0] - 1), len(json.dumps(msgs)), 50
            arm = "none" if skills_dir is None else "evolved"
            sub_client = None
            if cfg.get("handoff") and cfg.get("allow_handoff", True):
                (work / name).mkdir(parents=True, exist_ok=True)
                sub_client = Client(Ledger(work / name / "sub_ledger.jsonl"), roles={"subagent": SUB_ROLE}, transports={"subagent": sub_script},
                                    sleep=lambda s: None, prices=prices, sub_models={"cheap": {"model": "fake-small"}})
            r = RUN.run(FAMILY, LEVEL, G.SEED, arm=arm, round_id=name, cfg=RUN.RunConfig(tokens=30_000_000, **cfg), agent_model=G.Scripted,
                        complete=None if arm == "none" else complete, skills=None if skills_dir is None else load_skillset(ROOT / "configs" / skills_dir),
                        skills_id="" if arm == "none" else "x", out_root=work, models=MODELS, prices=prices, sub_client=sub_client)
            r["_summary_calls"] = n_sum[0]
            r["_sub_calls"] = 0 if sub_client is None else sum(1 for x in sub_client.ledger.rows() if x.get("event") == "call")
            return r

        graded = lambda r: r["graded_from"] == "snapshots" and r["grader_valid"] == 1.0 and isinstance(r["reward"], float)  # noqa: E731
        why = lambda r: sorted({d["why"] for d in r["constraints"]["refused"]})  # noqa: E731

        # ---- no limit: the reference runs
        free = run("free", "cb_skills_pi0", handoff=True)
        c0 = free["cost"]["total"]
        notes["reference (pi_0, no limit)"] = {"cost": c0, "ops": [free["ops_delivered"], free["ops_total"]], "compactions": free["counts"]["compactions"],
                                             "calls": free["counts"]["calls"], "ended": free["exit_status"]}
        checks["a run without any limit: nothing of the limits is in its record (constraints is empty), it ends with the stream, and the cost after each call is kept with the operations delivered by then"] = (
            free["constraints"] is None and free["exit_status"] == "StreamEnded" and free["ops_delivered"] == free["ops_total"] and free["counts"]["compactions"] >= 3
            and len(free["cost_trace"]) == free["counts"]["calls"] and abs(free["cost_trace"][-1][1] - c0) < 1e-6
            and all(a[1] <= b[1] and a[0] <= b[0] for a, b in zip(free["cost_trace"], free["cost_trace"][1:])))

        # ---- the cost limit
        half = run("half", "cb_skills_pi0", handoff=True, cost_limit=round(0.5 * c0))
        k = half["constraints"]
        notes["half the cost"] = {"limit": k["cost_limit"], "cost": half["cost"]["total"], "booked": k["budget_booked"], "ops": [half["ops_delivered"], half["ops_total"]],
                                  "undelivered": k["ops_undelivered"], "ended": half["exit_status"], "terminated_by": half["terminated_by"], "reward": half["reward"]}
        checks["cost limit at half of what the run costs: the cost of the run (executor and summaries, by the program's own counts) is never above the limit, what the budget booked is the cost of the record, and no call was longer than what was reserved for it"] = (
            half["cost"]["total"] <= k["cost_limit"] and abs(k["budget_booked"] - half["cost"]["total"]) < 1e-6 and half["cost"]["total"] > 0.8 * k["cost_limit"]
            and k["overruns"] == 0 and k["executor_overruns"] == 0 and all(x[1] <= k["cost_limit"] for x in half["cost_trace"]))
        checks["... when it is used up the run stops before the call it cannot pay: no further operation is delivered (the record says how many were delivered by then and how many were not), the stream is closed, and the run is graded from its snapshots like any other"] = (
            half["exit_status"] == "CostExhausted" and k["cost_exhausted"] and half["terminated_by"] == "max_steps"
            and 0 < half["ops_delivered"] < half["ops_total"] and k["ops_delivered_when_exhausted"] == half["ops_delivered"]
            and k["ops_undelivered"] == half["ops_total"] - half["ops_delivered"] and graded(half)
            and half["counts"]["calls"] < free["counts"]["calls"] and half["cost_trace"][-1][0] <= half["ops_delivered"])
        roomy = run("roomy", "cb_skills_pi0", handoff=True, cost_limit=round(1.2 * c0))
        checks["a cost limit the run does not reach changes nothing of what happens: the same operations, calls, compactions and score as without it (the readout says how much is used)"] = (
            roomy["exit_status"] == "StreamEnded" and not roomy["constraints"]["cost_exhausted"] and roomy["constraints"]["ops_undelivered"] == 0
            and (roomy["ops_delivered"], roomy["counts"]["calls"], roomy["counts"]["compactions"], roomy["reward"])
            == (free["ops_delivered"], free["counts"]["calls"], free["counts"]["compactions"], free["reward"]))
        bare = run("bare", None, cost_limit=round(0.3 * c0))
        kb = bare["constraints"]
        notes["no management, 0.3 of the cost"] = {"cost": bare["cost"]["total"], "limit": kb["cost_limit"], "ops": [bare["ops_delivered"], bare["ops_total"]],
                                                   "truncations": bare["counts"]["truncations"]}
        checks["the group without management under a cost limit: it only truncates (no summary call, no function), its cost stays under the limit and it stops the same way"] = (
            bare["exit_status"] == "CostExhausted" and bare["cost"]["total"] <= kb["cost_limit"] and bare["policy"] is None and bare["counts"]["compactions"] == 0
            and kb["ops_undelivered"] > 0 and graded(bare))
        dear = run("dear", "cb_skills_pi0", handoff=True, prices=DEAR_SUMMARY, cost_limit=round(1.0 * c0))
        kd = dear["constraints"]
        notes["a summary the limit does not hold"] = {"refused": kd["summaries_refused"], "compactions": dear["counts"]["compactions"], "truncations": kd["truncations"],
                                                      "cost": dear["cost"]["total"], "limit": kd["cost_limit"], "why": why(dear), "fell_back": dear["policy"]["fallbacks"]}
        checks["a summary call the cost limit does not hold is not made: no compaction happens, it is written down (not counted as a fall-back to pi_0), the oldest messages go instead, and the run goes on under the limit"] = (
            kd["summaries_refused"] >= 1 and dear["counts"]["compactions"] == 0 and dear["_summary_calls"] == 0 and kd["truncations"] >= 1
            and "the cost limit does not hold the summary call" in why(dear) and dear["policy"]["fallbacks"] == 0
            and dear["cost"]["total"] <= kd["cost_limit"] and dear["counts"]["rollbacks"] == 0 and graded(dear))

        # ---- the switches and the limits on the number of actions
        nofold = run("nofold", "cb_skills_pi0", handoff=True, allow_handoff=False, allow_fold=False)
        kn = nofold["constraints"]
        checks["folding not allowed: pi_0's decide asks for a compaction as always, none happens (no summary call, the program's own compaction included), each request is written down, the oldest messages go, and the stream is delivered to its end"] = (
            nofold["counts"]["compactions"] == 0 and nofold["_summary_calls"] == 0 and kn["folds"] == 0 and kn["max_folds"] == 0 and not kn["allow_fold"]
            and why(nofold) == ["folding is not allowed"] and len(kn["refused"]) >= 3 and kn["truncations"] >= 1
            and nofold["exit_status"] == "StreamEnded" and nofold["ops_delivered"] == nofold["ops_total"] and nofold["counts"]["rollbacks"] == 0)
        two = run("two", "cb_skills_pi0", handoff=True, allow_handoff=False, max_folds=2)
        kt = two["constraints"]
        checks["at most 2 folds: exactly 2 compactions happen, every later request is written down as 'no fold left', and the run goes on by dropping the oldest messages"] = (
            two["counts"]["compactions"] == 2 and kt["folds"] == 2 and kt["max_folds"] == 2 and why(two) == ["no fold left"]
            and kt["truncations"] >= 1 and two["exit_status"] == "StreamEnded" and free["counts"]["compactions"] > 2)
        # a decide that asks for a handoff at every step, whatever the state says: the program has to hold the line
        ask = 'def decide(state):\n    if "handoff" not in state["step_actions"]:\n        return "handoff"\n    return "none"\n'
        eager = work / "skills-eager"
        shutil.copytree(ROOT / "configs" / "cb_skills_handoff_only", eager)
        for doc, text in EVO.splice(load_skillset(eager).texts(), {"decide": ask}).items():
            (eager / doc / "SKILL.md").write_text(text, encoding="utf-8")
        hand = run("hand", str(eager), handoff=True, allow_fold=False, max_handoffs=3)
        kh = hand["constraints"]
        ho = hand["handoff"]
        notes["handoff only, at most 3"] = {"handoffs": ho["handoffs"], "failed": ho["handoffs_failed"], "sub_calls": hand["_sub_calls"], "refused": why(hand),
                                            "cost_by_role": {r: v["cost"] for r, v in hand["cost"]["by_role"].items()}, "fell_back": hand["policy"]["fallbacks"],
                                            "reasons": hand["policy"]["fallback_reasons"]}
        checks["at most 3 handoffs, folding not allowed: exactly 3 sub-agents run (one model call each), later requests are written down as 'no handoff left', no compaction happens, and the functions never fall back"] = (
            ho["handoffs"] == 3 and len(ho["subagents"]) == 3 and hand["_sub_calls"] == 3 and kh["handoffs"] == 3 and kh["max_handoffs"] == 3
            and "no handoff left" in why(hand) and hand["counts"]["compactions"] == 0 and hand["_summary_calls"] == 0 and hand["policy"]["fallbacks"] == 0
            and all(s["model"] == "fake-small" and s["steps"] == 1 and s["returned"] for s in ho["subagents"]) and ho["handoffs_failed"] == 0)
        nohand = run("nohand", str(eager), handoff=True, allow_handoff=False)
        polite = run("polite", "cb_skills_both", handoff=True, allow_handoff=False)
        kx = nohand["constraints"]
        checks["handing off not allowed: a decide that asks for it at every step starts no sub-agent (no model call, no directory of one) and every request is written down; the fixed group's own decide reads the switch, never asks, and its compactions go on as usual"] = (
            nohand["handoff"]["handoffs"] == 0 and nohand["handoff"]["subagents"] == [] and nohand["_sub_calls"] == 0 and not kx["allow_handoff"]
            and why(nohand) == ["handing off is not part of this run"] and len(kx["refused"]) >= 10
            and not list((work / "nohand").glob("*/subagent-*")) and nohand["cost"]["by_role"].get("subagent") is None
            and polite["handoff"]["handoffs"] == 0 and polite["constraints"]["refused"] == [] and polite["counts"]["compactions"] >= 1)

        # ---- the fixed handoff rule, and a sub-agent under the cost limit
        first = seen_by_sub[0]
        task = CB.instance(FAMILY, LEVEL, G.SEED).instruction()
        rule = (ROOT / "configs" / "cb_handoff_rule" / "handoff.py").read_text()
        sent = first[1]["content"]
        snaps = sorted((work / "hand" / hand["run"] / "agent" / "context_snapshots").glob("turn-*.json"))
        with_result = next((json.loads(p.read_text())["messages"] for p in snaps if POLICY.RESULT_MARK in p.read_text()), [])
        results = [m for m in with_result if str(m.get("content") or "").startswith(POLICY.RESULT_MARK)]
        carried = sent[sent.index("[Carried over from the sender's context]"):].split("\n", 1)[-1] if "[Carried over" in sent else "?"
        checks["the fixed rule: the sub-agent is given the rule's instruction, then the task description word for word, then the delivery as it was, and nothing else of the context; its result takes the delivery's place in the executor's context"] = (
            len(first) == 3 and first[2]["content"].startswith("[limit]") and sent.startswith("Another agent is working on the task described below")
            and sent.count(task) == 1 and "[Carried over from the sender's context]" in sent
            and sent.index(task) < sent.index("[Carried over from the sender's context]")
            and len(results) >= 1 and any(picked[0][0] + "\n" + picked[0][1] in str(m["content"]) for m in results)
            and not any(str(m.get("content") or "") == carried for m in with_result)        # the delivery itself is gone from the context
            and len(carried) > 2000)
        checks["the fixed rule's text: worded generally (it passes the rules of a summary instruction and the checks of a function an evolver sends), names no task, and the two groups that hand off carry the same handoff function"] = (
            POLICY.function_problems("handoff", rule, EVO.FORBIDDEN) == []
            and not any(w in rule.lower() for w in ("needle", "key line", "sudoku", "log", "kv", "marker", "chunk"))
            and POLICY.functions_of(load_skillset(ROOT / "configs" / "cb_skills_handoff_only"))["handoff"].strip() == rule.strip()
            and POLICY.functions_of(load_skillset(ROOT / "configs" / "cb_skills_both"))["handoff"].strip() == rule.strip()
            and POLICY.functions_of(load_skillset(ROOT / "configs" / "cb_skills_both"))["compact"]
            == POLICY.functions_of(load_skillset(ROOT / "configs" / "cb_skills_e6_g01"))["compact"])
        ch = hand["cost"]["total"]
        both = run("both", "cb_skills_both", handoff=True, max_handoffs=12, max_folds=3, cost_limit=round(0.6 * ch))
        kq = both["constraints"]
        sub_cost = (both["cost"]["by_role"].get("subagent") or {}).get("cost", 0)
        notes["both, 0.6 of the cost"] = {"limit": kq["cost_limit"], "cost": both["cost"]["total"], "booked": kq["budget_booked"], "subagents": sub_cost,
                                          "handoffs": both["handoff"]["handoffs"], "folds": kq["folds"], "ops": [both["ops_delivered"], both["ops_total"]],
                                          "ended": both["exit_status"]}
        checks["both allowed under a cost limit: executor, summaries and sub-agents all draw on the one limit (the sum of the three is the cost of the record and what the budget booked), it is never exceeded, and the run stops when it is used up"] = (
            sub_cost > 0 and both["handoff"]["handoffs"] >= 1 and both["cost"]["total"] <= kq["cost_limit"] and abs(kq["budget_booked"] - both["cost"]["total"]) < 1e-6
            and abs(sum(v["cost"] for v in both["cost"]["by_role"].values()) - both["cost"]["total"]) < 1e-6
            and both["exit_status"] == "CostExhausted" and kq["ops_undelivered"] > 0 and kq["folds"] <= 3 and both["handoff"]["handoffs"] <= 12 and graded(both))

        # ---- the instruction of tools.spawn is held to the wording rules
        bad_rule = rule.replace("Another agent is working", "Keep every line that starts with `KEY:`. Another agent is working")
        d = work / "skills-bad"
        shutil.copytree(ROOT / "configs" / "cb_skills_handoff_only", d)
        texts = load_skillset(d).texts()
        for doc, text in EVO.splice(texts, {"handoff": bad_rule}).items():
            (d / doc / "SKILL.md").write_text(text, encoding="utf-8")
        n_before = len(seen_by_sub)
        bad = RUN.run(FAMILY, LEVEL, G.SEED, arm="evolved", round_id="bad", cfg=RUN.RunConfig(tokens=30_000_000, handoff=True, allow_fold=False, max_handoffs=2),
                      agent_model=G.Scripted, complete=lambda msgs, **kw: (G.stored_reply(0), 10, 10), skills=load_skillset(d), skills_id="x", out_root=work,
                      models=MODELS, prices=PRICES,
                      sub_client=Client(Ledger(work / "bad-sub.jsonl"), roles={"subagent": SUB_ROLE}, transports={"subagent": sub_script}, sleep=lambda s: None,
                                        prices=PRICES, sub_models={"cheap": {"model": "fake-small"}}))
        notes["an instruction with a task term"] = bad["policy"]["fallback_reasons"]
        checks["tools.spawn's instruction is the function's own text and is held to the rules of a summary instruction: one that names a marker of a task is refused, no sub-agent starts, and the call falls back"] = (
            len(seen_by_sub) == n_before and bad["handoff"]["handoffs"] == 0 and bad["policy"]["fallback_reasons"].get("handoff: tool", 0) >= 1)

        # ---- 2026-12-04: the result is checked line by line; a handoff is counted only with a sub-agent; no fold in the handoff-only group
        every = lambda r: "\n".join(p.read_text() for p in sorted((work / r["round"] / r["run"] / "agent" / "context_snapshots").glob("turn-*.json")))  # noqa: E731
        hd = ho["handed"]
        notes["line check (the 3 handoffs above)"] = {"handed": hd, "scratch": ho["scratch_numbers"]}
        checks["the rule checks the result line by line: lines of the delivery are kept in the delivery's order, a line the sub-agent made up never enters the context, and the dropped lines are counted (by the function and, apart from it, by the program)"] = (
            MADE_UP not in every(hand) and len(hd) == 3 and all(h["changed"] and h["lines_not_in_carried"] == 1 and h["times_carried"] == 1
                                                                and h["placed_tokens"] < h["carried_tokens"] for h in hd)
            and ho["scratch_numbers"].get("dropped_lines") == sum(h["lines_not_in_carried"] for h in hd) == 3)
        mode[0] = "fake"
        fake = run("fake", "cb_skills_handoff_only", handoff=True, allow_fold=False, max_handoffs=4)
        hf = fake["handoff"]
        notes["a sub-agent that makes everything up"] = {"handoffs": hf["handoffs"], "failed": hf["handoffs_failed"], "handed": hf["handed"][:4], "scratch": hf["scratch_numbers"],
                                                         "compactions": fake["counts"]["compactions"], "summary_calls": fake["_summary_calls"], "truncations": fake["constraints"]["truncations"]}
        checks["a sub-agent whose lines are all its own: nothing of it enters the context, every such handoff is a failed one and leaves the context as it was, it still counts against the limit and its cost is charged, and no compaction follows"] = (
            MADE_UP not in every(fake) and hf["handoffs"] == 4 and hf["handoffs_failed"] == 4 and all(not h["changed"] and h["placed_tokens"] is None for h in hf["handed"])
            and hf["scratch_numbers"].get("nothing_usable") == 4 and fake["cost"]["by_role"]["subagent"]["cost"] > 0
            and fake["counts"]["compactions"] == 0 and fake["_summary_calls"] == 0 and fake["policy"]["fallbacks"] == 0 and graded(fake))
        mode[0] = "nothing"
        nothing = run("nothing", "cb_skills_handoff_only", handoff=True, allow_fold=False, max_handoffs=4)
        hn = nothing["handoff"]
        notes["a sub-agent that says nothing has to be kept"] = {"handoffs": hn["handoffs"], "failed": hn["handoffs_failed"], "handed": hn["handed"][:2]}
        checks["a sub-agent that answers with the line the instruction gives it for 'nothing to keep': the delivery is replaced by that one line, and the handoff is not a failed one"] = (
            hn["handoffs"] == 4 and hn["handoffs_failed"] == 0 and all(h["changed"] and h["placed_tokens"] < 40 for h in hn["handed"])
            and "Nothing in this material has to be kept." in every(nothing))
        mode[0] = "real"
        only = run("only", "cb_skills_handoff_only", handoff=True, allow_fold=False, max_handoffs=12)
        hq = only["handoff"]
        log = [json.loads(x) for x in (work / "only" / only["run"] / "policy" / "policy_log.jsonl").read_text().splitlines()] if (work / "only" / only["run"] / "policy" / "policy_log.jsonl").is_file() else []
        notes["only: debug"] = {"keys": sorted(only.keys()), "sub0": hq["subagents"][:1], "by_role": only["cost"]["by_role"], "fallbacks": only["policy"]["fallbacks"], "reasons": only["policy"]["fallback_reasons"],
                                "ended": only["exit_status"], "bad_compactions": bad["counts"]["compactions"], "log_events": sorted({str(x.get("event")) for x in log})[:20]}
        only["_first_handoff_call_spawned"] = None
        notes["handoff only, the fixed rule's own decide"] = {"handoffs": hq["handoffs"], "sub_calls": only["_sub_calls"], "failed": hq["handoffs_failed"],
                                                             "calls_of_handoff": only["policy"]["calls"].get("handoff"), "first": hq["handed"][:1],
                                                             "compactions": only["counts"]["compactions"], "summary_calls": only["_summary_calls"],
                                                             "truncations": only["constraints"]["truncations"], "sub_cost": only["cost"]["by_role"]["subagent"]["cost"],
                                                             "times_carried_max": max(h["times_carried"] for h in hq["handed"])}
        checks["a handoff is counted only when a sub-agent was started: the function is called more often than that (the first step of the run among them, when there is nothing to hand over), those calls count nothing and cost nothing, and the sub-agents' cost is that of the counted ones"] = (
            only["policy"]["calls"].get("handoff", 0) > hq["handoffs"] == only["_sub_calls"] == len(hq["handed"]) == len(hq["subagents"]) >= 3
            and hq["handoffs"] <= 12
            and abs(only["cost"]["by_role"]["subagent"]["cost"] - sum(s["cost"] for s in hq["subagents"])) < 1e-6)
        checks["the handoff-only group over a whole run: when the context is over the window the oldest messages are cut as in the group without management; no compaction and no summary call at any point, also after the handoffs are used up"] = (
            only["counts"]["compactions"] == 0 and only["_summary_calls"] == 0 and (only["cost"]["by_role"].get("summary") or {}).get("cost", 0) == 0
            and only["constraints"]["truncations"] >= 1 and only["policy"]["fallbacks"] == 0 and only["exit_status"] == "StreamEnded" and graded(only)
            and bad["counts"]["compactions"] == 0)
        # ---- 2026-12-04 (second): the fixed decide asks before every model call; the function decides; a failed delivery is not handed over again
        wide = run("wide", "cb_skills_handoff_only", handoff=True, allow_fold=False, max_handoffs=500)
        hw = wide["handoff"]
        asked = wide["policy"]["calls"].get("handoff", 0)
        notes["the fixed decide, handoffs never used up"] = {"model_calls": wide["counts"]["calls"], "calls_of_handoff": asked, "handoffs": hw["handoffs"],
                                                            "failed": hw["handoffs_failed"], "old_rule_handoffs": hq["handoffs"],
                                                            "times_carried_max": max(h["times_carried"] for h in hw["handed"]), "refused": why(wide)}
        checks["the fixed decide asks for a handoff before every model call while handoffs are left (the function is called once per model call); only the calls that find an answered delivery large enough start a sub-agent and are counted; no delivery is handed over twice"] = (
            asked == wide["counts"]["calls"] and 3 <= hw["handoffs"] == wide["_sub_calls"] < asked and hw["handoffs"] >= hq["handoffs"]
            and all(h["times_carried"] == 1 for h in hw["handed"]) and wide["constraints"]["refused"] == [] and wide["policy"]["fallbacks"] == 0
            and wide["counts"]["compactions"] == 0 and wide["_summary_calls"] == 0)
        checks["a delivery whose handoff failed is marked and not handed over again: with a sub-agent that makes everything up, every counted handoff is on another delivery"] = (
            all(h["times_carried"] == 1 for h in hf["handed"]) and len([k_ for k_ in hf["scratch_numbers"] if k_.startswith("failed_")]) == hf["handoffs_failed"] == 4)
        dec = {n: POLICY.functions_of(load_skillset(ROOT / "configs" / n))["decide"] for n in ("cb_skills_handoff_only", "cb_skills_both")}
        checks["neither fixed decide reads the growth of the context any more; the one of the group with both asks for the handoff before the compaction"] = (
            all("growth" not in d_ for d_ in dec.values()) and dec["cb_skills_both"].index('return "handoff"') < dec["cb_skills_both"].index('return "compact"'))
        # ---- 2026-12-05: a reply longer than what was reserved is booked in full; the reservation comes from the task's configuration
        T = run("tight-ref", "cb_skills_pi0", handoff=True, cost_limit=round(1.2 * c0), output_grant=1)["cost_trace"]    # the same run, far from its limit
        lim = round(T[1][1] - 1, 4)                      # the 2nd call's input and one token of reply fit; its real reply does not
        tight = run("tight", "cb_skills_pi0", handoff=True, cost_limit=lim, output_grant=1)
        kt2 = tight["constraints"]
        notes["a reply longer than reserved"] = {"limit": lim, "cost": tight["cost"]["total"], "booked": kt2["budget_booked"], "over": kt2["replies_over_reservation"],
                                                 "calls": tight["counts"]["calls"], "trace_tail": tight["cost_trace"][-2:], "free_trace": T[0:3], "ended": tight["exit_status"]}
        checks["a reply longer than what was reserved for it: its real cost is booked on the budget (booked = the cost of the record), the run stands above its limit by that one excess only -- before that call it was within the limit -- and the next call is refused: the run stops there, with the long replies counted"] = (
            tight["cost"]["total"] > lim and abs(tight["cost"]["total"] - T[1][1]) < 1e-6 and tight["cost_trace"][-2][1] <= lim
            and abs(kt2["budget_booked"] - tight["cost"]["total"]) < 1e-6 and tight["exit_status"] == "CostExhausted" and tight["counts"]["calls"] == 2
            and kt2["replies_over_reservation"] == kt2["executor_overruns"] == 2 and kt2["output_grant"] == 1 and graded(tight))
        checks["what is reserved for an executor reply is the task's figure in configs/contextbench.yaml, not a number in the code; a run whose replies stay within it counts none longer than reserved and is never above its limit"] = (
            k["output_grant"] == RUN.output_grant_of(FAMILY, LEVEL) == 512 and RUN.output_grant_of("log_triage", "L3200") == 1536
            and RUN.output_grant_of("log_triage", "L6400") == 2816 and RUN.RunConfig(tokens=1).output_grant == 0
            and k["replies_over_reservation"] == 0 and kq["replies_over_reservation"] == 0 and kq["subagent_replies_cut"] == 0)
        mode[0] = "long"
        wordy = run("wordy", "cb_skills_handoff_only", handoff=True, allow_fold=False, max_handoffs=3, cost_limit=round(1.5 * c0))
        mode[0] = "real"
        kw_ = wordy["constraints"]
        subs = wordy["handoff"]["subagents"]
        notes["a sub-agent with a very long reply"] = {"cut": kw_["subagent_replies_cut"], "handoffs": wordy["handoff"]["handoffs"], "cost": wordy["cost"]["total"],
                                                       "limit": kw_["cost_limit"], "sub_output_tokens": [x.get("output_tokens") for x in subs]}
        checks["a sub-agent cannot run over: its reply is cut at what was reserved for it (the cuts are counted in the record), and summaries and sub-agents are booked at their real cost on the same limit"] = (
            kw_["subagent_replies_cut"] >= 1 and len({x.get("output_tokens") for x in subs}) == 1 and wordy["cost"]["total"] <= kw_["cost_limit"]
            and half["constraints"]["overruns"] == 0 and abs(k["budget_booked"] - half["cost"]["total"]) < 1e-6)

        # ---- 2026-12-11: the diagnostic setting -- a handoff that starts no sub-agent may rewrite and is counted; off by default
        ns = work / "skills-nospawn"
        shutil.copytree(ROOT / "configs" / "cb_skills_handoff_only", ns)
        cut_fn = ("def handoff(messages, state, tools):\n    keep = [i for i, m in enumerate(messages) if i >= 2 and (m['pending'] or m['fixed'])]\n"
                  "    cut = keep[0] if keep else len(messages) - 1\n    if cut <= 3:\n        return messages\n"
                  "    first = messages[2]['content'].splitlines()[:1]\n"
                  "    return messages[:2] + [{'summary': True, 'content': '\\n'.join(first)}] + messages[cut:]\n")
        for doc, text in EVO.splice(load_skillset(ns).texts(), {"handoff": cut_fn}).items():
            (ns / doc / "SKILL.md").write_text(text, encoding="utf-8")
        strict = run("ns-strict", str(ns), handoff=True, allow_fold=False, max_handoffs=3)
        loose = run("ns-loose", str(ns), handoff=True, allow_fold=False, max_handoffs=3, rewrite_without_subagent=True)
        notes["rewrite without a sub-agent"] = {"strict": [strict["handoff"]["handoffs"], strict["policy"]["fallback_reasons"]],
                                                "diagnostic": [loose["handoff"]["handoffs"], loose["policy"]["fallback_reasons"], loose["_sub_calls"], loose["constraints"].get("rewrite_without_subagent")]}
        checks["a handoff that rewrites the context without a sub-agent: by default every such call falls back and none is counted; under the diagnostic setting (2026-12-11) the rewrite stands, it is counted as a handoff and held to the handoff limit, no sub-agent is started, and the run's record says the setting was on"] = (
            strict["handoff"]["handoffs"] == 0 and strict["policy"]["fallback_reasons"].get("handoff: no_spawn", 0) >= 1 and "rewrite_without_subagent" not in strict["constraints"]
            and 1 <= loose["handoff"]["handoffs"] <= 3 and not loose["policy"]["fallback_reasons"].get("handoff: no_spawn") and loose["_sub_calls"] == 0
            and loose["handoff"]["handoffs_failed"] == 0 and loose["constraints"].get("rewrite_without_subagent") is True and graded(loose))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for k_, v in checks.items():
        print(("PASS  " if v else "FAIL  ") + k_)
    print(json.dumps(notes, indent=1, default=str))
    print(f"positive control constraints: {sum(checks.values())}/{len(checks)}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
