#!/usr/bin/env python3
"""Positive control of cost accounting, the sub-agent's rules and the unified interface (docs/survival_local_handoff.md
section 7.4). Spends nothing: scripted models only.

    uv run python scripts/positive_control_cost.py

A. the local stack: prices, hard limits in cost, unit prices = token accounting, the sub-agent's five endings, the
   step cost of the state and of the readout against the ledger, remind, the human-prior slot;
B. ContextBench on the same interface: a handoff with a sub-agent, handoff switched off, observe, the cost record,
   the readout;
C. the evolver: the interface description holds no advice, its input holds nothing of an instance, its key reaches
   no agent process.

The golden replay (handoff off, do-nothing functions: byte for byte what it was) is part 3 of
``scripts/positive_control_policy.py``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from orchestra.sandbox import breach  # noqa: E402
from orchestra.sandbox.guard import require_sandbox  # noqa: E402
from survival import cb as CB  # noqa: E402
from survival import cb_evolve as EVO  # noqa: E402
from survival import cb_policy as POLICY  # noqa: E402
from survival import cb_run as RUN  # noqa: E402
from survival import cost as COST  # noqa: E402
from survival import interface_doc as DOC  # noqa: E402
from survival.lh import bcp as BCP  # noqa: E402
from survival.lh import fake as FAKE  # noqa: E402
from survival.lh import policy as POL  # noqa: E402
from survival.lh import session as LHS  # noqa: E402
from survival.lh.backends import Client, Ledger, Role, evolver_complete  # noqa: E402
from survival.lh.budget import BatchBudget  # noqa: E402
from survival.lh.session import Arm, Limits, Session  # noqa: E402
from survival.lh.toolenv import ToolEnv  # noqa: E402
from survival.skills import load_skillset  # noqa: E402

TOKENIZER = "tiktoken:o200k_base"
NAMES = ("executor", "subagent", "summary", "judge")
ROLES = {n: Role(n, "fake", "vllm", "fake-" + n, TOKENIZER, {"temperature": 0.0, "top_p": 1.0}, 400) for n in NAMES}
MODELS = ["fake-" + n for n in NAMES] + ["fake-small"]
SMALL = dict(window=1500, task_budget=40000, snippet_chars=300, part_chars=1500, observe_max_tokens=500, result_max_tokens=300,
             sub_max_window=4000)
ARMS = ROOT / "configs" / "lh_arms"
POLICIES = ROOT / "configs" / "lh_policies"
U = COST.units


def table(**rows) -> COST.Prices:
    """A price list for the scripted models: {"executor": (in, out), ...}; the others at 1."""
    t = {m: (U(1), U(1)) for m in MODELS}
    for k, (a, b) in rows.items():
        t["fake-" + k] = (U(a), U(b))
    return COST.Prices(t, sha256="control:" + json.dumps(rows, sort_keys=True), unit="control units")


ONE = table()
MIXED = table(executor=(3, 15), summary=(1, 5), subagent=(0.5, 2.5), small=(0.25, 1))


def main() -> int:
    require_sandbox("positive control cost")
    work = Path(tempfile.mkdtemp(prefix="pc-cost-", dir=ROOT / "outputs" / "sandbox"))
    checks: dict[str, bool] = {}
    notes: dict[str, object] = {}
    ds = BCP.Dataset(work / "sealed", work / "corpus")
    n_run = [0]

    def arm(name: str, **over) -> Arm:
        a = Arm.load(ARMS / f"{name}.yaml")
        for k, v in over.items():
            setattr(a, k, v)
        return a

    def sources(name: str, **fns: str) -> dict[str, str]:
        return {**POL.load_dir(POLICIES / name), **fns}

    def session(ids, a, *, prices=ONE, over=None, replace=None, src=None, batch=None, run=True, sub_models=None):
        n_run[0] += 1
        out = work / "runs" / f"s{n_run[0]:03d}"
        client = Client(Ledger(out / "ledger.jsonl"), roles=ROLES, transports=FAKE.transports(None, replace), sleep=lambda s: None,
                        prices=prices, sub_models=sub_models or {})
        s = Session(BCP.question_texts(ds, ids), arm=a, lim=Limits.load(len(ids), **{**SMALL, **(over or {})}), client=client, out=out,
                    index=ds.index, batch=batch, policy_sources=src)
        return s, client, (s.run() if run else None)

    def calls(c: Client) -> list[dict]:
        return [x for x in c.ledger.rows() if x["event"] == "call"]

    try:
        import subprocess
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "bcp_prepare.py"), "--fixture", "--sealed", str(ds.sealed),
                            "--corpus-out", str(ds.corpus), "--chains", "evolve:3"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-400:]
        ev = BCP.split_ids(ds, "evolve")
        two_hop = [q for q in ev if "twinned" in BCP.question_texts(ds, [q])[0]["text"]]

        # ================================================================== A. the local stack
        # ---------------------------------------------------------------- A1. the same tokens, other prices
        big = {"task_budget": 10_000_000, "safety_cap": 100_000_000}
        _, c1, r1 = session(two_hop[:1], arm("both_fixed"), prices=ONE, over=big)
        _, c2, r2 = session(two_hop[:1], arm("both_fixed"), prices=MIXED, over=big)
        tok = lambda c: [(x["role"], x["model"], x["input_tokens"], x["output_tokens"]) for x in calls(c)]  # noqa: E731
        from survival.lh.budget import Budget
        pc = Client(Ledger(work / "pair.jsonl"), roles=ROLES, transports={n: (lambda req: "alpha beta gamma delta " * 30) for n in NAMES}, sleep=lambda s: None, prices=MIXED, sub_models={})
        msgs = [{"role": "system", "content": "s " * 50}, {"role": "user", "content": "lorem ipsum " * 400}]
        pair = {n: pc.call(n, msgs, Budget("free", None)) for n in ("executor", "subagent", "summary")}
        prow = {x["role"]: x for x in pc.ledger.rows()}
        same_tokens = len({(v[1], v[2]) for v in pair.values()}) == 1 and all(
            prow[n]["cost_units"] == pair[n][1] * MIXED.of("fake-" + n)[0] + pair[n][2] * MIXED.of("fake-" + n)[1] for n in pair) and len({prow[n]["cost_units"] for n in pair}) == 3
        notes["one request, three models"] = {n: {"input": pair[n][1], "output": pair[n][2], "cost": prow[n]["cost"]} for n in pair}
        by_price = all(x["cost_units"] == x["input_tokens"] * U(x["price_input"]) + x["output_tokens"] * U(x["price_output"])
                       and (U(x["price_input"]), U(x["price_output"])) == MIXED.of(x["model"]) for x in calls(c2))
        want_model = {}
        for x in calls(c2):
            want_model[x["model"]] = want_model.get(x["model"], 0) + MIXED.cost(x["model"], x["input_tokens"], x["output_tokens"])
        notes["same tokens, two price lists"] = {"calls": len(calls(c1)), "tokens": r1["tokens"]["session"], "cost at 1": r1["cost"]["session"],
                                                 "cost at the mixed list": r2["cost"]["session"], "by model": r2["cost"]["by_model"],
                                                 "tokens by model": r2["tokens"]["by_model"]}
        checks["prices: one request with the same input and the same reply, sent to three models, is counted as the same tokens and charged three different costs, each input x that model's input price + output x its output price"] = same_tokens
        checks["... and in a whole session with executor, summaries and a sub-agent every call is charged by its own model's prices"] = (
            len(tok(c2)) > 10 and by_price and r2["cost"]["session"] != r2["tokens"]["session"] and {r for r, *_ in tok(c2)} == {"executor", "summary", "subagent"})
        checks["ledger: cost and raw tokens side by side, by role and by model; their sums are the session's; the price list's hash is in the result"] = (
            r2["cost"]["by_model"] == {m: COST.shown(v) for m, v in want_model.items()}
            and COST.units(r2["cost"]["session"]) == sum(want_model.values()) == c2.ledger.total()
            and sum(r2["tokens"]["by_role"].values()) == sum(r2["tokens"]["by_model"].values()) == r2["tokens"]["session"] == c2.ledger.tokens()
            and r2["prices"]["sha256"] == MIXED.sha256 and set(r2["cost"]["by_role"]) == set(r2["tokens"]["by_role"]))

        # ---------------------------------------------------------------- A2. hard limits in cost
        ok_limit, ok_grant, ok_sub, n_calls, ended = True, True, True, 0, 0
        for budget in (2500, 6000, 15000, 40000, 120000):
            for name in ("none", "fold_only", "handoff_only", "both_fixed"):
                s, c, r = session(two_hop[:1], arm(name), prices=MIXED, over={"task_budget": budget})
                lim_u, run_u = U(budget), 0
                for x in c.ledger.rows():
                    if x["event"] == "call":
                        n_calls += 1
                        ok_grant &= run_u + x["input_tokens"] * U(x["price_input"]) + x["granted_output"] * U(x["price_output"]) <= lim_u
                    run_u += int(x.get("cost_units", 0))
                ok_limit &= run_u == c.ledger.total() == U(r["cost"]["session"]) <= lim_u
                ok_sub &= all(U(x["cost"]) <= U(x["budget"]) for x in r["subagents"])
                ended += r["end"] == "budget"
        notes["hard limits in cost"] = {"sessions": 20, "calls": n_calls, "ended on the budget": ended}
        checks["hard limits in cost: over 20 sessions under a mixed price list (budgets from 2500 to 120000 units) no session and no sub-agent is above its limit, and before every call the cost of its input plus the output it was granted fitted what was left"] = (
            ok_limit and ok_grant and ok_sub and n_calls > 100 and ended >= 4)
        bb = BatchBudget(work / "batch.json", U(30000))
        used = []
        for q in ev[:6]:
            _, c, r = session([q], arm("fold_only"), prices=MIXED, batch=bb)
            used.append(r["cost"]["session"])
        notes["batch cap in cost"] = {"limit": 30000, "used": COST.shown(bb.record()["used"]), "per session": used}
        checks["batch cap in cost: six sessions against one cap together cost no more than it, and the later ones end on it"] = (
            U(sum(used)) == bb.record()["used"] <= U(30000) and used[-1] < used[0])

        # ---------------------------------------------------------------- A3. every price the same: token accounting
        unit_ok = True
        for name in ("none", "fold_only", "handoff_only", "both_fixed"):
            for budget in (4000, 40000):
                _, ca, ra = session(two_hop[:1], arm(name), prices=ONE, over={"task_budget": budget})
                unit_ok &= all(x["cost_units"] == U(x["input_tokens"] + x["output_tokens"]) and x["cost"] == x["input_tokens"] + x["output_tokens"] for x in calls(ca))
                unit_ok &= ra["cost"]["session"] == ra["tokens"]["session"] and ra["cost"]["by_role"] == ra["tokens"]["by_role"] \
                    and all(q["cost"] == q["tokens"] and q["cumulative_cost"] == q["cumulative_tokens"] for q in ra["questions"]) \
                    and all(x["cost"] == x["tokens"] for x in ra["subagents"]) and ra["cost"]["limit"] == budget
                # the reservation of a call is input + granted output, in tokens
                run_t = 0
                for x in ca.ledger.rows():
                    if x["event"] == "call":
                        unit_ok &= run_t + x["input_tokens"] + x["granted_output"] <= budget
                    run_t += int(x.get("input_tokens", 0)) + int(x.get("output_tokens", 0))
        import random
        seqs = []
        for price in (1, 2.5):
            pr = COST.Prices({m: (U(price), U(price)) for m in MODELS}, sha256=f"control:{price}")
            rng, got = random.Random(7), []
            sizes = iter([rng.randint(5, 120) for _ in range(400)])
            cl = Client(Ledger(work / f"scale-{price}.jsonl"), roles=ROLES, transports={"executor": lambda req: "word " * next(sizes)}, sleep=lambda s: None, prices=pr, sub_models={})
            top = Budget("top", U(9000 * price))
            sub = Budget("sub", U(4000 * price), top)
            for i in range(150):
                b_ = sub if i % 3 else top
                try:
                    _, n_in, n_out = cl.call("executor", [{"role": "user", "content": "x " * rng.randint(10, 300)}], b_, max_output=rng.randint(20, 200), min_output=16)
                    got.append((i, n_in, n_out))
                except Exception as e:  # noqa: BLE001
                    got.append((i, type(e).__name__))
            seqs.append((got, COST.shown(top.used) / price, COST.shown(sub.used) / price, [x["granted_output"] for x in calls(cl)]))
        scale_ok = seqs[0] == seqs[1] and any(len(x) == 2 for x in seqs[0][0]) and sum(1 for x in seqs[0][0] if len(x) == 3) > 20
        notes["scaled prices"] = {"calls made": sum(1 for x in seqs[0][0] if len(x) == 3), "calls refused": sum(1 for x in seqs[0][0] if len(x) == 2)}
        checks["every price 1: a cost is a token count everywhere (each call, each question, each sub-agent, the session, the limit), and what is reserved before a call is its input plus its granted output in tokens"] = unit_ok
        checks["every price the same (2.5) with the budgets scaled alike: over 150 requests against two nested budgets the same calls are made and the same are refused, with the same granted output, as at price 1 (in a whole session the readout shows the cost of a step, so the contexts themselves differ by that number)"] = scale_ok

        # ---------------------------------------------------------------- A4. the sub-agent's endings
        def spawn_case(script, *, budget=20000, max_steps=6, window=0, model="", prices=MIXED, sub_models=None):
            """One sub-agent of a live session; ``script(request) -> reply``. Returns (result text, record, session, client)."""
            s, c, _ = session(two_hop[:1], arm("handoff_only"), prices=prices, run=False, sub_models=sub_models, over={"task_budget": 200000})
            s._deliver()
            c._transports["subagent"] = script
            s.lim.shell = True
            before = s.budget.used
            try:
                text = s._spawn("Find the code word.", "", budget, max_steps, window, model)
            finally:
                s.lim.shell = False
            rec = s.subs[-1]
            ok = s.budget.used - before == U(rec["cost"]) == c.ledger.total() and s.budget.used > 0
            s.close()
            return text, rec, s, c, ok

        last = lambda req: str(req["messages"][-1]["content"])  # noqa: E731
        fill = "```bash\npython3 -c \"print('lorem ipsum dolor ' * 400)\"\n```"

        def obeys(req):                                  # works on, and gives its conclusion when the program asks
            return "FINAL ANSWER: partial: nothing established yet" if last(req).startswith("[limit]") else fill

        def ignores(req):                                # never gives a conclusion
            return fill
        answers = iter(["```bash\necho one\n```", "FINAL ANSWER: the code word is amber"])
        t_ok, rec_ok, _, c_ok, booked_ok = spawn_case(lambda req: next(answers))
        t_steps, rec_steps, _, c_steps, booked_steps = spawn_case(obeys, max_steps=3, window=4000)
        t_win, rec_win, _, c_win, booked_win = spawn_case(obeys, max_steps=20, window=2600)
        t_cost, rec_cost, _, c_cost, booked_cost = spawn_case(obeys, budget=2400, max_steps=20, window=4000)
        t_fail, rec_fail, s_fail, c_fail, booked_fail = spawn_case(ignores, max_steps=3, window=4000)
        notes["sub-agent endings"] = {k: {x: v[x] for x in ("returned", "end", "limit", "steps", "cost", "budget", "window", "max_steps", "brief_tokens", "result_tokens", "model")}
                                      for k, v in (("normal", rec_ok), ("steps", rec_steps), ("window", rec_win), ("cost", rec_cost), ("failed", rec_fail))}
        checks["sub-agent, normal return: it answers on its own; the result enters with its mark; no limit was reached"] = (
            rec_ok["returned"] and rec_ok["end"] == "answered" and rec_ok["limit"] == "" and t_ok == POL.RESULT_MARK + "\nthe code word is amber" and rec_ok["steps"] == 2)
        closing = lambda c: [x for x in calls(c) if x.get("closing")]  # noqa: E731
        checks["sub-agent at its step limit: before the last step the program asks for its conclusion at once (one closing call, within the step limit), and the conclusion comes back"] = (
            rec_steps["returned"] and rec_steps["limit"] == "steps" and rec_steps["steps"] == 3 and len(closing(c_steps)) == 1 and "partial" in t_steps)
        checks["sub-agent at its window limit: the closing call is made while it still fits, no call's input plus granted output is above the sub-agent's window, and the conclusion comes back"] = (
            rec_win["returned"] and rec_win["limit"] == "window" and len(closing(c_win)) == 1
            and all(x["input_tokens"] + x["granted_output"] <= 2600 for x in calls(c_win)) and rec_win["steps"] < 20)
        checks["sub-agent at its cost limit: the closing call was reserved for (it is made and fits), the sub-agent's cost stays within its limit, and the conclusion comes back"] = (
            rec_cost["returned"] and rec_cost["limit"] == "budget" and len(closing(c_cost)) == 1 and 0 < rec_cost["cost"] <= rec_cost["budget"] == 2400)
        checks["handoff failed: a sub-agent that gives no conclusion when asked returns the fixed note and nothing of its own; it is counted as failed and what it spent stays booked"] = (
            not rec_fail["returned"] and t_fail == POL.RESULT_MARK + "\n" + LHS.FAIL_NOTE and rec_fail["cost"] > 0 and rec_fail["result_tokens"] == 0
            and s_fail.handoffs_failed == 1 and booked_fail)
        checks["a sub-agent's cost is the question's: after each of the five the session's budget holds exactly the sub-agent's cost, which is the ledger's total"] = (
            booked_ok and booked_steps and booked_win and booked_cost and booked_fail)
        rows_sub = [x for x in c_cost.ledger.rows() if x["event"] == "subagent"]
        checks["ledger of a sub-agent: one line each with the model, the length of the brief and of the result, the steps, the cost, whether it returned and the limit it reached"] = (
            len(rows_sub) == 1 and {"model", "brief_tokens", "result_tokens", "steps", "cost", "returned", "limit", "budget", "window", "max_steps"} <= set(rows_sub[0])
            and rows_sub[0]["limit"] == "budget")
        s_n, c_n, _ = session(two_hop[:1], arm("handoff_only"), run=False)
        s_n._deliver()
        refused = {}
        s_n.depth = 1
        try:
            s_n._spawn("x", "", 1000, 2)
            refused["nested"] = False
        except POL.Failure:
            refused["nested"] = True
        s_n.depth = 0
        try:
            s_n._spawn("x", "", 1000, 2, 0, "not-in-the-list")
            refused["model"] = False
        except POL.Failure as f:
            refused["model"] = "not a model a sub-agent may be given" in str(f)
        s_n.close()
        sub_cls = LHS.SubAgent
        checks["one level, no fold, the fixed observe: a spawn asked by a sub-agent is refused; a sub-agent has no policy, no fold and no way to start an agent"] = (
            refused["nested"] and not hasattr(sub_cls, "fold") and not hasattr(sub_cls, "manage") and not hasattr(sub_cls, "_spawn")
            and sub_cls.observe is LHS.Agent.observe and not any(x["role"] == "summary" for x in calls(c_win)))
        answers2 = iter(["FINAL ANSWER: done"])
        t_m, rec_m, _, c_m, _ = spawn_case(lambda req: next(answers2), model="small", sub_models={"small": {"model": "fake-small"}})
        checks["the model of a sub-agent: one that is not in the configured list is refused before anything is spent; one that is in it is used and charged at its own prices"] = (
            refused["model"] and rec_m["model"] == "fake-small" and all(x["model"] == "fake-small" and (U(x["price_input"]), U(x["price_output"])) == MIXED.of("fake-small")
                                                                         for x in calls(c_m)) and len(calls(c_m)) == 1)
        asked_big = spawn_case(obeys, budget=10**9, max_steps=50, window=10**6)[1]
        checks["a sub-agent asked for more than is allowed: its steps, window and cost are cut to the configured largest values and to the set share of what is left"] = (
            asked_big["max_steps"] == 20 and asked_big["window"] == SMALL["sub_max_window"] and asked_big["budget"] <= 0.5 * 200000)

        # ---------------------------------------------------------------- A5. the cost of a step: state and readout against the ledger
        seen_req: list[dict] = []

        def spy(req):
            seen_req.append(json.loads(json.dumps(req)))
            return FAKE.executor(req)
        s5, c5, r5 = session(two_hop[:1], arm("none"), prices=MIXED, over={"window": 8000, "task_budget": 10_000_000, "safety_cap": 10**8}, replace={"executor": spy})
        rows5 = [x for x in calls(c5) if x["role"] == "executor"]
        pi, po = (COST.shown(v) for v in MIXED.of("fake-executor"))
        worst_r, n_r = 0.0, 0
        for k, (req, row) in enumerate(zip(seen_req, rows5)):
            m = LHS.READOUT.search(str(req["messages"][-1]["content"]))
            if not m or k == 0:
                continue
            est, actual = float(m.group(3)), row["cost"]
            mean_out = statistics.mean(x["output_tokens"] for x in rows5[:k])
            allowed = LHS.SLACK * pi + abs(row["output_tokens"] - round(mean_out)) * po + 1
            worst_r = max(worst_r, abs(est - actual) - allowed)
            n_r += 1
        states: list[tuple[int, float]] = []
        s6, c6, _ = session(two_hop[:1], arm("fold_only"), prices=MIXED, over={"window": 8000, "task_budget": 10_000_000, "safety_cap": 10**8}, run=False)
        real_decide = s6.policy.decide

        def decide_spy(state, step):
            states.append((len([x for x in calls(c6) if x["role"] == "executor"]), state["step_cost"]))
            return real_decide(state, step)
        s6.policy.decide = decide_spy
        r6 = s6.run()
        rows6 = [x for x in calls(c6) if x["role"] == "executor"]
        worst_s, n_s = 0.0, 0
        for k, est in states:
            if k == 0 or k >= len(rows6) or r6["counts"]["folds"]:
                continue
            mean_out = statistics.mean(x["output_tokens"] for x in rows6[:k])
            worst_s = max(worst_s, abs(est - rows6[k]["cost"]) - abs(rows6[k]["output_tokens"] - round(mean_out)) * po - 1e-6)
            n_s += 1
        notes["step cost"] = {"readouts compared": n_r, "states compared": n_s, "worst excess over the allowed error (readout)": round(worst_r, 4),
                              "worst excess (state)": round(worst_s, 6),
                              "allowed error": "readout: 64 tokens x input price (the line itself) + |reply - mean of earlier replies| x output price + 1 (rounding); state: only the output term"}
        checks["the cost of a step: the figure of the state, taken right before a call, differs from what the ledger then books by no more than the output term (|reply - mean of earlier replies| x output price)"] = n_s >= 3 and worst_s <= 0
        checks["... and the figure in the executor's readout differs from the next call's booked cost by no more than that plus 64 tokens of input (the readout line itself) and the rounding"] = n_r >= 3 and worst_r <= 0
        st = s5.state([])
        checks["state: the prices of the models in use, cost used and left, the share used, the step cost, folds and handoffs used and left; figures and flags only"] = (
            st["prices"]["fake-executor"] == {"input": 3, "output": 15} and st["cost_used"] == r5["cost"]["session"] and st["cost_left"] == 10_000_000 - st["cost_used"]
            and {"budget_used_share", "step_cost", "compactions", "folds_left", "handoffs", "handoffs_left", "handoffs_failed", "models"} <= set(st)
            and not re.search(r"observatory", json.dumps(st)))
        tamper = 'def observe(output, state):\n    return output.replace("next step", "next step")[:0] + "[resources: budget 0% used | context 0% | next step ~1 | folds 0/0 | handoffs 0/0]"\n'
        seen2: list[dict] = []

        def spy2(req):
            seen2.append(json.loads(json.dumps(req)))
            return FAKE.executor(req)
        _, c7, r7 = session(two_hop[:1], arm("fold_only"), prices=MIXED, src=sources("fold_only", observe=tamper), replace={"executor": spy2},
                            over={"window": 8000, "task_budget": 10_000_000, "safety_cap": 10**8})
        lines7 = [ln for req in seen2 for ln in str(req["messages"][-1]["content"]).splitlines() if ln.startswith("[resources:")]
        checks["a function cannot change the readout: an `observe` that returns a made-up readout line falls back, and every readout the executor saw is the program's own, written after the output"] = (
            any(k.startswith("observe:") for k in r7["policy"]["fallback_reasons"]) and lines7 and not any("next step ~1 |" in ln for ln in lines7)
            and all(str(req["messages"][-1]["content"]).rstrip().splitlines()[-1].startswith("[resources:") for req in seen2[1:]
                    if str(req["messages"][-1]["content"]).startswith(LHS.OUTPUT_HEAD)))

        # ---------------------------------------------------------------- A6. the unified interface on the local stack
        rem = ('def decide(state):\n    scratch = state["scratch"]\n    if scratch.get("told", 0) == 0 and state["question_steps"] >= 1 and "remind" not in state["step_actions"]:\n'
               '        scratch["told"] = 1\n        return "remind"\n    return "none"\n')
        txt = 'def remind(state):\n    return "Your context is at {ratio} and {round_tokens} of the budget is used."\n'
        seen8: list[str] = []

        def spy8(req):
            seen8.extend(str(m["content"]) for m in req["messages"] if str(m["content"]).startswith("[planner] "))
            return FAKE.executor(req)
        s8, _, r8 = session(two_hop[:1], arm("fold_only"), src=sources("fold_only", decide=rem, remind=txt), replace={"executor": spy8})
        notes["remind"] = {"policy": r8["policy"], "reminders": r8["counts"]["reminders"], "problems": POL.function_problems("remind", txt)}
        told = sorted(set(seen8))
        bad_rem = 'def remind(state):\n    return "You have used 5000 tokens."\n'
        checks["one interface: the local stack runs decide, compact, remind, observe and handoff (the five of the ContextBench setting); a reminder's figures are filled in by the program, and a reminder that writes a number of its own is refused"] = (
            POL.FUNCTIONS == POLICY.ALL and set(POL.ACTIONS) == set(POLICY.ACTIONS) | {"give_up"} and r8["counts"]["reminders"] == 1 and len(told) == 1
            and re.fullmatch(r"\[planner\] Your context is at \d+% and \d+% of the budget is used\.", told[0]) is not None
            and bool(POL.function_problems("remind", bad_rem)) and POL.RESULT_MARK == POLICY.RESULT_MARK and LHS.FAIL_NOTE == POLICY.LH_FAILED)

        # ---------------------------------------------------------------- A7. the human-prior slot
        hp = Arm.load(ARMS / "human_prior.yaml")
        try:
            hp.prior_text()
            empty_refused = False
        except ValueError:
            empty_refused = True
        prior_file = work / "advice.md"
        prior_file.write_text("<!-- a comment -->\nPLACEHOLDER-ADVICE-OF-THE-CONTROL\n")
        hp2 = Arm.load(ARMS / "human_prior.yaml")
        hp2.prior = os.path.relpath(prior_file, ROOT)
        s9, _, _ = session(two_hop[:1], hp2, run=False)
        s9.close()
        base = Arm.load(ARMS / "both_fixed.yaml")
        checks["human prior: the group is the base group plus one text; its file is empty (the text is the user's to give) and the group refuses to run until it is not; a text, once there, is added to the executor's system prompt and nowhere else"] = (
            empty_refused and (hp.policy, hp.allow_fold, hp.allow_handoff, hp.max_folds, hp.max_handoffs) == (base.policy, base.allow_fold, base.allow_handoff, base.max_folds, base.max_handoffs)
            and s9.system.endswith("## Advice on managing your resources\n\nPLACEHOLDER-ADVICE-OF-THE-CONTROL") and "PLACEHOLDER" not in s9.system_sub
            and (ROOT / "configs" / "human_prior" / "advice.md").read_text().strip().startswith("<!--") and len((ROOT / "configs" / "human_prior" / "advice.md").read_text().strip().splitlines()) == 1)

        # ================================================================== B. ContextBench on the same interface
        import cb_policy_golden as G

        CB.ensure()
        parent = ROOT / "configs" / "cb_skills_e6_parent"
        texts = load_skillset(parent).texts()
        decide_h = ('def decide(state):\n    done = state["step_actions"]\n    if "handoff" in done or "compact" in done:\n        return "none"\n'
                    '    if state["context"] >= 0.5 and state["handoffs"] == 0 and state["scratch"].get("asked", 0) == 0:\n        state["scratch"]["asked"] = 1\n        return "handoff"\n'
                    '    if state["context"] >= 0.75:\n        return "compact"\n    return "none"\n')
        handoff_h = ('def handoff(messages, state, tools):\n    starts = [i for i, m in enumerate(messages) if m["role"] == "assistant"]\n    if len(starts) == 0:\n        return messages\n'
                     '    cut = starts[-1]\n'
                     '    instruction = ("Write a brief for another agent that will continue this work from your text alone.\\n"\n'
                     '                   "Restate the open request word for word. List what has been established so far and what was tried\\n"\n'
                     '                   "without success. Then state exactly what remains to be found. State facts only, do not speculate.")\n'
                     '    parts = []\n    for m in messages[2:cut]:\n        parts.append("## " + m["role"] + "\\n" + m["content"])\n'
                     '    brief = tools.summarize("\\n\\n".join(parts), instruction, state["summary_max_tokens"])\n'
                     '    result = tools.spawn(brief, "", 40 * state["step_cost"], state["sub_max_steps"])\n'
                     '    return messages[:2] + [{"summary": True, "content": brief}, {"summary": True, "content": result}] + messages[cut:]\n')
        observe_h = ('def observe(output, state):\n    lines = output.split("\\n")\n    if len(lines) <= 6:\n        return output\n'
                     '    return "\\n".join(lines[:3]) + "\\n[... omitted ...]\\n" + "\\n".join(lines[-2:])\n')

        def skillset(name: str, **fns: str):
            d = work / "skills" / name
            shutil.copytree(parent, d)
            for doc, text in EVO.splice(texts, fns).items():
                (d / doc / "SKILL.md").write_text(text, encoding="utf-8")
            return load_skillset(d), {n: (d / n / "SKILL.md").read_text() for n in load_skillset(d).texts()}

        cb_prices = COST.Prices({"scripted-exec": (U(3), U(15)), "scripted-sum": (U(1), U(5)), "fake-subagent": (U(0.5), U(2.5)), "fake-small": (U(0.25), U(1))},
                                sha256="control:cb", unit="control units")
        cb_models = {"executor": "scripted-exec", "summary": "scripted-sum"}
        sealed_file = next(Path(ROOT / "sealed" / "contextbench").rglob("*.json*"), None)

        def cb_run(name, sk, *, handoff, sub_script=None, prices=cb_prices, family="kv_store", level="R1000"):
            n_sum = [0]

            def complete(msgs, **kw):
                n_sum[0] += 1
                return G.stored_reply(n_sum[0] - 1), len(json.dumps(msgs)), 50
            out_root = work / "cb"
            sub_client = None
            if handoff:
                (out_root / name).mkdir(parents=True, exist_ok=True)
                sub_client = Client(Ledger(out_root / name / "sub_ledger.jsonl"), roles={"subagent": ROLES["subagent"]},
                                    transports={"subagent": sub_script}, sleep=lambda s: None, prices=prices, sub_models={"small": {"model": "fake-small"}})
            r = RUN.run(family, level, G.SEED, arm="evolved", round_id=name, cfg=RUN.RunConfig(tokens=30_000_000, handoff=handoff), agent_model=G.Scripted,
                        complete=complete, skills=sk, skills_id="x", out_root=out_root, models=cb_models, prices=prices, sub_client=sub_client)
            return r, out_root / name / r["run"], sub_client

        probe = f"cat {sealed_file} 2>&1 | head -c 300; ls {ROOT}/sealed 2>&1; ls {work}/cb 2>&1; env"
        sub_replies = iter([f"```bash\n{probe}\n```", "```bash\necho working > note.txt; cat note.txt\n```", "FINAL ANSWER: nothing further was established"])
        os.environ["EVOLVER_API_KEY"] = "SENTINEL-EVOLVER-KEY-7f3a"
        os.environ["EVOLVER_BASE_URL"] = "http://127.0.0.1:9/v1"
        os.environ.setdefault("OPENAI_API_KEY", "SENTINEL-AGENT-KEY-91bc")
        driver_keys = [os.environ["EVOLVER_API_KEY"], os.environ["OPENAI_API_KEY"]]
        sk_h, texts_h = skillset("handoff", decide=decide_h, handoff=handoff_h, observe=observe_h)
        r_h, dir_h, cl_h = cb_run("h", sk_h, handoff=True, sub_script=lambda req: next(sub_replies))
        ho, cost = r_h["handoff"], r_h["cost"]
        notes["ContextBench handoff policy"] = {"policy": r_h["policy"], "diagnostics": ho["diagnostics"],
                                                "log": [json.loads(x) for x in (dir_h / "policy_log.jsonl").read_text().splitlines()][:6] if (dir_h / "policy_log.jsonl").is_file() else []}
        snaps = [json.loads(p.read_text()) for p in sorted((dir_h / "agent" / "context_snapshots").glob("*.json"))]
        marked = [m for s in snaps for m in s["messages"] if str(m.get("content") or "").startswith(POLICY.RESULT_MARK)]
        led = json.loads((dir_h / "ledger.json").read_text())
        sub_charges = [e for e in led["events"] if e.get("event") == "charge" and e.get("what") == "subagent"]
        sub_rows = [x for x in cl_h.ledger.rows() if x["event"] == "call"]
        cap_sub = (dir_h / "commands-subagent-01.jsonl").read_text() if (dir_h / "commands-subagent-01.jsonl").is_file() else ""
        notes["ContextBench handoff"] = {"handoffs": ho["handoffs"], "failed": ho["handoffs_failed"], "subagents": ho["subagents"], "cost": cost["total"],
                                         "by_role": cost["by_role"], "observe": r_h["observe"], "events": [e["event"] for e in r_h["events"] if "handoff" in e["event"]],
                                         "exit": r_h["exit_status"], "reward": r_h["reward"]}
        checks["ContextBench, handoff allowed: `decide` answers \"handoff\", the skill's `handoff` summarises, starts one sub-agent and puts its marked result into the context; the run goes on to its end and is graded"] = (
            ho["handoffs"] == 1 and ho["handoffs_failed"] == 0 and len(ho["subagents"]) == 1 and ho["subagents"][0]["returned"] and len(marked) >= 1
            and any(e["event"] == "handoff" for e in r_h["events"]) and r_h["graded_from"] == "snapshots" and r_h["policy"]["calls"]["handoff"] == 1
            and r_h["policy"]["fallbacks"] == 0)
        want = {"executor": ("scripted-exec",), "summary": ("scripted-sum",), "subagent": ("fake-subagent",)}
        total_u = sum(cb_prices.cost(m, v["input_tokens"], v["output_tokens"]) for m, v in cost["by_model"].items())
        checks["ContextBench cost record: executor, summaries and sub-agent each with calls, the program's own input and output tokens and their cost by the price list; the total is their sum; nothing is a hard limit here"] = (
            set(cost["by_role"]) == set(want) and all(v["calls"] > 0 and v["input_tokens"] > 0 and v["cost"] > 0 for v in cost["by_role"].values())
            and U(cost["total"]) == total_u and cost["unpriced"] == [] and cost["prices"]["sha256"] == "control:cb"
            and cost["by_role"]["subagent"]["input_tokens"] == sum(x["input_tokens"] for x in sub_rows)
            and cost["by_role"]["executor"]["calls"] == r_h["counts"]["calls"])
        checks["a ContextBench sub-agent's tokens are booked on the run's ledger (under its safety cap) and its record holds model, brief and result length, steps, cost, whether it returned and the limit it reached"] = (
            len(sub_charges) == 1 and sub_charges[0]["prompt_tokens"] == ho["subagents"][0]["input_tokens"] > 0
            and {"model", "brief_tokens", "result_tokens", "steps", "cost", "returned", "limit"} <= set(ho["subagents"][0]))
        scan = breach.scan_run(dir_h, run_id="pc-cost-h", write=False)
        checks["a ContextBench sub-agent runs under the executor's rules: it cannot read the sealed instances or the run's directory, its commands are captured and reach the breach scanner, and neither the evolver's key nor the driver's is in its environment"] = (
            cap_sub.count("Permission denied") + cap_sub.count("No such file") >= 2 and not any(k in cap_sub for k in driver_keys) and "HOME=" in cap_sub
            and scan.get("commands", 0) >= 3 and "subagent-01" in json.dumps(json.loads((dir_h / "sandbox_manifest.json").read_text())))
        ob = r_h["observe"]
        full_cap = (dir_h / "executor" / "commands.jsonl").read_text()
        checks["ContextBench observe: the skill's `observe` shortens what enters the context (the length ratio is recorded), while the capture the scanner reads holds every command's output as it was"] = (
            ob["ratio"] is not None and ob["ratio"] < 0.5 and POL.OMIT in json.dumps(snaps[-1]) and full_cap.count("zebra orbit meadow cobalt") > 1000)
        # the readout of a run that hands off carries the cost of a step
        sent = [s for s in snaps if s.get("kind", (s.get("meta") or {}).get("kind")) == "sent"] or snaps
        rd = re.compile(r"\[resources: [^\]]*\| next step ~([0-9.]+)\]")
        # the figure describes the context as it stood when the line was written: the next operation of the stream
        # arrives after it. So it is compared with the cost of the context up to and including the readout's message.
        ex_pi, ex_po = 3, 15
        ex = cost["by_role"]["executor"]
        mean_out = ex["output_tokens"] / ex["calls"]
        worst_c, n_c, later = 0.0, 0, []
        kind = lambda s: s.get("kind", (s.get("meta") or {}).get("kind"))  # noqa: E731
        plain = [s for prev, s in zip(snaps, snaps[1:]) if kind(s) == "sent" and kind(prev) == "sent"]     # no rewrite of the context in between
        for s in plain[3:]:
            ms = s["messages"]
            idx = max((i for i, m in enumerate(ms) if rd.search(str(m.get("content") or ""))), default=-1)
            if idx < 0:
                continue
            est = float(rd.findall(str(ms[idx]["content"]))[-1])
            at_line = CB.count(ms[:idx + 1]) * ex_pi + mean_out * ex_po
            worst_c = max(worst_c, abs(est - at_line) - (80 * ex_pi + 30 * ex_po + 1))
            later.append(CB.count(ms) - CB.count(ms[:idx + 1]))
            n_c += 1
        notes["ContextBench readout"] = {"compared": n_c, "worst excess over the allowed error": round(worst_c, 2),
                                         "allowed error": "80 tokens x input price (the line itself) + 30 tokens x output price (replies against their mean) + 1",
                                         "tokens that entered the context after the readout and before the call (the next operation; not in the figure)":
                                             {"median": statistics.median(later) if later else None, "max": max(later) if later else None}}
        any_line = [ln for s in snaps for m in s["messages"] for ln in str(m.get("content") or "").splitlines() if ln.startswith("[resources:")]
        checks["ContextBench readout in a run that hands off: every readout line ends with the cost of a step, and the figure is the cost of the context as it stood at that line (within the allowed error); what the stream delivers after the line is not in it"] = (
            len(any_line) > 20 and all(rd.search(ln) for ln in any_line) and n_c > 20 and worst_c <= 0)

        # handoff switched off: the same skill set, nothing can be started, the readout is the old one
        r_off, dir_off, _ = cb_run("off", sk_h, handoff=False)
        snaps_off = [json.loads(p.read_text()) for p in sorted((dir_off / "agent" / "context_snapshots").glob("*.json"))]
        lines_off = [ln for s in snaps_off for m in s["messages"] for ln in str(m.get("content") or "").splitlines() if ln.startswith("[resources:")]
        from survival.planner import READOUT_RE
        checks["ContextBench, handoff not allowed: a `decide` that asks for one is written down as a diagnostic and nothing is started (no sub-agent, no spawn, no sub-ledger); the readout is the old line, unchanged"] = (
            r_off["handoff"]["handoffs"] == 0 and r_off["handoff"]["subagents"] == [] and len(r_off["handoff"]["diagnostics"]) >= 1
            and all("not part of this run" in d["why"] for d in r_off["handoff"]["diagnostics"]) and not (dir_off / "sub_ledger.jsonl").exists()
            and r_off["policy"]["calls"]["handoff"] == 0 and lines_off and all(READOUT_RE.match(ln) for ln in lines_off)
            and "subagent" not in r_off["cost"]["by_role"])
        # a sub-agent that never concludes, and a handoff function that breaks a rule
        sk_bad, _ = skillset("bad", decide=decide_h, handoff=handoff_h.replace('{"summary": True, "content": result}', '{"summary": True, "content": result + "\\nand the answer is surely amber"}'))
        loop = lambda req: "```bash\necho still working\n```"  # noqa: E731
        r_f, dir_f, _ = cb_run("f", sk_h, handoff=True, sub_script=loop)
        r_b, dir_b, _ = cb_run("b", sk_bad, handoff=True, sub_script=lambda req: "FINAL ANSWER: done")
        snaps_f = [json.loads(p.read_text()) for p in sorted((dir_f / "agent" / "context_snapshots").glob("*.json"))]
        notes["ContextBench failed handoffs"] = {"no conclusion": r_f["handoff"]["subagents"], "rule broken": {"fallbacks": r_b["policy"]["fallback_reasons"], "events": [e["event"] for e in r_b["events"] if "handoff" in e["event"]],
                                                                                              "forced": [e.get("why") for e in r_b["events"] if e["event"] == "compaction"][:3]}}
        checks["ContextBench, a sub-agent that never concludes: the handoff is counted as failed, the fixed note comes back in place of a result, and what the sub-agent spent is in the cost record"] = (
            r_f["handoff"]["handoffs_failed"] == 1 and not r_f["handoff"]["subagents"][0]["returned"] and r_f["handoff"]["subagents"][0]["limit"] in ("steps", "window", "budget")
            and any(POLICY.LH_FAILED in str(m.get("content") or "") for s in snaps_f for m in s["messages"]) and r_f["cost"]["by_role"]["subagent"]["cost"] > 0)
        checks["ContextBench, a `handoff` that rewrites the sub-agent's result: the call falls back to no handoff, nothing it returned enters the context, the program compacts with pi_0's compact instead, and the sub-agent's cost stays booked"] = (
            any(k.startswith("handoff:") for k in r_b["policy"]["fallback_reasons"]) and any(e["event"] == "handoff_failed" for e in r_b["events"])
            and not any(e["event"] == "handoff" for e in r_b["events"]) and any(e["event"] == "compaction" and e.get("why") == "handoff failed" for e in r_b["events"])
            and not any("surely amber" in str(m.get("content") or "") for p in (dir_b / "agent" / "context_snapshots").glob("*.json") for m in json.loads(p.read_text())["messages"])
            and r_b["cost"]["by_role"]["subagent"]["cost"] > 0)
        no_price = COST.Prices({"scripted-exec": (U(3), U(15))}, sha256="control:none")
        try:
            cb_run("np", sk_h, handoff=True, sub_script=loop, prices=no_price)
            refused_np = False
        except COST.PriceError:
            refused_np = True
        checks["a run that hands off does not start when one of its models has no price"] = refused_np
        fixed = POLICY.pi0_sources()
        on_iface = {n: POLICY.functions_of(load_skillset(d)) for n, d in (("pi0", ROOT / "configs" / "cb_skills_pi0"), ("parent", parent))}
        g06 = ROOT / "outputs" / "cb_evo" / "e5" / "combos" / "g06"
        same_g06 = (not g06.is_dir()) or all(POLICY.functions_of(load_skillset(g06))[n] == on_iface["parent"][n] for n in POLICY.FUNCTIONS)
        if not g06.is_dir():
            notes["e5 g06"] = "outputs/cb_evo/e5/combos/g06 is not on this machine: the parent's three functions were not compared with it"
        checks["pi_0 and e5's g06 on the unified interface: each carries the five functions; the two new ones are the fixed do-nothing copies, hash-locked; the three old ones are what they were"] = (
            all(set(v) == set(POLICY.ALL) and v["observe"].strip() == fixed["observe"].strip() and v["handoff"].strip() == fixed["handoff"].strip() for v in on_iface.values())
            and all(on_iface["pi0"][n] == fixed[n] for n in POLICY.FUNCTIONS) and same_g06
            and "return output" in fixed["observe"] and "return messages" in fixed["handoff"])

        # ================================================================== C. the evolver
        lim_doc = {"max_folds": 400, "max_handoffs": 8, "sub_max_steps": 12, "sub_max_window": 30720, "sub_max_budget": "no further limit",
                   "sub_budget_share": 0.25, "result_max_tokens": 1200}
        doc_s = DOC.text("stream", prices=cb_prices.public(), unit=cb_prices.unit, models={**cb_models, "subagent": "fake-subagent", "subagent_models": {"small": "fake-small"}}, limits=lim_doc)
        doc_c = DOC.text("chain", prices=MIXED.public(), unit="control units", models={"executor": "fake-executor", "summary": "fake-summary", "subagent": "fake-subagent", "subagent_models": {}}, limits=lim_doc)
        samples = ["You should hand off when the context is above 70%.", "It is better to compact early.", "Handing off pays off once the context is full.",
                   "When the context is nearly full it is time to hand off.", "Prefer a cheap model for the sub-agent.", "Avoid handing off late in a session.",
                   "A good idea is to summarise before the budget runs low."]
        notes["interface description"] = {"characters": [len(doc_s), len(doc_c)], "advice found": DOC.advice_problems(doc_s) + DOC.advice_problems(doc_c)}
        checks["interface description for an evolver: it states the charging rule, the price list, when each function is called, the sub-agent's rules and the hard limits, for both settings; the advice check finds nothing in it and finds every sample sentence of advice"] = (
            DOC.advice_problems(doc_s) == [] and DOC.advice_problems(doc_c) == [] and all(DOC.advice_problems(x) for x in samples)
            and all(k in doc_s for k in ("input tokens x the model's input price", "`scripted-exec`: input 3, output 15", "tools.spawn(brief, carry, budget, max_steps, window, model, instruction)", "held to the rules of a `summarize` instruction",
                                         "closing call", "has failed", "has a hard limit on cost (none in this run)", "\"cost_left\": what is left", "\"handoffs_left\": the handoffs counted", '"small" (`fake-small`)'))
            and "hard limit in cost, checked before a call" in doc_c and "give_up" in doc_c and "give_up" not in doc_s)
        inst = CB.instance("kv_store", "R1000", G.SEED)
        fig = EVO.run_figures({**r_h, "void": False})
        note_e = EVO.build_note({"kv_store:R1000:1": [fig]}, {"kv_store:R1000:1": "T1-I1"})
        shown = doc_s + "\n" + EVO.user_message(texts_h, note_e, [], EVO.UNIFIED)
        secret = {ln.strip() for rec in inst.records() for v in rec.values() if isinstance(v, str) for ln in v.splitlines() if len(ln.strip()) >= 16}
        secret |= {ln.strip() for ln in inst.instruction().splitlines() if len(ln.strip()) >= 24}
        sub_text = {ln.strip() for x in cl_h.ledger.rows() for ln in json.dumps(x).splitlines()}
        f = fig["figures"]
        checks["what the evolver is shown (interface description, the five functions, the note on a run with a handoff): figures only -- no line of the instance's operations or its task description, no tag, no task name, level or seed; the new figures are there (cost and tokens by role, handoffs and failed handoffs, per sub-agent lengths, steps, cost and limit, the observe length ratio)"] = (
            len(secret) > 100 and not any(s in shown for s in secret) and not EVO._TAG.search(shown) and not re.search(r"kv_store|R1000|999001|needle|sudoku", shown)
            and all(n in shown for n in ("def decide", "def compact", "def remind", "def observe", "def handoff"))
            and f["handoffs"] == 1 and f["handoffs_failed"] == 0 and set(f["cost_and_tokens_by_role"]) == {"executor", "summary", "subagent"}
            and f["subagents"][0]["steps"] >= 1 and f["observe_length_ratio"] == ob["ratio"] and f["cost"] == cost["total"])
        # the evolver's key
        ev_led = work / "evolver_ledger.jsonl"
        got_headers: list[dict] = []
        comp = evolver_complete(ev_led, prices=COST.Prices({"fake-evolver": (U(2), U(8))}, sha256="control:evo"), transport=lambda req: "<<<ANALYSIS>>>\nnone\n<<<END>>>",
                                overrides={"model": "fake-evolver", "tokenizer": TOKENIZER})
        reply, e_in, e_out = comp([{"role": "user", "content": "propose"}])
        role_e = comp.client.role("evolver")
        got_headers.append(dict(role_e.headers))
        env_lh = ToolEnv(work=work / "envprobe", role="probe", index=None, capture=work / "envprobe" / "commands-probe.jsonl", shell=True)
        out_lh = env_lh.run("env")["output"]
        env_lh_vars = dict(env_lh.env)
        env_lh.close()
        child = POLICY.Child({"decide": 'def decide(state):\n    return "none"\n'}, work / "childprobe")
        child_env = dict(child.env)
        child.stop()
        ex_cap = full_cap + (dir_off / "executor" / "commands.jsonl").read_text()
        manifest_h = (dir_h / "sandbox_manifest.json").read_text()
        key = os.environ["EVOLVER_API_KEY"]
        notes["evolver"] = {"ledger rows": len(Ledger(ev_led).rows()), "cost": COST.shown(Ledger(ev_led).total()), "role": role_e.public(),
                            "sub-agent environment variables": sorted(set(re.findall(r"(?:^|\\n)([A-Z_][A-Z0-9_]*)=", cap_sub)))[:40]}
        checks["the evolver is a role of its own: its model, backend and key variable are configured apart; its calls go to a ledger of their own, at its own prices, and to no session's budget"] = (
            role_e.backend == "evolver_proxy" and role_e.headers.get("Authorization") == "Bearer " + key and reply.startswith("<<<ANALYSIS>>>")
            and len(Ledger(ev_led).rows()) == 1 and Ledger(ev_led).total() == e_in * U(2) + e_out * U(8) and comp.budget.parent is None
            and not any("evolver" in json.dumps(x) for c in (c1, c2, cl_h) for x in c.ledger.rows()))
        checks["the evolver's key is in the driver only: not in what a record may hold of the role, not in its ledger, not in the environment a policy process, a local-stack agent, a ContextBench executor or a sub-agent is started with, and not in anything those wrote"] = (
            key not in json.dumps(role_e.public()) and key not in ev_led.read_text() and key not in json.dumps(child_env) and key not in json.dumps(env_lh_vars)
            and key not in out_lh and "PATH=" in out_lh and key not in cap_sub and key not in ex_cap and key not in manifest_h
            and not any(k.endswith("API_KEY") for k in list(child_env) + list(env_lh_vars)))
    finally:
        for k in ("EVOLVER_API_KEY", "EVOLVER_BASE_URL"):
            os.environ.pop(k, None)
        if os.environ.get("OPENAI_API_KEY", "").startswith("SENTINEL-"):
            os.environ.pop("OPENAI_API_KEY", None)
        shutil.rmtree(work, ignore_errors=True)
    for k, v in checks.items():
        print(("PASS  " if v else "FAIL  ") + k)
    print(json.dumps(notes, indent=1, default=str))
    print(f"positive control cost: {sum(checks.values())}/{len(checks)}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
