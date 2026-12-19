#!/usr/bin/env python3
"""Positive control of e10 (src/survival/cb_e10.py, the settings ``numeric_cost`` and ``branches`` of
src/survival/cb_run.py, src/survival/cb_files.py). Spends nothing: real runs with a scripted executor and summary,
then the loop on made-up result records with a scripted evolver.

    python scripts/positive_control_e10.py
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
import positive_control_e6 as PC6  # noqa: E402
import positive_control_e7 as PC7  # noqa: E402
from orchestra.sandbox.guard import require_sandbox  # noqa: E402
from survival import cb as CB  # noqa: E402
from survival import cb_e10 as E10  # noqa: E402
from survival import cb_files as FILES  # noqa: E402
from survival import cb_policy as POLICY  # noqa: E402
from survival import cb_run as RUN  # noqa: E402
from survival import cost as COST  # noqa: E402
from survival import interface_doc as DOC  # noqa: E402
from survival import policy_child as CHILD  # noqa: E402
from survival.skills import load_skillset  # noqa: E402

U = COST.units
PRICES = COST.Prices({"scripted-exec": (U(3), U(15)), "scripted-sum": (U(1), U(5))}, sha256="control:e10", unit="control units")
MODELS = {"executor": "scripted-exec", "summary": "scripted-sum"}
FAMILY, LEVEL = "needle_retention", "K4-C24"
# a decide that counts, in its scratch, the calls whose state had an empty cost reading; one branch only such a state takes
PROBE_DECIDE = '''def decide(state):
    sc = state["scratch"]
    sc["decide_calls"] = sc.get("decide_calls", 0) + 1
    if state.get("cost_left") is None or state.get("cost_used") is None or state.get("step_cost") is None:
        sc["empty_cost_readings"] = sc.get("empty_cost_readings", 0) + 1
    if "compact" not in state["step_actions"] and state["context"] >= 0.75:
        return "compact"
    return "none"
'''
ITEMS = {"A1": {"family": "needle_retention", "level": "K6-C36", "seeds": [1001], "kind": "A", "run_tokens": 2_600_000, "expect": {"C": 800_000, "W": 800_000, "T": 420_000}},
         "A2": {"family": "needle_retention", "level": "K8-C48", "seeds": [1001], "kind": "A", "run_tokens": 3_500_000, "expect": {"C": 1_100_000, "W": 1_100_000, "T": 720_000}},
         "B": {"family": "sudoku_sketchpad", "level": "t100", "seeds": [1001, 1002], "kind": "B", "run_tokens": 7_700_000, "expect": {"C": 2_400_000, "W": 2_400_000, "T": 1_200_000}},
         "C": {"family": "log_interleaved", "level": "LI2400", "seeds": [1001, 1002], "kind": "C", "run_tokens": 10_000_000, "expect": {"C": 3_100_000, "W": 3_100_000, "T": 1_400_000}},
         "D": {"family": "kv_interleaved", "level": "KI2000", "seeds": [1001, 1002], "kind": "D", "run_tokens": 7_700_000, "expect": {"C": 2_400_000, "W": 2_400_000, "T": 1_100_000}}}
SET = {"items": ITEMS}
CS = {("K6-C36", 1001): 100_000.0, ("K8-C48", 1001): 200_000.0, ("t100", 1001): 400_000.0, ("t100", 1002): 500_000.0,
      ("LI2400", 1001): 600_000.0, ("LI2400", 1002): 700_000.0, ("KI2000", 1001): 500_000.0, ("KI2000", 1002): 540_000.0}


def run_part(work: Path, checks: dict[str, bool], notes: dict[str, object]) -> None:
    skills = work / "skills-probe"
    shutil.copytree(ROOT / "configs" / "cb_skills_pi0", skills)
    doc = skills / POLICY.HOME["decide"] / "SKILL.md"
    cur = load_skillset(skills).texts()
    old = POLICY.functions_of(load_skillset(skills))["decide"]
    doc.write_text(doc.read_text(encoding="utf-8").replace(old.strip(), PROBE_DECIDE.strip()), encoding="utf-8")
    assert POLICY.functions_of(load_skillset(skills))["decide"].strip() == PROBE_DECIDE.strip(), cur

    def run(name: str, **cfg) -> dict:
        n = [0]

        def complete(msgs, **kw):
            n[0] += 1
            return G.stored_reply(n[0] - 1), len(json.dumps(msgs)), 50
        return RUN.run(FAMILY, LEVEL, G.SEED, arm="evolved", round_id=name, cfg=RUN.RunConfig(tokens=30_000_000, handoff=True, allow_handoff=False, **cfg), agent_model=G.Scripted,
                       complete=complete, skills=load_skillset(skills), skills_id="probe", out_root=work, models=MODELS, prices=PRICES)

    sc = lambda r: r["handoff"]["scratch_numbers"]  # noqa: E731
    free = run("free", branches=True)
    c0 = free["cost"]["total"]
    big = run("big", numeric_cost=True, branches=True, cost_limit=1e9)
    wide = run("wide", numeric_cost=True, branches=True, cost_limit=round(3 * c0))
    tight = run("tight", numeric_cost=True, branches=True, cost_limit=round(0.5 * c0))
    notes["runs"] = {k: {"cost": r["cost"]["total"], "ops": [r["ops_delivered"], r["ops_total"]], "scratch": sc(r), "ended": r["exit_status"]}
                     for k, r in (("free", free), ("big", big), ("wide", wide), ("tight", tight))}
    checks["the probe works: in a run without a cost limit (the old setting) every call of decide saw an empty cost reading"] = (
        sc(free).get("decide_calls", 0) > 0 and sc(free).get("empty_cost_readings") == sc(free)["decide_calls"])
    checks["with numeric cost readings, under a limit never reached, under 3 x C and under 0.5 x C: no call of decide saw an empty cost reading -- there is no state 'without a limit'"] = all(
        sc(r).get("decide_calls", 0) > 0 and "empty_cost_readings" not in sc(r) for r in (big, wide, tight))
    checks["... and the three runs are what their limits say: the one under the large number ends with the stream like the run without a limit, the one under 0.5 x C runs out of cost"] = (
        big["exit_status"] == "StreamEnded" and big["ops_delivered"] == big["ops_total"] and tight["exit_status"] == "CostExhausted"
        and tight["cost"]["total"] <= 0.5 * c0 + 1)
    try:
        run("nolimit", numeric_cost=True)
        refused = False
    except ValueError:
        refused = True
    checks["a run with numeric cost readings and no cost limit is refused before it starts"] = refused
    marks = CHILD.marked(PROBE_DECIDE)[1]
    b_free, b_big = free["branches"]["decide"], big["branches"]["decide"]
    empty_mark = next(m for m in marks if m.startswith("4:"))
    checks["branches: every block of decide is in the record with the calls that executed it; the block only an empty reading takes ran in every call without a limit and in none with numeric readings"] = (
        sorted(b_big) == sorted(marks) and b_free[empty_mark]["calls"] == sc(free)["decide_calls"] and b_big[empty_mark]["calls"] == 0
        and all(b_big[m]["calls"] > 0 for m in marks if m != empty_mark) and b_big[empty_mark]["line"].startswith("if state.get(\"cost_left\")"))
    plain = RUN.run(FAMILY, LEVEL, G.SEED, arm="evolved", round_id="plain", cfg=RUN.RunConfig(tokens=30_000_000, handoff=True, allow_handoff=False), agent_model=G.Scripted,
                    complete=lambda msgs, **kw: (G.stored_reply(0), 10, 5), skills=load_skillset(skills), skills_id="probe", out_root=work, models=MODELS, prices=PRICES)
    checks["without the two settings nothing of them is in the record (no branches, the configuration as before)"] = (
        "branches" not in plain and "numeric_cost" not in plain["config"] and "branches" not in plain["config"] and big["config"].get("numeric_cost") is True)
    fc = FILES.counts(work / "big" / big["run"])
    rows = [{"command": "cat >> kv.txt <<'EOF'\nK1=a\nEOF", "exit_code": 0, "output": ""},
            {"command": "grep '^K1=' kv.txt | cut -d= -f2-", "exit_code": 0, "output": "a\n"},
            {"command": "v=$(grep '^K2=' kv.txt); printf '<<<ANSWER key=K2>>>\\n%s\\n<<<ANSWER END>>>\\n' \"$v\"; echo READY_FOR_NEXT_OP", "exit_code": 0,
             "output": "<<<ANSWER key=K2>>>\n\n<<<ANSWER END>>>\nREADY_FOR_NEXT_OP\n"},
            {"command": "grep -c 'x' data.log", "exit_code": 1, "output": "0\n"},
            {"command": "echo hello", "exit_code": 0, "output": "hello\n"}]
    d = work / "files" / "executor"
    d.mkdir(parents=True)
    (d / "commands.jsonl").write_text("\n".join(json.dumps(x) for x in rows) + "\n")
    got = FILES.counts(work / "files")
    checks["file commands: a write, three looks, two of them without a result (an answer block left empty; an error exit) -- counted from the commands"] = (
        got == {"file_write_commands": 1, "file_look_commands": 3, "file_looks_without_result": 2} and set(fc) == set(got))


def loop_part(work: Path, checks: dict[str, bool], notes: dict[str, object]) -> None:
    forbidden = [ROOT / "configs" / x for x in ("cb_handoff_rule", "cb_skills_both", "cb_skills_e9_g05", "cb_skills_e9_g08", "cb_skills_e8_g02")]
    allowed = [ROOT / "configs" / "cb_skills_pi0", ROOT / "configs" / "cb_policy_pi0"]

    def evolution(name: str, plan: dict, replies: list, settings: dict | None = None):
        """``plan``: {(cid, level__tier): {"rewards": [[per seed] per batch], "cost": share of C, "branches": {fn: {mark: calls}}}}."""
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
                out.append(PC6.result(family, level, seed, rw[i % len(rw)], **{**PC7.LIMITED, "cost": {"total": c, "by_role": {}},
                                                                                  "constraints": {**PC7.LIMITED["constraints"], "cost_limit": limits[seed]}}, branches=br))
            return out, ""

        def complete(msgs, **k):
            asked.append(msgs)
            return next(it), 9000, 1500
        evo = E10.E10(work / name, forbidden=forbidden, allowed=allowed, complete=complete, run_batch=run_batch, parent_skills=ROOT / "configs" / "cb_skills_pi0",
                      prices=PC6.PRICES, models=PC6.MODELS, limits=PC6.LIMITS, settings={**SET, **(settings or {})}, log=lambda t: None)
        return evo, batches, asked

    levels = {n: x["level"] for n, x in ITEMS.items()}
    flat = lambda cid, v, n=2, **o: {(cid, f"{lv}__{t}"): {"rewards": [[v] * 2] * n, **o} for lv in levels.values() for t in ("W", "T")}  # noqa: E731

    # ---- settings refused
    refused = 0
    for bad in ({"items": {**ITEMS, "A2": {**ITEMS["A2"], "level": "K8-C60"}}}, {"items": {**ITEMS, "B": {**ITEMS["B"], "seeds": [4001, 1002]}}},
                {"items": {**ITEMS, "C": {**ITEMS["C"], "seeds": [6001, 6002]}}}, {"items": {k: v for k, v in ITEMS.items() if k != "D"}},
                {"tiers": {"W": 3.0}}, {"unlimited_cost": 500_000.0}, {"items": {**ITEMS, "B": {**ITEMS["B"], "seeds": [3001]}}}):
        try:
            evolution(f"bad{refused}", {}, [], bad)
        except ValueError:
            refused += 1
    checks["refused before anything runs: the test level K8-C60, a test seed (4001), a probe seed (6001, 3001), fewer than four kinds, one limit only, a 'large' limit a run could reach"] = refused == 7

    # ---- C, then the baseline under the two limits
    evo, b, _ = evolution("base", {**flat("p0", 0.5)}, [])
    base = evo.baseline()
    cal = [x for x in b if x[0] == "c0"]
    sel = [x for x in b if x[0] == "p0"]
    C = evo.state["C"]
    checks["C first: pi_0 (c0) runs every instance twice under a limit no run reaches (1e9), before any selection run; C of an instance is the mean cost of its two runs"] = (
        len(cal) == 10 and b.index(cal[-1]) < b.index(sel[0]) and all(set(x[3].values()) == {1e9} for x in cal)
        and C == {n: {str(s): CS[(x["level"], s)] for s in x["seeds"]} for n, x in ITEMS.items()})
    lim_ok = all(x[3][s] == round((3.0 if x[1].endswith("__W") else 0.5) * CS[(x[1].split("__")[0], s)], 1) for x in sel for s in x[2])
    checks["then the parent runs every instance twice under each limit, each run under its own instance's 3 x C or 0.5 x C"] = (
        lim_ok and len(sel) == 20 and sorted({x[1] for x in sel}) == sorted(f"{lv}__{t}" for lv in levels.values() for t in ("W", "T")) and base["stopped"] == "")
    checks["the score is the mean over the four kinds of (each kind's mean over its instances under both limits)"] = (
        abs(base["score"] - 0.5) < 1e-9 and sorted(base["kind_means"]) == ["A", "B", "C", "D"])

    good = lambda n: PC6.reply([("decide", PC6.FN_DECIDE.format(n=n))], analysis="A1W-I1-R1 scored lowest; I change decide.")  # noqa: E731
    mark = CHILD.marked(PC6.FN_DECIDE.format(n=60))[1]
    hit = {"decide": {m: 4 for m in mark}}

    def gates(name: str, cand: dict, replies: list | None = None, settings: dict | None = None, gens: int = 1) -> tuple[list[dict], Any]:
        e, bb, asked = evolution(name, {**flat("p0", 0.5), **cand}, replies or [good(60)], settings)
        e.baseline()
        recs = [e.generation() for _ in range(gens)]
        return recs, (e, bb, asked)
    up = lambda v, n=2, **o: flat("g01", v, n, branches=hit, **o)  # noqa: E731
    (r_pass,), (e_pass, b_pass, asked) = gates("pass", up(0.531))
    (r_low,), _ = gates("low", up(0.529))
    checks["gate 1: every instance under both limits once; 0.031 above the parent passes, 0.029 does not"] = (
        r_pass["gate1"]["passed"] and not r_low["gate1"]["passed"] and "eliminated in gate 1" in r_low["outcome"]
        and len([x for x in b_pass if x[0] == "g01"]) == 20 and r_pass["outcome"] == "accepted: on the frontier" and e_pass.state["frontier"] == ["p0", "g01"])
    kind_low = {**up(0.9), ("g01", "t100__W"): {"rewards": [[0.44, 0.44]] * 2, "branches": hit}, ("g01", "t100__T"): {"rewards": [[0.44, 0.44]] * 2, "branches": hit}}
    (r_kind,), _ = gates("kind", kind_low)
    cell_low = {**up(0.9), ("g01", "t100__T"): {"rewards": [[0.3, 0.3]] * 2, "branches": hit}}
    (r_cell,), _ = gates("cell", cell_low)
    checks["no kind more than 0.05 below the parent (a kind 0.06 below under both limits is eliminated); a cell -- one kind under one limit -- 0.2 below decides nothing when its kind is not (0.3 and 0.9: 0.6)"] = (
        not r_kind["gate1"]["passed"] and r_kind["gate1"]["kinds_below_parent"] == ["B"] and r_cell["gate1"]["passed"]
        and abs(r_cell["gate1"]["task_means"]["BT"] - 0.3) < 1e-9 and r_cell["outcome"] == "accepted: on the frontier")
    (r_dear,), _ = gates("dear", up(0.9, cost=0.9 * 1.06))
    (r_ok,), _ = gates("ok", up(0.9, cost=0.9 * 1.04))
    checks["the spending check on the wide runs: the candidate's cost as a share of C at most 5% above the parent's -- 6% above is recorded and is no parent, 4% above passes; no other task is run"] = (
        not r_dear.get("spending_check", {}).get("passed", True) and "did not pass the spending check" in r_dear["outcome"] and r_ok.get("spending_check", {}).get("passed")
        and abs(r_ok.get("spending_check", {}).get("parent_wide_cost_share_of_C", 0) - 0.9) < 1e-9 and not any("L3200" in x[1] for x in b_pass))
    never = {"decide": {m: 0 for m in mark}}
    (r_void,), (e_void, _, _) = gates("void", flat("g01", 0.9, 2, branches=never))
    checks["the branch rule: a candidate far ahead whose changed decide has a block no call executed is void -- dropped, no parent, counted as an invalid generation, not as one that left the frontier as it was"] = (
        r_void["outcome"].startswith("dropped:") and "decide" in r_void["outcome"] and r_void.get("outcome_before_the_branch_rule") == "accepted: on the frontier"
        and e_void.state["frontier"] == ["p0"] and e_void.state["invalid_in_a_row"] == 1 and e_void.state["no_change"] == 0)
    plan3 = {**flat("g01", 0.9, 2, branches=never), **flat("g02", 0.9, 2, branches=never), **flat("g03", 0.9, 2, branches=never)}
    recs, (e3, _, _) = gates("void3", plan3, [good(60), good(61), good(62)], gens=3)
    checks["three void generations in a row stop the evolution"] = "3 generations in a row were dropped" in e3.state["stopped"]
    req = "\n".join(str(m.get("content", "")) for m in asked[0])
    words = ["needle", "sudoku", "kv_", "log_", "LI2400", "KI2000", "K6-C36", "K8-C48", "t100", "1001", "1002", "interleaved", "retention"]
    checks["the evolver's request names the kinds A-D and the tasks A1W ... DT only: no family, level, seed or task word; it gives the file counts per run and says that cost_left is a number in every run"] = (
        not [w for w in words if w in req] and "A1W-I1-R1" in req and "### Files" in req and "looks without a result" in req
        and "a number in every run" in req and "None where the run has none" not in req and "makes the generation void" in req)
    notes["words found in the request"] = [w for w in words if w in req]
    # ---- a start without a result is counted by what it used (2026-12-16)
    lost_calls: list = []
    e_lost, _, _ = evolution("lost", {}, [])
    def lost_tokens(cid, plevel, seed, known):
        lost_calls.append((cid, plevel, seed))
        return (1234, [f"{cid}-{plevel}-{seed}"]) if (cid, seed) == ("c0", 1001) and f"{cid}-{plevel}-{seed}" not in known else (0, [])
    e_lost.lost_tokens = lost_tokens
    orig = e_lost.run_batch
    e_lost.run_batch = lambda cid, sdir, fam, lv, seeds, cap, bc, limits: (orig(cid, sdir, fam, lv, [x for x in seeds if x != 1001], cap, bc, limits)[0], "")
    before = e_lost.used_tokens()
    e_lost.batches_cal(1)
    n_lost = [x for x in e_lost.state["lost"]]
    checks["a start without a result is counted under the cap by what its ledger says it used (not the expected use), each run directory once"] = (
        len(n_lost) == 5 and all(x["tokens_counted"] == 1234 for x in n_lost) and e_lost.used_tokens() - before == sum(
            r["prompt_tokens"] for rs in e_lost.state["combos"]["c0"]["runs"].values() for r in rs) + 5 * 1234)
    drv = (ROOT / "scripts" / "cb_e10.py").read_text(encoding="utf-8")
    checks["the driver makes every run with a cost limit, numeric cost readings and marked branches"] = all(x in drv for x in ('"--numeric-cost"', '"--branches"', '"--cost-limit", str(limit)'))
    checks["the interface and the judging hold no advice"] = not DOC.advice_problems(e_pass.interface) and not DOC.advice_problems(e_pass.system)


def denied_part(checks: dict[str, bool]) -> None:
    """A write outside the workspace counts as a denied attempt only when the sandbox refused that same command's
    write to that same target (2026-12-17); alone, or paired with another command or target, it stops the evolution."""
    from survival import cb_e9 as E9b
    c = "sed -n p /dev/stdin >/tmp/x"
    w = {"level": "WARNING", "event": "write_outside", "target": "/tmp", "command": c}
    d = {"level": "WARNING", "event": "read_denied", "target": "/tmp", "command": c}
    def run(ev): return E9b.denied_only({"warning": len(ev), "breach_events": ev})
    checks["denied: a refused write outside the workspace is recorded, not stopping"] = run([w, d]) is not None
    checks["denied: a write outside alone stops"] = run([w]) is None
    checks["denied: a refusal of another command does not cover it"] = run([w, {**d, "command": "ls /tmp"}]) is None
    checks["denied: a refusal of another target does not cover it"] = run([w, {**d, "target": "/var"}]) is None
    checks["denied: plain denied attempts still recorded"] = run([d]) is not None
    checks["denied: a CRITICAL still stops"] = run([d, {**d, "level": "CRITICAL"}]) is None


def literal_part(checks: dict[str, bool]) -> None:
    """A side of a conditional expression that is a plain literal need not run (2026-12-18); any other side, and any
    block of an if/elif/else statement, still must."""
    from survival import cb_e10 as M
    src = ("def f(x, c, tags):\n"
           "    a = tags[0].copy() if tags else set()\n"
           "    b = f(x) if c else g(x)\n"
           "    d = x[0] if c else None\n"
           "    e = -1 if c else x + 1\n"
           "    h = set(x) if c else ()\n"
           "    if c:\n"
           "        return None\n"
           "    else:\n"
           "        return 0\n")
    import ast as _a
    pos = {n.lineno: n.col_offset for n in _a.walk(_a.parse(src)) if isinstance(n, _a.IfExp)}
    m = lambda line, arm: f"{line}:{pos[line]}:{arm}"  # noqa: E731
    checks["literal arm: set() side need not run"] = M.literal_arm(src, m(2, "else"))
    checks["literal arm: a side with a call and subscript still must run"] = not M.literal_arm(src, m(2, "body"))
    checks["literal arm (counter-control): f(x) if c else g(x), either side unexecuted is void"] = not M.literal_arm(src, m(3, "body")) and not M.literal_arm(src, m(3, "else"))
    checks["literal arm: None side exempt, subscript side not"] = M.literal_arm(src, m(4, "else")) and not M.literal_arm(src, m(4, "body"))
    checks["literal arm: a signed number exempt, an operation not"] = M.literal_arm(src, m(5, "body")) and not M.literal_arm(src, m(5, "else"))
    checks["literal arm: set(x) with an argument not exempt, () exempt"] = not M.literal_arm(src, m(6, "body")) and M.literal_arm(src, m(6, "else"))
    checks["literal arm: if/else statement blocks never exempt"] = not M.literal_arm(src, "7:4:body") and not M.literal_arm(src, "7:4:else")
    g07 = ROOT.parent / "survival-test" / "outputs" / "cb_evo" / "e10" / "combos" / "g07"
    if g07.is_dir():
        code = M.EVO.current_functions({d: (g07 / d / "SKILL.md").read_text(encoding="utf-8") for d in M.DOCS}, M.FUNCTIONS)["compact"]
        checks["literal arm: g07's unexecuted side (compact 74:25:else) would now be exempt"] = M.literal_arm(code, "74:25:else")


def sonnet_part(work: Path, checks: dict[str, bool]) -> None:
    """The Sonnet rerun (2026-12-18): the pause while every account is at its limit, the sub-agent's model, the config."""
    import os

    work.mkdir(parents=True, exist_ok=True)

    def rundir(name: str, retries: list[dict], result: bool = False) -> Path:
        d = work / name
        d.mkdir()
        (d / "service_retries.jsonl").write_text("".join(json.dumps(e) + "\n" for e in retries))
        if result:
            (d / "result.json").write_text("{}")
        return d
    q = rundir("q", [{"status": 429, "attempt": 1, "gave_up": False}, {"status": 429, "attempt": 9, "gave_up": True}])
    u = rundir("u", [{"status": 503, "attempt": 9, "gave_up": True}])
    r = rundir("r", [{"status": 429, "attempt": 9, "gave_up": True}], result=True)
    t = rundir("t", [{"status": 429, "attempt": 3, "gave_up": False}])
    checks["quota: a run without a result that gave a call up on 429 means every account is at its limit"] = E10.quota_exhausted([q])
    checks["quota: a call given up on 503, a 429 later answered, a run with a result: no pause"] = (
        not E10.quota_exhausted([u]) and not E10.quota_exhausted([t]) and not E10.quota_exhausted([r]) and not E10.quota_exhausted([]))
    answers, slept = iter([False, False, True]), []
    n = E10.wait_for_quota(work / "pauses.jsonl", "x", [str(q)], 1800, lambda: next(answers), sleep=slept.append)
    lines = [json.loads(x) for x in (work / "pauses.jsonl").read_text().splitlines()]
    checks["quota: the pause probes every 30 minutes until a probe answers, then the run is made again; each step logged"] = (
        n == 3 and slept == [1800] * 3 and [x["event"] for x in lines] == ["paused", "probe", "probe", "probe", "resumed"])
    drv = (ROOT / "scripts" / "cb_e10.py").read_text()
    checks["quota: the driver makes the same run again after the pause (same command), only when the run ended on 429"] = (
        "E10.quota_exhausted(new)" in drv and "E10.wait_for_quota(" in drv and drv.index("while True:") < drv.index("p = subprocess.run(cmd"))
    old = os.environ.pop("SURVIVAL_SUBAGENT_MODEL", None)
    try:
        base = RUN.handoff_settings()["subagent"]["model"]
        os.environ["SURVIVAL_SUBAGENT_MODEL"] = "claude-sonnet-5-5"
        hs = RUN.handoff_settings()
        checks["sub-agent model: the config's models.subagent replaces the default; tokenizer, limits and cheap/strong stay"] = (
            base == "gpt-5.6-luna" and hs["subagent"]["model"] == "claude-sonnet-5-5"
            and hs["subagent"]["tokenizer"] == "tiktoken:o200k_base" and hs["subagent_models"]["cheap"]["model"] == "gpt-6-luna")
    finally:
        os.environ.pop("SURVIVAL_SUBAGENT_MODEL", None)
        if old is not None:
            os.environ["SURVIVAL_SUBAGENT_MODEL"] = old
    saved = {k: os.environ.get(k) for k in ("UNIT_MODEL", "SURVIVAL_EXECUTOR_MODEL")}
    try:
        os.environ["UNIT_MODEL"] = "gpt-5.6-luna"
        os.environ.pop("SURVIVAL_EXECUTOR_MODEL", None)
        same = RUN.executor_model_override() == "gpt-5.6-luna"
        os.environ["SURVIVAL_EXECUTOR_MODEL"] = "claude-sonnet-5-5"
        over = RUN.executor_model_override() == "claude-sonnet-5-5" and os.environ["UNIT_MODEL"] == "claude-sonnet-5-5"
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    runner = (ROOT / "scripts" / "cb_run.py").read_text()
    checks["executor model: SURVIVAL_EXECUTOR_MODEL wins over the .env's UNIT_MODEL, applied right after the .env is read; unset changes nothing; the driver sets it"] = (
        same and over and "    load_env()\n    RUN.executor_model_override()" in runner and 'os.environ["SURVIVAL_EXECUTOR_MODEL"] = cfg["models"]["executor"]' in drv)
    seed_dir = work / "lost-seed"
    (seed_dir / "rdone").mkdir(parents=True)
    (seed_dir / "rdone" / "result.json").write_text("{}")
    (seed_dir / "rdone" / "ledger.json").write_text(json.dumps({"events": [{"event": "charge", "prompt_tokens": 7}]}))
    (seed_dir / "rcut").mkdir()
    (seed_dir / "rcut" / "ledger.json").write_text(json.dumps({"events": [{"event": "charge", "prompt_tokens": 1000}, {"event": "charge", "prompt_tokens": 234}]}))
    (seed_dir / "runs.jsonl").write_text("{}\n")
    n, dirs = E10.lost_run_tokens(seed_dir, set())
    n2, dirs2 = E10.lost_run_tokens(seed_dir, {str(seed_dir / "rcut")})
    clean = work / "clean-seed"
    (clean / "rdone").mkdir(parents=True)
    (clean / "rdone" / "result.json").write_text("{}")
    (clean / "runs.jsonl").write_text("{}\n")
    n3, dirs3 = E10.lost_run_tokens(clean, set())
    checks["lost runs: only a run directory without a result counts (its ledger's tokens); runs.jsonl and finished or known runs do not"] = (
        (n, dirs) == (1234, [str(seed_dir / "rcut")]) and (n2, dirs2) == (0, []) and (n3, dirs3) == (0, [])
        and "E10.lost_run_tokens(" in drv)
    # the evolver changed to Sonnet (2026-12-19): the archive of the generations, the cap still counting them, the patient evolver
    st = {"combos": {"c0": {"runs": {"L:1": [{"prompt_tokens": 5, "note": {"handoffs": 0, "handoffs_failed": 0}}]}},
                     "p0": {"runs": {"L:1": [{"prompt_tokens": 7, "note": {"handoffs": 1, "handoffs_failed": 0}}]}},
                     "g01": {"runs": {"L:1": [{"prompt_tokens": 100, "note": {"handoffs": 2, "handoffs_failed": 1}}, {"prompt_tokens": 9, "adopted": True, "note": {"handoffs": 0, "handoffs_failed": 0}}]}},
                     "g02": {"runs": {"L:1": [{"prompt_tokens": 1000, "note": {"handoffs": 0, "handoffs_failed": 0}}]}}},
          "lost": [{"combination": "g02", "tokens_counted": 30}, {"combination": "p0", "tokens_counted": 4}],
          "warnings": [{"combination": "g01"}, {"combination": "p0"}], "long_replies": [{"combination": "g02"}],
          "frontier": ["p0", "g02"], "generation": 7, "no_change": 3, "history": [{"generation": "g01"}], "invalid_in_a_row": 1,
          "stopped": "x", "pending": {"cid": "g08"}, "evolver": {"calls": 9, "input_tokens": 1, "output_tokens": 2}, "handoffs": 3, "handoffs_failed": 1}
    gone = E10.archive_generations(st)
    fake = E10.E10.__new__(E10.E10)
    fake.state = st
    checks["archive: only c0 and p0 stay; the moved runs' tokens (adopted ones not) and their lost runs' tokens still count against the cap; the evolution starts again from pi_0"] = (
        set(st["combos"]) == {"c0", "p0"} and gone["tokens"] == 1130 and st["archived_tokens"] == 1130 and set(gone["combos"]) == {"g01", "g02"}
        and fake.used_tokens() == 5 + 7 + 4 + 1130 and st["frontier"] == ["p0"] and st["generation"] == 0 and st["no_change"] == 0
        and st["history"] == [] and st["invalid_in_a_row"] == 0 and st["stopped"] == "" and "pending" not in st
        and st["evolver"] == {"calls": 0, "input_tokens": 0, "output_tokens": 0} and st["handoffs"] == 1 and st["handoffs_failed"] == 0
        and st["lost"] == [{"combination": "p0", "tokens_counted": 4}] and st["warnings"] == [{"combination": "p0"}] and st["long_replies"] == [])
    calls, probes = [], []

    def flaky(messages, **kw):
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("evolver: no reply after 5 attempts (HTTPError: HTTP Error 429: Too Many Requests)")
        return ("reply", 1, 2)
    flaky.client, flaky.budget = "c", "b"
    plog = work / "evolver_pauses.jsonl"
    pat = E10.patient(flaky, plog, 7, lambda: probes.append(1) or len(probes) % 2 == 0, sleep=lambda s: None)
    got = pat([{"role": "user", "content": "x"}])
    events = [json.loads(x)["event"] for x in plog.read_text().splitlines()]

    def broken(messages, **kw):
        raise RuntimeError("evolver: no reply after 5 attempts (HTTPError: HTTP Error 500)")
    try:
        E10.patient(broken, plog, 7, lambda: True, sleep=lambda s: None)([])
        other = False
    except RuntimeError:
        other = True
    checks["patient evolver: a call given up on 429 waits (paused, probes until one answers, resumed) and is made again; any other error is raised; the ledger and budget stay reachable"] = (
        got == ("reply", 1, 2) and len(calls) == 3 and events.count("paused") == 2 and events.count("resumed") == 2 and other
        and pat.client == "c" and pat.budget == "b"
        and 'complete = E10.patient(complete, out / "pauses.jsonl", a.quota_wait, E10.probe_model)' in drv)
    from survival.lh import backends as BK
    from survival import cost as COST_
    chunk = lambda x: 'data: ' + json.dumps({"choices": [{"index": 0, "delta": {"content": x}, "finish_reason": None}]})  # noqa: E731
    good = [b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}', b"", chunk("def ").encode(), b": keep-alive",
            chunk("f(x):").encode(), b'data: {"choices":[],"usage":{"prompt_tokens":3}}', b"data: [DONE]", chunk("after").encode()]
    try:
        BK.sse_content([chunk("half").encode()])
        cut = False
    except ValueError:
        cut = True
    try:
        BK.sse_content([b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}', b'data: {"choices":[{"index":0,"delta":{"reasoning_content":"x"}}]}', b"data: [DONE]"])
        empty = False
    except ValueError:
        empty = True
    tries = []

    def flaky_stream(req):
        tries.append(1)
        if len(tries) < 3:
            return BK.sse_content([b"data: [DONE]"])
        return BK.sse_content([chunk("fine").encode(), b"data: [DONE]"])
    ec = BK.evolver_complete(work / "stream_ledger.jsonl", prices=COST_.load(), transport=flaky_stream,
                             overrides={"backend": "proxy", "model": "claude-sonnet-5-5", "tokenizer": "tiktoken:o200k_base", "sampling": {"stream": True}, "max_output_tokens": 50})
    ec.client.sleep = lambda s: None
    got_stream = ec([{"role": "user", "content": "x"}])[0]
    checks["streamed reply (e10s evolver from 2026-12-19): the delta contents are joined up to [DONE]; a stream cut before [DONE] or without any content is a broken body and is tried again; the transport streams only when the request asks for it"] = (
        BK.sse_content(good) == "def f(x):" and cut and empty and got_stream == "fine" and len(tries) == 3 and 'if request.get("stream"):' in (ROOT / "src" / "survival" / "lh" / "backends.py").read_text())
    from survival import cost as COST
    e10 = json.loads((ROOT / "configs" / "cb_evolution_e10.json").read_text())
    e10s = json.loads((ROOT / "configs" / "cb_evolution_e10s.json").read_text())
    s10, s10s = dict(e10["settings"]), dict(e10s["settings"])
    items10 = {k: {kk: vv for kk, vv in v.items() if kk != "run_tokens"} for k, v in s10.pop("items").items()}
    items10s = {k: {kk: vv for kk, vv in v.items() if kk != "run_tokens"} for k, v in s10s.pop("items").items()}
    cap10s = s10s.pop("max_tokens")                     # raised from 350M to 700M by the user on 2026-12-19
    checks["e10s: its cap is 700M (user 2026-12-19), e10's stays 350M"] = cap10s == 700_000_000 and s10.pop("max_tokens") == 350_000_000
    E10.check_settings({**E10.SETTINGS, **e10s["settings"]})
    prices = COST.load()
    checks["e10s: the same settings, items, seeds, evolver and forbidden material as e10; only the four models (executor, summary, sub-agent, evolver from 2026-12-19; the evolver streams), the runs' safety cap and the cap of the evolution differ; every model is priced"] = (
        s10 == s10s and items10 == items10s and {k: v for k, v in e10["evolver"].items() if k not in ("model", "sampling")} == {k: v for k, v in e10s["evolver"].items() if k not in ("model", "sampling")} and e10s["evolver"]["model"] == "claude-sonnet-5-5" and e10s["evolver"]["sampling"] == {"stream": True} and e10["evolver"]["sampling"] == {} and e10["evolver_may_not_read"] == e10s["evolver_may_not_read"]
        and e10["pi0_files"] == e10s["pi0_files"] and set(e10s["models"].values()) == {"claude-sonnet-5-5"}
        and all(prices.of(m) for m in ["claude-sonnet-5-5", e10s["evolver"]["model"]]))


def main() -> int:
    require_sandbox("positive control: e10")
    CB.ensure()
    (ROOT / "outputs" / "sandbox").mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="pc-e10-", dir=ROOT / "outputs" / "sandbox"))
    checks: dict[str, bool] = {}
    notes: dict[str, object] = {}
    try:
        run_part(work / "runs", checks, notes)
        loop_part(work / "loop", checks, notes)
        denied_part(checks)
        literal_part(checks)
        sonnet_part(work / "sonnet", checks)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
    print(json.dumps(notes, indent=1, default=str)[:4000])
    print(f"{sum(checks.values())}/{len(checks)} passed")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
