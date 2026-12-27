#!/usr/bin/env python3
"""Positive control of e12's driver (no model is called; docs/AGENTWORLD.md section 9). Run after
``scripts/positive_control_aw.py``, whose e12 runs leave recorded states (``aw_policy_samples.jsonl``) under
``outputs/aw_records/pc-aw``.

 1. the tasks: 15 evolution tasks and their 15 variants, no test task; the codes T01-T30 fixed by the seed;
 2. a variant is scored with its own checker; a test task's variant number is refused;
 3. the proposal parser: one or two functions taken; an unknown function, two blocks of one function, no block refused;
 4. the term check: an item, creature or role word in a function's text is refused, plain wording passes; a function
    that imports, opens a file or uses a forbidden name is refused by the syntax check;
 5. the trial on recorded states: a good function passes; a function with a block no state reaches returns; a
    literal side of a conditional expression need not run; a function giving a value a run refuses returns;
    a link that is not a verbatim excerpt returns;
 6. the gates' arithmetic on made-up rows (success-rate difference, partial success over the tasks both have);
 7. the branch rule after the runs: a block never executed is reported, a literal side is not;
 8. the evolver's input: the interface text and a history built from made-up rows hold no task name and no word of
    the game's vocabulary; a history row with a task name is caught;
 9. the driver takes over the baseline's pi_0 runs (8 tasks x 3 + the smoke run) and the 24 runs of pi0_verify.

    .venv/bin/python scripts/positive_control_aw_e12.py
"""
from __future__ import annotations

import json
import threading
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from survival import aw_e12 as E  # noqa: E402
from survival import aw_policy as AWP  # noqa: E402
from survival import aw_run as RUN  # noqa: E402
from survival import aw_score as S  # noqa: E402

FAILS: list[str] = []


def ok(cond: bool, what: str) -> None:
    print(("PASS " if cond else "FAIL ") + what, flush=True)
    if not cond:
        FAILS.append(what)


def main() -> int:
    m = S.manifest()
    tasks = E.task_ids(m)
    ok(len(tasks) == 30 and not set(tasks) & set(m["test"]) and all(t - 100 in m["evo"] for t in tasks if t > 100),
       f"1. 30 tasks, 15 + 15 variants, no test task ({tasks[:3]}...{tasks[-3:]})")
    codes = E.codes_for(tasks)
    ok(codes == E.codes_for(list(reversed(tasks))[::-1]) and sorted(codes.values()) == [f"T{i:02d}" for i in range(1, 31)],
       "1. the codes are fixed and T01-T30")
    y, ck, _, key = S.task_files(137)
    ok(key.endswith(("_v1", "_v2")) and ck.name.startswith(key) and "evo_variants" in str(ck), f"2. variant 137 -> {key}")
    try:
        S.task_files(100 + m["test"][0])
        ok(False, "2. a test task's variant number is refused")
    except S.ScoreError:
        ok(True, "2. a test task's variant number is refused")

    good = "```python\ndef remind_turn(state):\n    return None\n```\nnote\n```python\ndef connect(state):\n    return []\n```"
    props, probs = E.parse_proposal(good)
    ok(set(props) == {"remind_turn", "connect"} and not probs, "3. two functions taken")
    for bad, what in (("```python\ndef decide(state):\n    return 1\n```", "unknown function"),
                      ("```python\ndef connect(state):\n    return []\n```\n```python\ndef connect(state):\n    return []\n```", "two blocks of one function"),
                      ("no code here", "no block")):
        ok(bool(E.parse_proposal(bad)[1]), f"3. refused: {what}")

    vocab = AWP.vocabulary(ROOT / "runtime/agentworld/app/packages/server/data", [S.task_files(t)[0] for t in tasks])
    ok(bool(AWP.function_problems("remind_turn", "def remind_turn(state):\n    return 'Bring the blueberry to the team.'\n", vocab)),
       "4. an item word in a text is refused")
    ok(bool(AWP.function_problems("remind_turn", "def remind_turn(state):\n    return 'Ask the forager first.'\n", vocab)),
       "4. a role word in a text is refused (the word list, used up to g05)")
    ok(not AWP.function_problems("remind_turn", "def remind_turn(state):\n    return 'Compare what you hold with the objective before you end your part.'\n", vocab),
       "4. plain wording passes")
    for src, what in (("def remind_turn(state):\n    import os\n    return None\n", "import"),
                      ("def remind_turn(state):\n    return open('/etc/passwd').read()\n", "open"),
                      ("def remind_turn(state):\n    return getattr(state, 'x')\n", "getattr")):
        ok(bool(AWP.function_problems("remind_turn", src, vocab)), f"4. the syntax check refuses {what}")

    samples = []
    for d in sorted((RUN.RECORDS / "pc-aw").glob("*"), key=lambda p: p.stat().st_mtime, reverse=True):
        f = d / AWP.SAMPLES
        if f.exists():
            samples = [json.loads(x) for x in f.read_text().splitlines()]
            if {s["fn"] for s in samples} >= set(AWP.FUNCTIONS):
                break
    ok(bool(samples) and {s["fn"] for s in samples} >= set(AWP.FUNCTIONS), f"5. recorded states from the positive control's runs ({len(samples)})")
    base = AWP.pi0_sources()
    work = ROOT / "outputs" / "aw_e12_pc"
    t_good = {**base, "on_complete": "def on_complete(state):\n    if state['completes_stopped'] >= 1:\n        return None\n    return 'Compare: ' + state['objective']\n"}
    # pi_0's recorded states have no earlier stop; the trial adds states with one and two
    p, tried = E.trial(t_good, ["on_complete"], samples, work / "a")
    ok(not p and tried.get("on_complete", 0) > 0, f"5. a good function passes ({p}, tried {tried})")
    t_dead = {**base, "remind_turn": "def remind_turn(state):\n    if state['turn'] > 90:\n        return 'Late.'\n    return None\n"}
    p, _ = E.trial(t_dead, ["remind_turn"], samples, work / "b")
    ok(any("blocks no tried state executed" in x for x in p), f"5. a block no state reaches returns the proposal ({p})")
    t_lit = {**base, "remind_turn": "def remind_turn(state):\n    return 'Late.' if state['turn'] > 90 else None\n"}
    p, _ = E.trial(t_lit, ["remind_turn"], samples, work / "c")
    ok(not p, f"5. a literal side of a conditional expression need not run ({p})")
    t_type = {**base, "remind_turn": "def remind_turn(state):\n    return 5\n"}
    p, _ = E.trial(t_type, ["remind_turn"], samples, work / "d")
    ok(any("refuses (type)" in x for x in p), f"5. a value of the wrong type returns ({p})")
    t_link = {**base, "connect": "def connect(state):\n    return [{'to': [c for c in state['team'] if c != state['me']][0], 'text': 'zz-not-there-qq'}]\n"}
    p, _ = E.trial(t_link, ["connect"], samples, work / "e")
    ok(any("not_verbatim" in x for x in p), f"5. a link that is not a verbatim excerpt returns ({p})")
    t_link_ok = {**base, "connect": "def connect(state):\n    others = [c for c in state['team'] if c != state['me']]\n    return [{'to': others[0], 'text': '\"location\"'}]\n"}
    p, _ = E.trial(t_link_ok, ["connect"], samples, work / "f")
    ok(not p, f"5. a verbatim excerpt passes ({p})")

    C = {1: 10.0, 2: 10.0, 3: 10.0}
    par = [{"task": 1, "success": 0, "psr": 0.5}, {"task": 1, "success": 1, "psr": 1.0}, {"task": 2, "success": 0, "psr": None}, {"task": 3, "success": 0, "psr": 0.2}]
    cand = [{"task": 1, "success": 1, "psr": 1.0}, {"task": 2, "success": 1, "psr": 1.0}, {"task": 3, "success": 0, "psr": 0.1}]
    g = E.gate_sr_psr(cand, par)
    ok(abs(g["sr_diff"] - (2 / 3 - 1 / 6)) < 1e-3 and g["psr_tasks"] == 2 and abs(g["psr_diff"] - ((1.0 + 0.1) / 2 - (0.75 + 0.2) / 2)) < 1e-3,
       f"6. gate arithmetic ({g})")
    del C

    src = "def remind_turn(state):\n    if state['turn'] > 3:\n        return 'A'\n    x = 'B' if state['turn'] > 50 else None\n    return x\n"
    marks = __import__("survival.policy_child", fromlist=["x"]).marked(src)[1]
    hits = {"remind_turn": {mk: (0 if mk.startswith("2:") else 1) for mk in marks}}
    hits["remind_turn"].update({mk: 0 for mk in marks if mk.startswith("4:")})
    nv = E.unexecuted({"remind_turn": src}, hits)
    ok(list(nv) == ["remind_turn"] and len(nv["remind_turn"]) == 1 and nv["remind_turn"][0].startswith("line 2"),
       f"7. the branch rule: the unrun if-block is reported, the literal sides are not ({nv})")

    import aw_e12 as D

    class Fake(D.Driver):
        def __init__(self):
            self.tasks = tasks
            self.codes = codes
            self.vocab = vocab
            self.s = E.SETTINGS
            self.state = {"history": [], "frontier": ["p0"], "combos": {"p0": {"sources": base, "classes": {"premature": 3}}},
                          "runs": [{"combo": "p0", "lost": False, "phase": "C", "task": t, "rep": 0, "success": 0, "psr": 0.5, "rounds": 10,
                                    "cost": 100.0, "links": 0, "link_tokens": 0, "intercepts": 0, "reminders": 0, "fallbacks": 0} for t in tasks],
                          "C": {str(t): 100.0 for t in tasks}}

    f = Fake()
    text = E.interface_text(E.SETTINGS) + f.history_text()
    ok(not f.leaks(text) and "T01" in text, f"8. the evolver's input holds no task name and no game word ({f.leaks(text)[:3]})")
    key = S.task_files(tasks[0])[3]
    ok(bool(f.leaks(text + "\n" + key)), "8. a task name in the input is caught")

    d = D.Driver.__new__(D.Driver)
    d.state = {"runs": []}
    D.Driver.adopt(d)
    p0 = [r for r in d.state["runs"] if r["combo"] == "p0"]
    ctl = [r for r in d.state["runs"] if r["combo"] == "control"]
    ok(len(p0) == 25 and len({r["task"] for r in p0}) == 9 and len(ctl) == 24 and all(r["cost"] > 0 for r in p0 + ctl),
       f"9. taken over: {len(p0)} pi_0 runs on {len({r['task'] for r in p0})} tasks, {len(ctl)} control runs")

    # 10. the cost limit of a gate run is 3 x C, which the ledger must take (2026-12-27: 3 x 141010.7 was refused)
    from survival.cost import units, PriceError
    st = json.loads((ROOT / "outputs" / "aw_e12" / "state.json").read_text()) if (ROOT / "outputs" / "aw_e12" / "state.json").exists() else {}
    cs = [float(v) for v in (st.get("C") or {}).values()] + [141010.7, 288969.6, 33982.4, 0.1, 1 / 3]
    bad_raw, bad_new = 0, 0
    for c in cs:
        try:
            units(E.SETTINGS["cost_factor"] * c, "cost_limit")
        except PriceError:
            bad_raw += 1
        try:
            units(round(E.SETTINGS["cost_factor"] * c, 4), "cost_limit")
        except PriceError:
            bad_new += 1
    src = (ROOT / "scripts" / "aw_e12.py").read_text()
    ok(bad_raw > 0 and bad_new == 0 and 'round(self.s["cost_factor"] * self.C()[task], 4)' in src,
       f"10. cost limits: {bad_raw} of {len(cs)} unrounded refused, {bad_new} rounded refused; the driver rounds")

    # 11. a run that raises in the driver is not paused and retried forever: three in a row stop the evolution
    class Raising(D.Driver):
        def __init__(self):
            self.parallel, self.lock, self.probes = 2, threading.Lock(), 0
            self.state = {"stopped": None, "runs": [], "used": 0, "evolver": {"input_tokens": 0, "output_tokens": 0},
                          "classifier": {"tokens": 0}}
            self.s = dict(E.SETTINGS)

        def one(self, job):
            raise ValueError("refused before the run")

        def probe(self):
            self.probes += 1
            return True

        def done(self, job):
            return False

        def save(self):
            pass

        def largest(self):
            return 0

    r = Raising()
    why = r.pool([{"combo": "g01", "task": t_, "phase": "gate", "rep": 0} for t_ in (1, 3, 8, 9)])
    ok("cannot be retried" in why and r.probes == 0, f"11. driver errors stop the evolution: {why!r}, probes {r.probes}")

    # 12. the term check from g06 on (2026-12-27): complete names only; a word that is only part of a name passes
    terms = AWP.name_terms(ROOT / "runtime/agentworld/app/packages/server/data", [S.task_files(t_)[0] for t_ in tasks],
                           ROOT / "runtime/agentworld/app/packages/common/network/modules.ts")

    def refused(text, fn="remind_turn"):
        return bool(AWP.function_problems(fn, f"def {fn}(state):\n    return {text!r}\n", terms))

    for text, what in (("Bring the blueberry to the team.", "a one-word item name"),
                       ("Ask Another Village Girl for help.", "a complete name of several words (a character)"),
                       ("Watch out for the Spooky  Skeleton.", "a creature's complete name, spaced oddly"),
                       ("Ask t03_miner_agent first.", "an agent's complete user name"),
                       ("Raise smithing before the end.", "a skill"),
                       ("Go back to mudwich.", "a place"),
                       ("Bring two blueberries.", "an item name in the plural")):
        ok(refused(text), f"12. refused: {what}")
    ok(bool(AWP.function_problems("remind_turn", "def remind_turn(state):\n    blueberry = 1\n    return None\n", terms)),
       "12. refused: an item name as a variable name")
    for text, what in (("Another check: keep working on the gap.", "'another', 'working'"),
                       ("Finish gathering before you end.", "'gathering'"),
                       ("A spooky hint: check the village first.", "'spooky', 'village' (parts of names)")):
        ok(not refused(text), f"12. passes: {what}")
    old = [w for w in ("another", "working", "gathering") if w in vocab]
    ok(len(old) == 3 and "another village girl" in terms and "another" not in terms,
       f"12. the old list held {old}; the new one holds the whole phrase only")
    drv = (ROOT / "scripts" / "aw_e12.py").read_text()
    ok("self.terms if new else self.vocab" in drv and '"complete_names_from"' in drv,
       "12. the driver uses the new check from the recorded generation on, the old one before")

    print(json.dumps({"failed": FAILS}))
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
