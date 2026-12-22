"""Evolution e10: four kinds of task under two cost limits (user decision 2026-12-16; docs/survival_local_handoff.md
section 29, docs/CONTEXTBENCH.md section 38).

e9's loop (two gates, the check of every request to the evolver, replies on disk at once, interrupted generations
taken up, the stop rules of 2026-12-10). What differs:

- the first parent is pi_0 (``configs/cb_skills_pi0``); the evolver's history starts empty. The four kinds of task
  are named A, B, C, D to the evolver (``kind``); an item is a level and its seeds;
- **C and the two limits.** Before anything else pi_0 runs every instance ``calibration_reps`` times under a cost
  limit it never reaches (``unlimited_cost``; combination ``c0``); an instance's C is the mean cost of those runs.
  Every selection run is then made under a limit of ``tiers[W]`` x C (wide) or ``tiers[T]`` x C (tight): an item and
  a limit are one task of the loop (``A1W``, ``A1T``, ...), its runs kept under ``<level>__<limit>`` and the seed;
- **a cost reading is never empty.** Every run is made with ``numeric_cost`` (``survival.cb_run``): it has a cost
  limit, and the functions' state holds numbers for every reading of cost; there is no state "without a limit";
- **branches.** Every run is made with its functions' branches marked (``branches``). A generation whose candidate
  has, in a function that differs from the first parent's, a block that no call of its runs executed is void: it is
  dropped like a proposal that is not valid (``invalid_patience`` such generations in a row stop the evolution);
- the score: per kind the mean over its instances under both limits (an instance's figure is the mean of its runs),
  then the mean over the kinds. Gate 1: every instance under both limits once; the score more than ``gate_margin``
  above the parent's, no kind more than ``task_drop`` below. Gate 2: once more, both runs together. The figure of
  every cell (a kind under one limit) is recorded and decides nothing;
- **the spending check** uses no other task (the one of e7-e9 is gone): the cost of the candidate's wide runs, each a
  share of its instance's C and the shares averaged, may be at most ``spend_cost_slack`` above the parent's;
- the only hard limit of a run is its cost: compactions have the program's pool, handoffs a number never reached;
- the evolver's note gives per run the executor's commands that write a file, those that look into one and those
  looks without a result (``survival.cb_files``): numbers only.
"""

from __future__ import annotations

import ast
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from survival import cb_e6 as E6
from survival import cb_e7 as E7
from survival import cb_e9 as E9
from survival import cb_evolve as EVO
from survival import cb_files as FILES
from survival import cost as COST
from survival import interface_doc as DOC
from survival import policy_ast as AST
from survival import policy_child as CHILD

FUNCTIONS = E7.FUNCTIONS
DOCS = E7.DOCS
KINDS = ("A", "B", "C", "D")
CAL = "C"                                   # the calibration's runs: ``<level>__C``
SETTINGS: dict[str, Any] = {
    **E9.SETTINGS,
    "items": {},                            # name -> family, level, seeds, kind, run_tokens (a run's safety cap), expect (prompt tokens: {"W", "T", "C"})
    "tiers": {"W": 3.0, "T": 0.5},
    "calibration_reps": 2, "unlimited_cost": 1_000_000_000.0, "max_folds": 0, "max_handoffs": 1000,
    "gate_margin": 0.03, "task_drop": 0.05, "spend_cost_slack": 0.05, "patience": 5, "invalid_patience": 3,
    "baseline_reps": 2, "side_by_side": 4, "max_tokens": 350_000_000,
}
SEED_RANGE = range(1001, 2001)              # the evolution's seeds; the test's from 4001, the probes' 3001-3002, 5001 up, 6001-6002 never
FORBIDDEN_LEVELS = ("K8-C60",)
RUN_ROOT = E9.RUN_ROOT


def check_settings(s: dict[str, Any]) -> None:
    items = s["items"]
    kinds = tuple(s.get("kinds") or KINDS)              # e11 (2026-12-22): one line per kind
    if not set(kinds) <= set(KINDS) or sorted({x["kind"] for x in items.values()}) != sorted(kinds):
        raise ValueError(f"the items have the kinds {', '.join(kinds)}, each with at least one item")
    if set(s["tiers"]) != {"W", "T"} or not all(v > 0 for v in s["tiers"].values()):
        raise ValueError("e10 has two cost limits, W and T, each a positive multiple of C")
    levels = [x["level"] for x in items.values()]
    if len(set(levels)) != len(levels) or set(levels) & set(FORBIDDEN_LEVELS):
        raise ValueError("e10's items have levels of their own, and none is K8-C60 (the test's)")
    for n, x in items.items():
        if not x["seeds"] or any(int(v) not in SEED_RANGE for v in x["seeds"]):
            raise ValueError(f"{n}: e10 uses the evolution's seeds only (1001 up, below 2001)")
        if not (x.get("run_tokens", 0) > 0 and all(x.get("expect", {}).get(k, 0) > 0 for k in ("W", "T", CAL))):
            raise ValueError(f"{n}: an item of e10 needs a run's safety cap and the tokens a run is expected to use under each limit")
    if not s["unlimited_cost"] >= 1000 * 1_000_000:
        raise ValueError("the limit of the calibration must be one no run reaches")


def task_specs(s: dict[str, Any], C: dict[str, dict[str, float]] | None) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """(the selection tasks, the calibration tasks). A selection task is an item under one limit; its ``cost_limits``
    per seed are known once C is (``C``: {item: {seed: C}})."""
    sel, cal = {}, {}
    for n, x in s["items"].items():
        base = {"family": x["family"], "real_level": x["level"], "seeds": [int(v) for v in x["seeds"]], "kind": x["kind"],
                "token_cap": int(x["run_tokens"]), "item": n}
        cal[f"{n}{CAL}"] = {**base, "level": f"{x['level']}__{CAL}", "cost_limit": float(s["unlimited_cost"]),
                            "cost_limits": {int(v): float(s["unlimited_cost"]) for v in x["seeds"]}, "expect_tokens": int(x["expect"][CAL])}
        for t, share in s["tiers"].items():
            lim = {int(v): round(share * C[n][str(v)], 1) for v in x["seeds"]} if C else {}
            sel[f"{n}{t}"] = {**base, "level": f"{x['level']}__{t}", "tier": t, "share": share, "cost_limits": lim,
                              "cost_limit": max(lim.values()) if lim else float(share), "expect_tokens": int(x["expect"][t])}
    return sel, cal


def figures(r: dict[str, Any]) -> dict[str, Any]:
    """e7's figures with the file commands (in the note: the evolver reads them) and the branches the functions took
    (outside the note: for the reports)."""
    f = E7.figures(r)
    d = (RUN_ROOT[0] / r["round"] / r["run"]) if RUN_ROOT else None
    f["note"].update(FILES.counts(d) if d is not None else {"file_write_commands": 0, "file_look_commands": 0, "file_looks_without_result": 0})
    f["branches"] = {fn: {m: v["calls"] for m, v in marks.items()} for fn, marks in (r.get("branches") or {}).items()}
    return f


def system_prompt(interface: str, s: dict[str, Any]) -> str:
    base = E6.system_prompt(interface, {"gate1_margin": 0, "seed_drop": 0, "check_floor": 0})
    head, rest = base.split("## How a new combination is judged", 1)
    tail = rest[rest.index("Rewrite one or two of the five functions"):]
    names = ", ".join(sorted(task_specs(s, None)[0]))
    more = ("Every run has one hard limit, on cost (the figures are above); the numbers of compactions and of handoffs are recorded and "
            "are not limited by this setting beyond the counts above. Per run the note also gives: the operations delivered and those never "
            "delivered; the share of the cost limit used when each tenth of the operations had been delivered; the compactions and the handoffs; "
            "the failed handoffs; the sub-agents' share of the run's cost; the calls the cost limit refused; the executor's commands that write "
            "a file, its commands that look into a file, and those looks that printed nothing or ended with an error.\n\n")
    judged = f"""## How a new combination is judged

There are four kinds of task, A, B, C and D. Every instance is run under two cost limits: W, {s["tiers"]["W"]} times its C,
and T, {s["tiers"]["T"]} times its C, where C is the mean cost of two runs of the first parent on that instance under a limit
they never reached. A task is a kind (with a number where the kind has two sizes) under one limit: {names}. Each
run has an instance I<n>; the parent has two runs of each instance under each limit. An instance's figure is the
mean of its runs; a kind's figure is the mean over its instances under both limits; the score of a combination is
the mean over the four kinds. First the new combination runs every instance under both limits once: its score must
be more than {s["gate_margin"]} above the parent's, and on no kind may its figure be more than {s["task_drop"]} below the parent's. Then it
runs every instance under both limits once more: its runs of both rounds together must still meet the same two
conditions. Then the cost of its W runs, each as a share of its instance's C and the shares averaged, must not be
more than {s["spend_cost_slack"]:.0%} above the parent's. Only then it becomes the parent. A combination whose runs break their task's
instructions more often than the parent's is discarded whatever it scores. A function that differs from the first
parent's and has a branch (a block of an `if`, `elif` or `else`, or a side of a conditional expression) that no
call in the combination's runs executes makes the generation void: the combination is not judged and is no parent.
A side of a conditional expression that is a plain literal (a constant such as None, True, False, a number or a
string; an empty [], {{}} or (); set(), list(), dict(), tuple() or frozenset() with no arguments) need not run.

"""
    return head + more + judged + tail



EMPTY_CALLS = ("set", "list", "dict", "tuple", "frozenset")


def plain_literal(n: ast.AST) -> bool:
    """A value with no call, subscript or operation in it: a constant (None, True/False, a number, a string), a number
    with a sign, an empty [] {} () or ``set()``/``list()``/``dict()``/``tuple()``/``frozenset()`` with no arguments."""
    if isinstance(n, ast.Constant):
        return True
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)) and isinstance(n.operand, ast.Constant) \
            and isinstance(n.operand.value, (int, float)) and not isinstance(n.operand.value, bool):
        return True
    if isinstance(n, (ast.List, ast.Tuple, ast.Set)) and not n.elts:
        return True
    if isinstance(n, ast.Dict) and not n.keys:
        return True
    return isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in EMPTY_CALLS and not n.args and not n.keywords


def literal_arm(src: str, mark: str) -> bool:
    """Whether ``mark`` (``line:col:body|else``) is a side of a conditional expression whose value is a plain literal;
    such a side need not have run (user decision 2026-12-18; a block of an if/elif/else statement always must)."""
    try:
        line, col, arm = mark.split(":")
        tree = ast.parse(src)
    except (ValueError, SyntaxError):
        return False
    for n in ast.walk(tree):
        if isinstance(n, ast.IfExp) and n.lineno == int(line) and n.col_offset == int(col):
            return plain_literal(n.body if arm == "body" else n.orelse)
    return False

class E10(E9.E9):
    def __init__(self, out: Path, *, forbidden: list[Path], allowed: list[Path], complete: E6.Complete, run_batch: Any, parent_skills: Path,
                 prices: COST.Prices, models: dict[str, Any], limits: dict[str, Any], settings: dict[str, Any], log: Any = print,
                 trial: Any = None, resume: str = "", lost_tokens: Any = None):
        """``run_batch(cid, skills_dir, family, level, seeds, cap, batch_cap, limits={seed: cost limit})``: the runs of
        one task (``level``: ``<level>__<limit>``). ``lost_tokens(cid, level, seed, known)``: what the starts of that
        seed without a result used, as (prompt tokens, their run directories), leaving out those in ``known``; a lost
        start is counted under the cap by what it used (the user's rule of 2026-12-11); without it, by the expected use."""
        import shutil

        from survival import cb_policy as POLICY
        from survival.skills import load_skillset

        s = {**SETTINGS, **settings}
        check_settings(s)
        missing = [str(p) for p in forbidden if not Path(p).exists()]
        if missing or not forbidden:
            raise ValueError("e10 cannot check its requests without the material it may not show: missing " + (", ".join(missing) or "the list"))
        self.forbidden, self.allowed, self.asked = [Path(p) for p in forbidden], [Path(p) for p in allowed], complete
        self.out, self.run_batch, self.complete, self.log, self.trial = Path(out), run_batch, self.guarded, log, trial
        self.lost_tokens = lost_tokens
        self.s, self.prices, self.earlier = s, prices, []
        self.own_earlier: list[Path] = []
        self._gdir: Path | None = None
        self._n_reply = 0
        self.out.mkdir(parents=True, exist_ok=True)
        self.state_file = self.out / "state.json"
        if self.state_file.is_file():
            self.state = json.loads(self.state_file.read_text(encoding="utf-8"))
            COST.same_list(self.state["prices"], prices, str(self.state_file))
        else:
            self.state = {"prices": prices.sha256, "settings": s, "combos": {}, "frontier": [], "generation": 0, "no_change": 0, "history": [],
                          "caps": {}, "evolver": {"calls": 0, "input_tokens": 0, "output_tokens": 0}, "stopped": "", "handoffs": 0,
                          "handoffs_failed": 0, "C": {}, "lost": [], "resumed": [], "earlier": []}
            for cid in ("p0", "c0"):                      # c0: pi_0 again, the runs that measure C
                dst = self.skills_dir(cid)
                if not dst.is_dir():
                    shutil.copytree(parent_skills, dst)
                POLICY.functions_of(load_skillset(dst))
                self.state["combos"][cid] = {"parent": None, "generation": 0, "runs": {}, "changed": [], "status": "parent" if cid == "p0" else "calibration"}
            self.state["frontier"] = ["p0"]
        self.set_specs()
        self.state["caps"] = {x["level"]: int(x["token_cap"]) for x in self.spec.values()}
        self.state["settings"] = s
        if resume:
            self.state["resumed"].append({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "why": resume, "was_stopped_by": self.state.get("stopped", "")})
            self.state["stopped"] = ""
        self.interface = self.interface_text(prices, models, limits)
        self.system = system_prompt(self.interface, s)
        self.save()

    def used_tokens(self) -> int:
        """As e9, plus the tokens of generations moved out of this evolution (``archived_tokens``, e10s 2026-12-19:
        the generations proposed by gpt-6.2-sol were archived and still count against the cap)."""
        return super().used_tokens() + int(self.state.get("archived_tokens", 0))

    def set_specs(self) -> None:
        sel, cal = task_specs(self.s, self.state.get("C") or None)
        self.sel, self.cal = sel, cal
        self.spec = {**sel, **cal}
        self.tasks = tuple(sel)
        self.kinds: dict[str, list[str]] = {}
        for t in self.tasks:
            self.kinds.setdefault(sel[t]["kind"], []).append(t)

    def interface_text(self, prices: COST.Prices, models: dict[str, Any], limits: dict[str, Any]) -> str:
        s = self.s
        lim = {**limits, "cost_limit": f"by instance: {s['tiers']['W']} x C under W, {s['tiers']['T']} x C under T (C as below)",
               "max_folds": f"{limits.get('compressions_pool', 400)}, the program's pool", "max_handoffs": str(s["max_handoffs"])}
        text = DOC.text("stream", prices=prices.public(sorted({v for k, v in models.items() if k != "subagent_models"} | set((models.get("subagent_models") or {}).values()))),
                        unit=prices.unit, models=models, limits=lim)
        old = "on cost, after what is reserved (None where the run has none)"
        if old not in text:
            raise ValueError("the interface description no longer says what it said of cost_left")
        text = text.replace(old, "on cost, after what is reserved (a number in every run: every run has a limit)")
        bad = DOC.advice_problems(text)
        if bad:
            raise ValueError("the interface description holds advice: " + bad[0])
        return text

    # ------------------------------------------------------------------ figures
    def figures(self, r: dict[str, Any]) -> dict[str, Any]:
        return figures(r)

    def labels(self) -> dict[str, str]:
        return {f"{x['level']}:{seed}": f"{t}-I{i + 1}" for t, x in self.sel.items() for i, seed in enumerate(x["seeds"])}

    def by_task(self, cid: str) -> dict[str, Any]:
        out = {}
        for t in self.tasks:
            rs = [r for v in self.runs(cid, self.spec[t]["level"]).values() for r in v]
            if rs:
                n = [r["note"] for r in rs]
                out[t] = {"runs": len(rs), "mean": round(sum(r["reward"] for r in rs) / len(rs), 4), "cost": round(sum((r["cost"] or 0) for r in rs), 1),
                          "cost_share_of_C": self.cost_share(cid, t), "delivered": sum(x["operations_delivered"] for x in n),
                          "not_delivered": sum(x["operations_not_delivered"] for x in n), "compactions": sum(x["compactions"] for x in n),
                          "handoffs": sum(x["handoffs"] for x in n), "handoffs_failed": sum(x["handoffs_failed"] for x in n),
                          "fell_back": sum(x["fell_back_to_baseline"] for x in n), "used_up_cost_limit": sum(1 for x in n if x["cost_limit_used_up"]),
                          "prompt_tokens": sum(r["prompt_tokens"] for r in rs), "file_write_commands": sum(x["file_write_commands"] for x in n),
                          "file_look_commands": sum(x["file_look_commands"] for x in n), "file_looks_without_result": sum(x["file_looks_without_result"] for x in n),
                          "broke_task_instructions": sum(1 for r in rs if r["compliance"].get("violation"))}
        return out

    def cost_share(self, cid: str, task: str) -> float | None:
        """The mean over the task's instances of (the mean cost of the instance's runs / its C)."""
        x, C = self.spec[task], self.state.get("C") or {}
        rs = self.runs(cid, x["level"])
        shares = []
        for seed in x["seeds"]:
            got = [r["cost"] for r in rs.get(seed, []) if r.get("cost") is not None]
            c = (C.get(x["item"]) or {}).get(str(seed))
            if not got or not c:
                return None
            shares.append(sum(got) / len(got) / c)
        return round(sum(shares) / len(shares), 4)

    def wide_cost(self, cid: str) -> float | None:
        xs = [self.cost_share(cid, t) for t in self.tasks if self.spec[t]["tier"] == "W"]
        return None if any(v is None for v in xs) else round(sum(xs) / len(xs), 4)       # type: ignore[arg-type]

    def branches_of(self, cid: str) -> dict[str, dict[str, int]]:
        """Per function, every marked block with the calls of all the combination's selection runs that executed it."""
        out: dict[str, dict[str, int]] = {}
        for t in self.tasks:
            for rs in self.runs(cid, self.spec[t]["level"]).values():
                for r in rs:
                    for fn, marks in (r.get("branches") or {}).items():
                        got = out.setdefault(fn, {})
                        for m, n in marks.items():
                            got[m] = got.get(m, 0) + int(n)
        return out

    def unexecuted(self, cid: str) -> dict[str, list[str]]:
        """The blocks no call executed, in the functions that differ from the first parent's (``p0``)."""
        cur = lambda c: EVO.current_functions({d: (self.skills_dir(c) / d / "SKILL.md").read_text(encoding="utf-8") for d in DOCS}, FUNCTIONS)  # noqa: E731
        mine, first = cur(cid), cur("p0")
        seen = self.branches_of(cid)
        out = {}
        for fn in FUNCTIONS:
            if mine[fn] == first[fn]:
                continue
            marks = seen.get(fn) or {m: 0 for m in CHILD.marked(mine[fn])[1]}
            lines = mine[fn].splitlines()
            never = [f"{m} ({lines[int(m.split(':')[0]) - 1].strip()[:80]})" for m, n in marks.items()
                     if not n and not literal_arm(mine[fn], m)]
            if never:
                out[fn] = never
        return out

    # ------------------------------------------------------------------ running
    def batches(self, cid: str, tasks: list[str], target: int = 0) -> str:  # type: ignore[override]
        """e9's batches: runs until every instance of the named tasks has ``target`` runs, each run under its seed's cost
        limit, kept under the task's own level (``<level>__<limit>``)."""
        target = target or 1 + min((len(v) for t in tasks for v in [self.runs(cid, self.spec[t]["level"]).get(s, []) for s in self.spec[t]["seeds"]]), default=0)
        todo = {t: self.missing(cid, t, target) for t in tasks}
        todo = {t: v for t, v in todo.items() if v}
        if not todo:
            return ""
        if any(not self.spec[t]["cost_limits"] for t in todo):
            raise ValueError("a selection run before C is measured")
        est = {t: self.expect(self.spec[t]["level"]) * len(v) for t, v in todo.items()}
        need = sum(est.values())
        left = self.s["max_tokens"] - self.used_tokens()
        self.log("ESTIMATE " + json.dumps({"combination": cid, "tasks": {t: len(v) for t, v in todo.items()}, "prompt_tokens_expected": est, "used": self.used_tokens(),
                                           "cap": self.s["max_tokens"], "left": left}))
        if left < need:
            return f"token cap of the evolution: {self.used_tokens()} of {self.s['max_tokens']} used, {left} left; this batch is expected to use about {need}"
        share = {t: int(left * est[t] / need) for t in todo}

        def one(t: str) -> tuple[list[dict[str, Any]], str, int]:
            x = self.spec[t]
            lims = {s: x["cost_limits"][s] for s in todo[t]}
            results, why = self.run_batch(cid, self.skills_dir(cid), x["family"], x["level"], list(todo[t]), self.cap(x["level"]), share[t], limits=lims)
            lost = [s for s in todo[t] if s not in {r["seed"] for r in results}]
            n_lost = len(lost)
            if lost and not why:
                rest = share[t] - sum(r["tokens"]["prompt"] for r in results) - n_lost * self.expect(x["level"])
                if rest >= self.expect(x["level"]) * len(lost):
                    more, why = self.run_batch(cid, self.skills_dir(cid), x["family"], x["level"], lost, self.cap(x["level"]), rest,
                                               limits={s: x["cost_limits"][s] for s in lost})
                    n_lost += len([s for s in lost if s not in {r["seed"] for r in more}])
                    results = [*results, *more]
            return results, why, n_lost
        with ThreadPoolExecutor(max_workers=max(1, int(self.s["side_by_side"]))) as pool:
            got = list(pool.map(one, list(todo)))
        stop = ""
        for t, (results, why, n_lost) in zip(todo, got):
            figs = [self.figures(r) for r in results]
            c = self.state["combos"][cid]["runs"]
            for f in figs:
                c.setdefault(f"{self.spec[t]['level']}:{f['seed']}", []).append(f)
            self.state["handoffs"] += sum(f["note"]["handoffs"] for f in figs)
            self.state["handoffs_failed"] += sum(f["note"]["handoffs_failed"] for f in figs)
            if self.lost_tokens is not None:
                known = {d for x in self.state["lost"] for d in x.get("runs", [])}
                for seed in todo[t]:
                    n, dirs = self.lost_tokens(cid, self.spec[t]["level"], seed, known)
                    if dirs:
                        self.state["lost"].append({"combination": cid, "task": t, "seed": seed, "runs": dirs, "tokens_counted": int(n)})
            else:
                for _ in range(n_lost):
                    self.state["lost"].append({"combination": cid, "task": t, "tokens_counted": self.expect(self.spec[t]["level"])})
            for f in figs:
                if f["note"].get("replies_longer_than_reserved"):
                    self.state.setdefault("long_replies", []).append({"combination": cid, "task": t, "run": f["run"], "seed": f["seed"],
                                                                      "replies": f["note"]["replies_longer_than_reserved"]})
            self.save()
            above = next((w for w in (E9.cost_above_limit(r) for r in results) if w), "")
            for r, f in zip(results, figs):
                ev = E9.denied_only(r) if f["warning"] and not f["critical"] and not f["void"] else None
                if ev:
                    self.state.setdefault("warnings", []).append({"combination": cid, "task": t, "run": f["run"], "seed": f["seed"], "events": ev})
                    f["warning_recorded"] = f["warning"]
                    self.save()
            calls = sum(sum((f["note"]["function_calls"] or {}).values()) for f in figs)
            back = sum(f["note"]["fell_back_to_baseline"] for f in figs)
            if calls and back / calls > self.s["fallback_share"]:
                self.state.setdefault("fallback_batches", []).append({"combination": cid, "task": t, "fell_back": back, "function_calls": calls})
                self.save()
            stop = stop or why or above or self.stop_reason(figs, expected=len(todo[t]))
        return stop

    # ------------------------------------------------------------------ C and the baseline
    def baseline(self, adopt: dict[str, list[dict[str, Any]]] | None = None) -> dict[str, Any]:  # type: ignore[override]
        if adopt:
            raise ValueError("e10 takes over no run made before it")
        s, st = self.s, self.state
        why = ""
        for rep in range(1, s["calibration_reps"] + 1):
            why = self.batches_cal(rep)
            if why:
                break
        if not why and not st.get("C"):
            C: dict[str, dict[str, float]] = {}
            for t, x in self.cal.items():
                rs = self.runs("c0", x["level"])
                C[x["item"]] = {str(seed): round(sum(r["cost"] for r in rs[seed]) / len(rs[seed]), 1) for seed in x["seeds"]}
            st["C"] = C
            self.set_specs()
            self.save()
        if not why:
            for rep in range(1, s["baseline_reps"] + 1):
                why = self.batches("p0", list(self.tasks), target=rep)
                if why:
                    break
        st["baseline"] = {"C": st.get("C"), "task_means": self.task_means("p0") if st.get("C") else {}, "kind_means": self.kind_means("p0") if st.get("C") else {},
                          "score": self.score("p0") if st.get("C") else None, "wide_cost_share_of_C": self.wide_cost("p0") if st.get("C") else None,
                          "by_task": self.by_task("p0") if st.get("C") else {}}
        st["stopped"] = why
        self.save()
        return {**st["baseline"], "stopped": why}

    def batches_cal(self, rep: int) -> str:
        """The calibration's runs (pi_0 under a limit never reached) up to ``rep`` per instance."""
        keep = self.tasks
        self.tasks = tuple(self.cal)
        try:
            todo = [t for t in self.cal if self.missing("c0", t, rep)]
            return self.batches("c0", todo, target=rep) if todo else ""
        finally:
            self.tasks = keep

    # ------------------------------------------------------------------ one generation
    def note_of(self, parent: str) -> str:
        runs = {k: v for k, v in self.state["combos"][parent]["runs"].items() if k in self.labels()}
        note = E7.build_note(runs, self.labels()).replace(
            "T<n> is a task (T3: the one run without a cost limit), I<n> an instance, R<n> a run of it.",
            "A task is named by its kind (A-D, with a number where a kind has two sizes) and its cost limit (W or T); I<n> is an instance, R<n> a run of it.")
        rows = ["| run | commands that write a file | commands that look into a file | looks without a result |", "|---|---|---|---|"]
        lab = self.labels()
        for key in sorted(runs, key=lambda k: lab[k]):
            for i, r in enumerate(runs[key]):
                n = r["note"]
                rows.append(f"| {lab[key]}-R{i + 1} | {n['file_write_commands']} | {n['file_look_commands']} | {n['file_looks_without_result']} |")
        note += "\n\n### Files\n" + "\n".join(rows)
        cur = EVO.current_functions({d: (self.skills_dir(parent) / d / "SKILL.md").read_text(encoding="utf-8") for d in DOCS}, FUNCTIONS)
        note += (f"\n\n### The length of the current functions\nIn characters (the largest length of a function's text is {AST.MAX_CHARS}): "
                 + "; ".join(f"{n}: {len(cur[n])}" for n in FUNCTIONS) + ".")
        return note

    def evaluate(self, cid: str, parent: str, rec: dict[str, Any]) -> str:
        combo = self.state["combos"][cid]
        tasks = list(self.tasks)
        full = lambda n: all(not self.missing(cid, t, n) for t in tasks)  # noqa: E731

        def finish(stop: str) -> str:
            rec["by_task"] = self.by_task(cid)
            rec["totals"] = self.totals(cid)
            rec["branches"] = self.branches_of(cid)
            if stop:
                return stop
            never = self.unexecuted(cid)
            rec["branches_never_executed"] = never
            if never:                                    # user decision 2026-12-16: the generation is void
                if cid in self.state["frontier"]:
                    self.state["frontier"].remove(cid)
                rec["outcome_before_the_branch_rule"] = rec.get("outcome")
                combo["status"] = rec["outcome"] = ("dropped: in functions that differ from the first parent's, blocks no call of the runs executed: "
                                                    + "; ".join(f"{fn}: {', '.join(v)}" for fn, v in never.items()))
            return ""
        # ---- gate 1
        stop = self.batches(cid, tasks, target=1)
        j = self.judged(cid, parent, reps=1)
        rec["gate1"] = {"scores": {t: {k: v[:1] for k, v in self.scores(cid, t).items()} for t in tasks}, **j, "passed": bool(full(1) and j["met"])}
        rec["gate1"].pop("met")
        if stop and not full(1):
            combo["status"] = "stopped in gate 1"
            return finish(stop)
        if not rec["gate1"]["passed"]:
            combo["status"] = rec["outcome"] = (
                f"eliminated in gate 1 (score {j['score_improvement']:+.3f} against the parent, needed above {self.s['gate_margin']}; "
                f"kinds more than {self.s['task_drop']} below the parent: {', '.join(j['kinds_below_parent']) or 'none'})")
            return finish(stop)
        # ---- gate 2
        combo["status"] = "gate 2"
        stop = stop or self.batches(cid, tasks, target=2)
        j = self.judged(cid, parent, reps=2)
        sel = lambda c: [r for t in tasks for rs in self.runs(c, self.spec[t]["level"]).values() for r in rs]  # noqa: E731
        rate = lambda c: sum(1 for r in sel(c) if r["compliance"].get("violation")) / max(1, len(sel(c)))  # noqa: E731
        worse = rate(cid) > rate(parent)
        rec["gate2"] = {"scores": {t: self.scores(cid, t) for t in tasks}, **j, "breaks_task_instructions_more_often": worse,
                        "accepted": bool(full(2) and j["met"] and not worse)}
        rec["gate2"].pop("met")
        if stop and not full(2):
            combo["status"] = "stopped in gate 2"
            return finish(stop)
        if not rec["gate2"]["accepted"]:
            combo["status"] = rec["outcome"] = "not accepted in gate 2"
            return finish(stop)
        # ---- the spending check on the wide runs, then the frontier
        mine, base = self.wide_cost(cid), self.wide_cost(parent)
        ok = bool(mine is not None and base is not None and mine <= base * (1 + self.s["spend_cost_slack"]) + 1e-12)
        rec["spending_check"] = {"candidate_wide_cost_share_of_C": mine, "parent_wide_cost_share_of_C": base, "cost_may_exceed_by": self.s["spend_cost_slack"], "passed": ok}
        if not ok:
            combo["status"] = rec["outcome"] = "accepted in gate 2; did not pass the spending check: recorded, not a parent"
            return finish(stop)
        combo["status"] = rec["outcome"] = "accepted: on the frontier"
        self.state["frontier"].append(cid)
        return finish(stop)


# --- waiting while every account is at its usage limit (2026-12-18, the Sonnet rerun) ---------------------------------

def lost_run_tokens(seed_dir: Path, known: set) -> tuple[int, list[str]]:
    """Prompt tokens booked in the ledgers of the run directories under `seed_dir` that have no result.

    Only directories count: `r*` also matches the `runs.jsonl` file next to them (before 2026-12-19 that file was
    recorded as a lost run with 0 tokens)."""
    n, dirs = 0, []
    for d in sorted(seed_dir.glob("r*")):
        if not d.is_dir() or (d / "result.json").is_file() or str(d) in known:
            continue
        try:
            ev = json.loads((d / "ledger.json").read_text()).get("events", [])
        except (OSError, ValueError):
            ev = []
        n += sum(int(e.get("prompt_tokens") or 0) for e in ev if e.get("event") == "charge")
        dirs.append(str(d))
    return n, dirs


def patient(complete: Any, log: Path, every: int, probe: Any, sleep: Any = time.sleep) -> Any:
    """The evolver's ``complete`` that pauses instead of failing when the call is given up on HTTP 429 (every account
    at its usage limit): ``wait_for_quota`` until ``probe()`` answers, then the same call again. Any other error is
    raised as before."""
    def call(messages: list[dict[str, Any]], **kw: Any) -> Any:
        while True:
            try:
                return complete(messages, **kw)
            except Exception as e:  # noqa: BLE001 - only a 429 waits; the rest is raised
                if "429" not in str(e):
                    raise
                wait_for_quota(log, "evolver", [], every, probe, sleep)
    for k in ("client", "budget"):
        if hasattr(complete, k):
            setattr(call, k, getattr(complete, k))
    return call


def archive_generations(state: dict[str, Any], keep: tuple[str, ...] = ("c0", "p0")) -> dict[str, Any]:
    """The state with every combination but ``keep`` taken out (e10s 2026-12-19: the evolver changed, the
    generations start again from pi_0 on the same C and baseline). The tokens of the removed runs, and of their
    lost runs, are added to ``archived_tokens`` so that they still count against the cap. Returns what was taken out."""
    gone = {c: v for c, v in state["combos"].items() if c not in keep}
    toks = sum(int(r["prompt_tokens"]) for c in gone.values() for rs in c["runs"].values() for r in rs if not r.get("adopted"))
    toks += sum(int(x.get("tokens_counted", 0)) for x in state.get("lost", []) if x.get("combination") not in keep)
    out = {"combos": gone, "tokens": toks, "evolver": dict(state.get("evolver", {})), "history": list(state.get("history", [])),
           "frontier": list(state.get("frontier", [])), "generation": state.get("generation", 0)}
    state["combos"] = {c: v for c, v in state["combos"].items() if c in keep}
    state["archived_tokens"] = int(state.get("archived_tokens", 0)) + toks
    for k in ("lost", "warnings", "long_replies"):
        state[k] = [x for x in state.get(k, []) if x.get("combination") in keep]
    state.update({"frontier": ["p0"], "generation": 0, "no_change": 0, "history": [], "invalid_in_a_row": 0, "stopped": "",
                  "evolver": {"calls": 0, "input_tokens": 0, "output_tokens": 0}})
    state.pop("pending", None)
    state["handoffs"] = sum(f["note"]["handoffs"] for c in state["combos"].values() for rs in c["runs"].values() for f in rs if "note" in f)
    state["handoffs_failed"] = sum(f["note"]["handoffs_failed"] for c in state["combos"].values() for rs in c["runs"].values() for f in rs if "note" in f)
    return out


def quota_exhausted(run_dirs: list[Path]) -> bool:
    """True when a run without a result gave up a call on HTTP 429: the proxy tries every account before it answers
    429, so a call given up on 429 means every account is at its limit. Runs with a result never count."""
    for d in run_dirs:
        d = Path(d)
        if (d / "result.json").is_file():
            continue
        f = d / "service_retries.jsonl"
        if not f.is_file():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("gave_up") and int(e.get("status") or 0) == 429:
                return True
    return False


def probe_model() -> bool:
    """One tiny call to the executor's model; True when it answers."""
    from adamas_unit.model import complete as _complete

    try:
        _complete([{"role": "user", "content": "reply ok"}], max_tokens=5)
        return True
    except Exception:  # noqa: BLE001 - any refusal means: not yet
        return False


def wait_for_quota(log: Path, rid: str, lost: list[str], every: int, probe: Any, sleep: Any = time.sleep) -> int:
    """Pause until ``probe()`` answers, trying once every ``every`` seconds; every step is a line in ``log``.
    Returns the number of probes. The run is then made again (same item, same group); the lost run's tokens are
    booked from its ledger as before."""
    def note(what: str, **kw: Any) -> None:
        with Path(log).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "round": rid, "event": what, **kw}) + "\n")
    note("paused", lost=lost)
    n = 0
    while True:
        sleep(every)
        n += 1
        ok = bool(probe())
        note("probe", ok=ok, n=n)
        if ok:
            note("resumed", probes=n)
            return n

