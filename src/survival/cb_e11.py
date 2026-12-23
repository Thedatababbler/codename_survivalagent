"""Evolution e11: each kind of task evolved on its own line (user decision 2026-12-22; docs/CONTEXTBENCH.md section 41).

e10's loop (``survival.cb_e10``) with one kind per line. Four lines, A-D, each its own state, frontier, proposals and
evolver history; nothing passes between them. What differs from e10:

- **one kind.** The score of a combination is the mean over its instances under both limits (W and T). Gate 1 and
  gate 2: the score more than ``gate_margin`` above the parent's, and under neither limit (the mean over the
  instances under that limit) more than ``task_drop`` below the parent's;
- **the cost by the service's token counts.** Per run its cost by the service's counts (completion tokens with the
  reasoning tokens) and the same price list; over the candidate's runs the sum of those divided by the sum of the
  program's costs may be at most ``ratio_slack`` above pi_0's ratio on the same line (its baseline runs). Checked in
  both gates; a candidate above it is not accepted;
- **instructions.** A candidate with any run that broke its task's instructions is not accepted (in both gates);
- **the trial before writing** runs with branches marked: a rewritten function with a block no tried call executed
  returns to the evolver (``survival.cb_trial.run(branches=True)``); the rule on the runs' own branches stays;
- **stops.** ``norun_patience`` generations in a row dropped before any run (a proposal not valid after its one
  return), or ``void_patience`` in a row dropped after their runs (the branch rule), stop the line; each count is
  reset by any generation of another sort. ``patience`` generations in a row that left the frontier as it was stop
  it as before; dropped generations are not counted there;
- **runs taken over.** Where the line's instances are e10s's (the same level and seed), e10s's runs of pi_0 that
  measured C and its baseline are taken over (``adopted``: not counted under the line's cap); the others are run;
- **the evolver's tokens** count under the line's cap with the runs' prompt tokens.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from survival import cb_e10 as E10
from survival import cost as COST

SETTINGS: dict[str, Any] = {**E10.SETTINGS, "ratio_slack": 0.10, "norun_patience": 4, "void_patience": 2, "invalid_patience": 10 ** 6,
                            "max_tokens": 150_000_000}


def server_cost(run_dir: Path, prices: Any) -> float | None:
    """A run's cost by the service's token counts (completion tokens with the reasoning tokens), same price list."""
    try:
        r = json.loads((run_dir / "result.json").read_text())
        ev = json.loads((run_dir / "ledger.json").read_text())["events"]
    except (OSError, ValueError, KeyError):
        return None
    models = r.get("models") or {}
    by_role = (r.get("cost") or {}).get("by_role") or {}
    tot = 0.0
    for e in ev:
        if e.get("event") != "charge":
            continue
        acc = str(e.get("account") or "executor")
        m = (by_role.get(acc) or {}).get("model") or models.get(acc) or models.get("executor")
        tot += prices.cost(m, int(e.get("prompt_tokens") or 0), int(e.get("completion_tokens") or 0))
    return round(float(COST.shown(tot)), 1)                # the unit of the program's costs (2026-12-23: was the price list's inner unit, 10,000 times larger)


def system_prompt(interface: str, s: dict[str, Any], kind: str, names: str) -> str:
    base = E10.system_prompt(interface, s)
    head, rest = base.split("## How a new combination is judged", 1)
    tail = rest[rest.index("Rewrite one or two of the five functions"):]
    judged = f"""## How a new combination is judged

There is one kind of task, {kind}. Every instance is run under two cost limits: W, {s["tiers"]["W"]} times its C, and T,
{s["tiers"]["T"]} times its C, where C is the mean cost of two runs of the first parent on that instance under a limit they
never reached. A task is the kind (with a number where the kind has two sizes) under one limit: {names}. Each run has an
instance I<n>; the parent has two runs of each instance under each limit. An instance's figure is the mean of its runs;
a limit's figure is the mean over the instances under it; the score of a combination is the mean over its instances
under both limits. First the new combination runs every instance under both limits once: its score must be more than
{s["gate_margin"]} above the parent's, and under neither limit may its figure be more than {s["task_drop"]} below the parent's. Then it
runs every instance under both limits once more: its runs of both rounds together must still meet the same two
conditions. In both rounds two more conditions hold: no run of the combination may break its task's instructions;
and the cost of its runs counted with the service's token counts (output tokens with the reasoning tokens) divided by
their cost counted as in the figures above may be at most {s["ratio_slack"]} above the same ratio of the first parent's runs.
Then the cost of its W runs, each as a share of its instance's C and the shares averaged, must not be more than
{s["spend_cost_slack"]:.0%} above the parent's. Only then it becomes the parent.
Before a proposal is written, each rewritten function is run on recorded calls of earlier runs: a function that fails
the checks of a run there, or that has a branch (a block of an `if`, `elif` or `else`, or a side of a conditional
expression) that none of those calls executes, returns the proposal once. A function that differs from the first
parent's and has a branch that no call in the combination's own runs executes makes the generation void: the
combination is not judged and is no parent. A side of a conditional expression that is a plain literal (a constant
such as None, True, False, a number or a string; an empty [], {{}} or (); set(), list(), dict(), tuple() or frozenset()
with no arguments) need not run.

"""
    return head.replace("There are four kinds of task", "There is one kind of task") + judged + tail


class E11(E10.E10):
    def __init__(self, out: Path, *, kind: str, adopt_from: Path | None = None, adopt_rounds: Path | None = None, **kw: Any):
        """``adopt_from``: e10s's state file; its runs of pi_0 (``c0``, ``p0``) on this line's instances are taken over.
        ``adopt_rounds``: where e10s's run directories are (for their cost by the service's counts)."""
        kw["settings"] = {**SETTINGS, **kw["settings"], "kinds": [kind]}
        self.kind = kind
        super().__init__(out, **kw)
        st = self.state
        if adopt_from is not None and "adopted_from" not in st:
            old = json.loads(Path(adopt_from).read_text())
            keys = set(self.labels()) | {f"{x['level']}:{seed}" for x in self.cal.values() for seed in x["seeds"]}
            took = 0
            for cid, pref in (("c0", "c0"), ("p0", "p0")):
                for k, rs in (old["combos"].get(cid) or {}).get("runs", {}).items():
                    if k not in keys:
                        continue
                    lvl, seed = k.split(":")
                    d = Path(adopt_rounds or "") / f"{Path(adopt_from).parent.name}-{pref}-{lvl}-s{seed}"
                    st["combos"][cid]["runs"][k] = [{**r, "adopted": True, "adopted_round": d.name,
                                                     "server_cost": server_cost(d / r["run"], self.prices)} for r in rs]
                    took += len(rs)
            st["adopted_from"] = {"state": str(adopt_from), "runs": took}
        self.system = system_prompt(self.interface, self.s, kind, ", ".join(sorted(self.sel)))
        self.save()

    # ------------------------------------------------------------------ figures
    def figures(self, r: dict[str, Any]) -> dict[str, Any]:
        f = E10.figures(r)
        if "server_cost" in r:                             # a made-up record of the positive control carries its own
            f["server_cost"] = r["server_cost"]
            return f
        d = (E10.RUN_ROOT[0] / r["round"] / r["run"]) if E10.RUN_ROOT else None
        f["server_cost"] = server_cost(d, self.prices) if d is not None else None
        return f

    def used_tokens(self) -> int:
        """Runs' prompt tokens and the evolver's tokens, less what was used before the restart of 2026-12-23
        (``reset_tokens``: the user's decision, the earlier use is not counted)."""
        ev = self.state.get("evolver") or {}
        return super().used_tokens() + int(ev.get("input_tokens", 0)) + int(ev.get("output_tokens", 0)) - int(self.state.get("reset_tokens", 0))

    def sel_runs(self, cid: str, reps: int | None = None) -> list[dict[str, Any]]:
        out = []
        for t in self.tasks:
            for rs in self.runs(cid, self.spec[t]["level"]).values():
                out += rs[:reps]
        return out

    def ratio(self, cid: str, reps: int | None = None) -> float | None:
        rs = self.sel_runs(cid, reps)
        if not rs or any(r.get("server_cost") is None or not r.get("cost") for r in rs):
            return None
        return round(sum(r["server_cost"] for r in rs) / sum(r["cost"] for r in rs), 4)

    def tier_means(self, cid: str, reps: int | None = None) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for tier in self.s["tiers"]:
            ms = [self.item_means(cid, t, reps) for t in self.tasks if self.spec[t]["tier"] == tier]
            out[tier] = None if not ms or any(m is None for m in ms) else sum(v for m in ms for v in m) / sum(len(m) for m in ms)  # type: ignore[union-attr]
        return out

    def judged(self, cid: str, parent: str, reps: int | None = None) -> dict[str, Any]:  # type: ignore[override]
        s = self.s
        c, p = self.kind_means(cid, reps)[self.kind], self.kind_means(parent)[self.kind]
        tc, tp = self.tier_means(cid, reps), self.tier_means(parent)
        rnd = lambda d: {k: None if v is None else round(v, 4) for k, v in d.items()}  # noqa: E731
        rc, r0 = self.ratio(cid, reps), self.ratio("p0")
        broke = sum(1 for r in self.sel_runs(cid, reps) if r["compliance"].get("violation"))
        out = {"task_means": rnd(self.task_means(cid, reps)), "parent_task_means": rnd(self.task_means(parent)), "tier_means": rnd(tc),
               "parent_tier_means": rnd(tp), "server_over_program": rc, "pi0_server_over_program": r0, "runs_breaking_instructions": broke}
        if c is None or p is None or any(v is None for v in [*tc.values(), *tp.values()]):
            return {**out, "score_improvement": None, "tiers_below_parent": [], "ratio_ok": False, "met": False}
        below = [t for t in s["tiers"] if tc[t] < tp[t] - s["task_drop"] - 1e-12]                  # type: ignore[operator]
        ratio_ok = bool(rc is not None and r0 is not None and rc <= r0 + s["ratio_slack"] + 1e-12)
        return {**out, "score": round(c, 4), "parent_score": round(p, 4), "score_improvement": round(c - p, 4), "tiers_below_parent": below,
                "ratio_ok": ratio_ok, "met": bool(c - p > s["gate_margin"] + 1e-12 and not below and ratio_ok and not broke)}

    def baseline(self, adopt: dict[str, list[dict[str, Any]]] | None = None) -> dict[str, Any]:  # type: ignore[override]
        out = super().baseline(adopt)
        if not out.get("stopped"):
            self.state["baseline"].update({"tier_means": self.tier_means("p0"), "server_over_program": self.ratio("p0")})
            self.save()
            out.update({"tier_means": self.state["baseline"]["tier_means"], "server_over_program": self.state["baseline"]["server_over_program"]})
        return out

    # ------------------------------------------------------------------ one generation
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
            if never:
                if cid in self.state["frontier"]:
                    self.state["frontier"].remove(cid)
                rec["outcome_before_the_branch_rule"] = rec.get("outcome")
                combo["status"] = rec["outcome"] = ("dropped: in functions that differ from the first parent's, blocks no call of the runs executed: "
                                                    + "; ".join(f"{fn}: {', '.join(v)}" for fn, v in never.items()))
            return ""

        def why_not(j: dict[str, Any]) -> str:
            imp = j["score_improvement"]
            return (f"score {'?' if imp is None else format(imp, '+.3f')} against the parent, needed above {self.s['gate_margin']}; "
                    f"limits more than {self.s['task_drop']} below the parent: {', '.join(j['tiers_below_parent']) or 'none'}; "
                    f"server/program cost {j['server_over_program']} against pi_0's {j['pi0_server_over_program']} (+{self.s['ratio_slack']} allowed); "
                    f"runs breaking the task's instructions: {j['runs_breaking_instructions']}")
        stop = self.batches(cid, tasks, target=1)
        j = self.judged(cid, parent, reps=1)
        rec["gate1"] = {"scores": {t: {k: v[:1] for k, v in self.scores(cid, t).items()} for t in tasks}, **j, "passed": bool(full(1) and j["met"])}
        rec["gate1"].pop("met")
        if stop and not full(1):
            combo["status"] = "stopped in gate 1"
            return finish(stop)
        if not rec["gate1"]["passed"]:
            combo["status"] = rec["outcome"] = "eliminated in gate 1 (" + why_not(j) + ")"
            return finish(stop)
        combo["status"] = "gate 2"
        stop = stop or self.batches(cid, tasks, target=2)
        j = self.judged(cid, parent, reps=2)
        rec["gate2"] = {"scores": {t: self.scores(cid, t) for t in tasks}, **j, "accepted": bool(full(2) and j["met"])}
        rec["gate2"].pop("met")
        if stop and not full(2):
            combo["status"] = "stopped in gate 2"
            return finish(stop)
        if not rec["gate2"]["accepted"]:
            combo["status"] = rec["outcome"] = "not accepted in gate 2 (" + why_not(j) + ")"
            return finish(stop)
        mine, base = self.wide_cost(cid), self.wide_cost(parent)
        ok = bool(mine is not None and base is not None and mine <= base * (1 + self.s["spend_cost_slack"]) + 1e-12)
        rec["spending_check"] = {"candidate_wide_cost_share_of_C": mine, "parent_wide_cost_share_of_C": base, "cost_may_exceed_by": self.s["spend_cost_slack"], "passed": ok}
        if not ok:
            combo["status"] = rec["outcome"] = "accepted in gate 2; did not pass the spending check: recorded, not a parent"
            return finish(stop)
        combo["status"] = rec["outcome"] = "accepted: on the frontier"
        self.state["frontier"].append(cid)
        return finish(stop)

    def generation(self) -> dict[str, Any]:
        rec = super().generation()
        st = self.state
        if st.get("pending"):                              # stopped inside the generation; counted when it is taken up
            return rec
        out = str(rec.get("outcome", ""))
        norun = out.startswith("dropped: the proposal was not valid")
        void = out.startswith("dropped: in functions")
        st["norun_in_a_row"] = st.get("norun_in_a_row", 0) + 1 if norun else 0
        st["void_in_a_row"] = st.get("void_in_a_row", 0) + 1 if void else 0
        if not st["stopped"]:
            if st["norun_in_a_row"] >= self.s["norun_patience"]:
                st["stopped"] = f"{self.s['norun_patience']} generations in a row were dropped before any run"
            elif st["void_in_a_row"] >= self.s["void_patience"]:
                st["stopped"] = f"{self.s['void_patience']} generations in a row were dropped after their runs (blocks no call executed)"
            if st["stopped"]:
                rec["stopped"] = st["stopped"]
                (self.out / "generations" / rec["generation"] / "generation.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        self.save()
        return rec


def restart(state: dict[str, Any], used_before: int) -> dict[str, Any]:
    """The restart of 2026-12-23 (user decision; the gates of the first start were judged with a server/program ratio
    10,000 times too large): every generation is taken out (``survival.cb_e10.archive_generations``), C and pi_0's
    baseline are kept, and nothing used so far is counted under the line's cap (``reset_tokens``). ``used_before``:
    the line's ``used_tokens()`` before. Returns what was taken out."""
    gone = E10.archive_generations(state)
    state["archived_tokens"] = 0
    state["restarts"] = [*state.get("restarts", []), {"used_before": int(used_before), "archived_run_tokens": int(gone["tokens"]),
                                                       "why": "gates judged with the server/program ratio 10,000 times too large; all generations void (user decision 2026-12-23)"}]
    state["norun_in_a_row"] = state["void_in_a_row"] = 0
    state.pop("warnings", None)
    return gone
