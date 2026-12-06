"""Evolution e7: ContextBench under hard limits (user decisions 2026-12-04 and 2026-12-05;
docs/survival_local_handoff.md sections 14-16, docs/CONTEXTBENCH.md section 31.15).

What evolves: the five policy functions of one combination, at most two per generation, each proposal tried on
recorded calls before it is written (as in e6). The first parent is the fixed group ``both`` with the corrected
handoff trigger (``configs/cb_skills_both``).

Every selection run has three hard limits, set per task: on cost, on the number of compactions and on the number of
handoffs. When the cost limit is used up no further operation is delivered and the run is graded as it is.

Two selection tasks, T1 and T2 (two levels of one family). A combination's score is the mean of its two task means.

1. gate 1: the candidate runs every instance of both tasks once. Its score must be more than ``gate_margin`` above
   the parent's, and on neither task may its mean be more than ``task_drop`` below the parent's;
2. gate 2: every instance once more; its runs of both rounds together must still meet the two conditions;
3. the spending check: one run of another task (T3) without a cost limit. Its score there must not be more than
   ``spend_drop`` below the parent's, and its cost not above the parent's. Only then it is on the frontier (the next
   parent); otherwise it is kept in the record, marked, and is no parent.

Before any generation the parent has ``baseline_reps`` runs of every selection instance (runs made before e7 under
the same limits can be taken over: ``adopt``) and one run of T3; the evolution starts only when its mean on each
selection task is within ``start_low`` .. ``start_high``.

It stops: after ``patience`` generations in a row that leave the frontier as it was; on a void run; on any breach
warning; on a reply longer than what was reserved for it under a cost limit; when more than ``fallback_share`` of
the function calls of a batch fell back to pi_0; when more than half of the handoffs of the evolution so far (at
least ``handoff_min``) have failed; on a run the grader could not grade from snapshots; when a batch stopped for a
reason of its own; when the token cap of the evolution is reached.

Running the instances and asking the evolver are the caller's, as in e6: the positive control drives the whole loop
without quota. Nothing here reads an instance, an answer or a seed's content.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from survival import cb_e6 as E6
from survival import cb_evolve as EVO
from survival import cb_policy as POLICY
from survival import cost as COST
from survival import interface_doc as DOC
from survival.skills import load_skillset

FUNCTIONS = EVO.UNIFIED
DOCS = E6.DOCS
TASKS = ("T1", "T2")
SETTINGS: dict[str, Any] = {
    # per task: family, level, seeds, cost_limit, max_folds, max_handoffs, token_cap (of one run), none_mean (the mean
    # of the group without management under the same limits: for the share of the gap closed)
    "tasks": {},
    "spend": {},                      # the task of the spending check: family, level, seeds (one), token_cap, expect_tokens; no limits
    "baseline_reps": 2, "gate_margin": 0.05, "task_drop": 0.05, "spend_drop": 0.05, "start_low": 0.2, "start_high": 0.85, "patience": 5,
    "fallback_share": 0.20, "handoff_min": 4, "max_tokens": 65_000_000,
}


def check_settings(s: dict[str, Any]) -> None:
    """e7 never touches the test level, a test seed or a probe seed; every selection task has its three limits."""
    if set(s["tasks"]) != set(TASKS):
        raise ValueError("e7 has exactly the two selection tasks T1 and T2")
    limited = [s["tasks"][t] for t in TASKS]
    specs = [*limited, s["spend"]]
    levels = [x["level"] for x in specs]
    seeds = {int(v) for x in specs for v in x["seeds"]}
    if set(levels) & set(E6.FORBIDDEN_USE["levels"]) or any(v >= E6.FORBIDDEN_USE["seed_from"] for v in seeds):
        raise ValueError("e7 may not use K8-C60 or a seed from 2001 up (the test's; the probes' 3001-3002 among them)")
    if len(set(levels)) != len(levels):
        raise ValueError("the levels of e7's tasks must differ (runs are kept by level and seed)")
    for x in limited:
        if not (x.get("cost_limit", 0) > 0 and x.get("max_folds", 0) > 0 and x.get("max_handoffs", 0) > 0):
            raise ValueError(f"{x['level']}: a selection task of e7 needs a cost limit, a fold limit and a handoff limit")
    if s["spend"].get("cost_limit"):
        raise ValueError("the spending check runs without a cost limit")
    for x in specs:
        if not (x.get("token_cap", 0) > 0 and x.get("expect_tokens", 0) > 0):
            raise ValueError(f"{x['level']}: a task of e7 needs a token cap and the tokens a run is expected to use")


def curve(trace: list[list], total_ops: int, limit: float) -> list[float]:
    """The share of the cost limit used when each tenth of the operations had been delivered; the tenths the run
    never reached are left out."""
    out = []
    for k in range(1, 11):
        upto = [c for ops, c in trace if ops <= total_ops * k / 10]
        if not upto or (trace and max(o for o, _ in trace) < total_ops * (k - 1) / 10):
            break
        out.append(round(upto[-1] / limit, 3))
    return out


def system_prompt(interface: str, s: dict[str, Any]) -> str:
    """e6's prompt with the judging of e7 and the figures of a run under limits."""
    base = E6.system_prompt(interface, {"gate1_margin": 0, "seed_drop": 0, "check_floor": 0})
    head, rest = base.split("## How a new combination is judged", 1)
    tail = rest[rest.index("Rewrite one or two of the five functions"):]
    more = ("Every run of T1 and T2 has three hard limits (cost, compactions, handoffs; the figures are above); a run of T3 has none. Per run the note also "
            "gives: the operations delivered and those never delivered; the share of the cost limit used when each tenth of the "
            "operations had been delivered; the compactions and the handoffs used, with their limits; the failed handoffs; the "
            "sub-agents' share of the run's cost; the calls the cost limit refused.\n\n")
    judged = f"""## How a new combination is judged

There are two selection tasks, T1 and T2 (two sizes of one kind of task). Each run has an instance I<n>; the parent
has two runs of each instance. The score of a combination is the mean of its two task means (a task's mean is taken
over its runs). First the new combination runs every instance of both tasks once: its score must be more than {s["gate_margin"]}
above the parent's, and on neither task may its mean be more than {s["task_drop"]} below the parent's. Then it runs every
instance once more: its runs of both rounds together must still meet the same two conditions. A combination that
does then runs one instance of a task of another kind, T3, once and without a cost limit (the parent has such a
run): its score there must not be more than {s["spend_drop"]} below the parent's, and the cost of that run must not be above
the cost of the parent's. Only then it becomes the parent. A combination whose runs break their task's
instructions more often than the parent's is discarded whatever it scores.

"""
    return head + more + judged + tail


def figures(r: dict[str, Any]) -> dict[str, Any]:
    """e6's figures of a run and those of the limits: numbers and fixed words only."""
    f = E6.figures(r)
    k, ho = r.get("constraints") or {}, r.get("handoff") or {}
    cost = r.get("cost") or {}
    total = cost.get("total") or 0
    sub = ((cost.get("by_role") or {}).get("subagent") or {}).get("cost", 0)
    refused = k.get("refused") or []
    limit = k.get("cost_limit") or 0
    f["note"].update({
        "operations_delivered": r["ops_delivered"], "operations_not_delivered": r["ops_total"] - r["ops_delivered"],
        "cost_limit": limit or None, "cost_limit_used_up": bool(k.get("cost_exhausted")),
        "cost_share_at_each_tenth_of_operations": curve(r.get("cost_trace") or [], r["ops_total"], limit) if limit else [],
        "compactions_limit": k.get("max_folds"), "handoffs_limit": k.get("max_handoffs"),
        "handoffs": ho.get("handoffs", 0), "handoffs_failed": ho.get("handoffs_failed", 0),
        "subagent_cost_share": round(sub / total, 4) if total else 0.0,
        "calls_refused_by_cost_limit": int(k.get("summaries_refused") or 0) + sum(1 for x in refused if "cost limit" in str(x.get("why", ""))),
        "requests_refused_by_a_count_limit": sum(1 for x in refused if "cost limit" not in str(x.get("why", ""))),
        "replies_longer_than_reserved": int(k.get("replies_over_reservation") or 0)})
    f["delivered"], f["ops_total"] = r["ops_delivered"], r["ops_total"]
    return f


def build_note(runs: dict[str, list[dict[str, Any]]], labels: dict[str, str]) -> str:
    """``runs``: {"level:seed": [figures]}; ``labels``: {"level:seed": "T1-I2"}. No task, level or seed is named."""
    head = ["| run | score | delivered / not | cost / limit | used up | compactions / limit | handoffs (failed) / limit | sub-agents' cost share | "
            "refused by cost limit | roll-backs | kept at re-summary min | fell back | broke task instructions |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    full = {}
    for key in sorted((k for k in runs if k in labels), key=lambda k: labels[k]):
        for i, r in enumerate(runs[key]):
            n = r["note"]
            lab = f"{labels[key]}-R{i + 1}"
            full[lab] = n
            kept = "-" if n["kept_at_resummary_min"] is None else f"{n['kept_at_resummary_min']:.2f}"
            head.append(f"| {lab} | {n['score']:.3f} | {n['operations_delivered']} / {n['operations_not_delivered']} | {n['cost']} / {n['cost_limit']} | "
                        f"{'yes' if n['cost_limit_used_up'] else 'no'} | {n['compactions']} / {n['compactions_limit']} | "
                        f"{n['handoffs']} ({n['handoffs_failed']}) / {n['handoffs_limit']} | {n['subagent_cost_share']:.3f} | {n['calls_refused_by_cost_limit']} | "
                        f"{n['rollbacks']} | {kept} | {n['fell_back_to_baseline']} | {'yes' if n['broke_task_instructions'] else 'no'} |")
    return "\n".join(["T<n> is a task (T3: the one run without a cost limit), I<n> an instance, R<n> a run of it. Cost is in the unit of the price list.", "",
                      *head, "", "### Every figure of every run", "```json", json.dumps(full, separators=(",", ":")), "```"])


class E7(E6.E6):
    def __init__(self, out: Path, *, run_batch: E6.RunBatch, complete: E6.Complete, parent_skills: Path, prices: COST.Prices,
                 models: dict[str, Any], limits: dict[str, Any], settings: dict[str, Any], log: Callable[[str], None] = print,
                 trial: Callable[[str, dict[str, str], list[str]], list[str]] | None = None):
        self.out, self.run_batch, self.complete, self.log = Path(out), run_batch, complete, log
        self.trial = trial
        self.s = {**SETTINGS, **settings}
        check_settings(self.s)
        self.spec = {**{t: self.s["tasks"][t] for t in TASKS}, "T3": self.s["spend"]}
        self.prices, self.earlier = prices, []
        of = lambda key: "; ".join([*(f"{t}: {self.spec[t][key]}" for t in TASKS), "T3: none"])  # noqa: E731
        lim = {**limits, "cost_limit": "by task -- " + of("cost_limit"), "max_folds": "by task -- " + of("max_folds"),
               "max_handoffs": "by task -- " + of("max_handoffs")}
        self.interface = DOC.text("stream", prices=prices.public(sorted({v for k, v in models.items() if k != "subagent_models"} | set((models.get("subagent_models") or {}).values()))),
                                  unit=prices.unit, models=models, limits=lim)
        bad = DOC.advice_problems(self.interface)
        if bad:
            raise ValueError("the interface description holds advice: " + bad[0])
        self.system = system_prompt(self.interface, self.s)
        self.out.mkdir(parents=True, exist_ok=True)
        self.state_file = self.out / "state.json"
        if self.state_file.is_file():
            self.state = json.loads(self.state_file.read_text(encoding="utf-8"))
            COST.same_list(self.state["prices"], prices, str(self.state_file))
        else:
            self.state = {"prices": prices.sha256, "settings": self.s, "combos": {}, "frontier": [], "generation": 0, "no_change": 0,
                          "history": [], "caps": {x["level"]: int(x["token_cap"]) for x in self.spec.values()},
                          "evolver": {"calls": 0, "input_tokens": 0, "output_tokens": 0}, "stopped": "", "handoffs": 0, "handoffs_failed": 0}
            dst = self.skills_dir("p0")
            if not dst.is_dir():
                shutil.copytree(parent_skills, dst)
            POLICY.functions_of(load_skillset(dst))
            self.state["combos"]["p0"] = {"parent": None, "generation": 0, "runs": {}, "changed": [], "status": "parent"}
            self.state["frontier"] = ["p0"]
            self.save()

    def used_tokens(self) -> int:
        """Prompt tokens of e7's own runs; runs taken over from before e7 were paid for there."""
        return sum(r["prompt_tokens"] for c in self.state["combos"].values() for rs in c["runs"].values() for r in rs if not r.get("adopted"))

    # ------------------------------------------------------------------ figures of a combination
    def labels(self) -> dict[str, str]:
        return {f"{x['level']}:{seed}": f"{t}-I{i + 1}" for t, x in self.spec.items() for i, seed in enumerate(x["seeds"])}

    def task_mean(self, cid: str, task: str) -> float | None:
        return self.mean(cid, self.spec[task]["level"])

    def task_means(self, cid: str) -> dict[str, float | None]:
        return {t: self.task_mean(cid, t) for t in TASKS}

    def scores(self, cid: str, task: str) -> dict[str, list[float]]:
        x = self.spec[task]
        rs = self.runs(cid, x["level"])
        return {f"I{i + 1}": [round(r["reward"], 4) for r in rs.get(seed, [])] for i, seed in enumerate(x["seeds"])}

    def gap_closed(self, cid: str) -> dict[str, float | None]:
        """Per selection task: (mean - the group without management) / (1 - that group), under the same limits."""
        out = {}
        for t in TASKS:
            m, none = self.task_mean(cid, t), self.spec[t].get("none_mean")
            out[t] = None if m is None or none is None or none >= 1.0 else round((m - none) / (1.0 - none), 4)
        return out

    def judged(self, cid: str, parent: str) -> dict[str, Any]:
        """The two conditions of a gate on all runs the candidate has so far."""
        s = self.s
        c, p = self.task_means(cid), self.task_means(parent)
        if any(v is None for v in [*c.values(), *p.values()]):
            return {"task_means": c, "parent_task_means": p, "score_improvement": None, "tasks_below_parent": [], "met": False}
        gain = sum(c.values()) / len(c) - sum(p.values()) / len(p)
        below = [t for t in TASKS if c[t] < p[t] - s["task_drop"] - 1e-12]
        return {"task_means": {t: round(v, 4) for t, v in c.items()}, "parent_task_means": {t: round(v, 4) for t, v in p.items()},
                "score": round(sum(c.values()) / len(c), 4), "parent_score": round(sum(p.values()) / len(p), 4),
                "score_improvement": round(gain, 4), "tasks_below_parent": below, "met": bool(gain > s["gate_margin"] + 1e-12 and not below)}

    # ------------------------------------------------------------------ running
    def expect(self, level: str) -> int:
        """About what one run of a level uses in prompt tokens: 1.15 x the largest run of it so far in this evolution;
        before any, the figure of the settings (``expect_tokens``: calls x mean context, from the calibrations)."""
        seen = [r["prompt_tokens"] for c in self.state["combos"].values() for k, rs in c["runs"].items() if k.split(":")[0] == level for r in rs]
        spec = next(x for x in self.spec.values() if x["level"] == level)
        if spec.get("cost_limit"):                       # under a cost limit a run's size is bounded by the limit: the largest seen, with a margin
            return int(1.15 * max(seen)) if seen else int(spec["expect_tokens"])
        return max([int(spec["expect_tokens"]), *(int(1.15 * x) for x in seen)])     # without one a candidate can use more than its parent

    def batches(self, cid: str, tasks: list[str]) -> str:
        """One run per instance of each named task, the tasks side by side; why the evolution must stop ('' when it
        need not)."""
        est = {t: self.expect(self.spec[t]["level"]) * len(self.spec[t]["seeds"]) for t in tasks}
        need = sum(est.values())
        left = self.s["max_tokens"] - self.used_tokens()
        self.log("ESTIMATE " + json.dumps({"combination": cid, "tasks": tasks, "prompt_tokens_expected": est, "used": self.used_tokens(),
                                           "cap": self.s["max_tokens"], "left": left}))
        if left < need:
            return (f"token cap of the evolution: {self.used_tokens()} of {self.s['max_tokens']} used, {left} left; this batch is expected to "
                    f"use about {need}")
        share = {t: int(left * est[t] / need) for t in tasks}      # the tasks of a batch divide what is left: the cap holds strictly

        def one(t: str) -> tuple[list[dict[str, Any]], str]:
            x = self.spec[t]
            return self.run_batch(cid, self.skills_dir(cid), x["family"], x["level"], list(x["seeds"]), self.cap(x["level"]), share[t])
        with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
            got = list(pool.map(one, tasks))
        stop = ""
        for t, (results, why) in zip(tasks, got):
            figs = [figures(r) for r in results]
            c = self.state["combos"][cid]["runs"]
            for f in figs:
                c.setdefault(f"{f['level']}:{f['seed']}", []).append(f)
            self.state["handoffs"] += sum(f["note"]["handoffs"] for f in figs)
            self.state["handoffs_failed"] += sum(f["note"]["handoffs_failed"] for f in figs)
            self.save()
            over = next((f for f in figs if f["note"].get("replies_longer_than_reserved")), None)
            stop = stop or why or (f"run {over['run']}: a reply longer than what was reserved under the cost limit" if over else "") \
                or self.stop_reason(figs, expected=len(self.spec[t]["seeds"]))
        return stop

    # ------------------------------------------------------------------ the baseline
    def baseline(self, adopt: dict[str, list[dict[str, Any]]] | None = None) -> dict[str, Any]:  # type: ignore[override]
        """The parent on every instance of both selection tasks, ``baseline_reps`` times, and once on the task of
        the spending check; the start condition. ``adopt``: {level: [result.json dicts]} -- runs of the parent made
        before e7 under the same limits, taken over once (at most one per instance; not counted in e7's tokens)."""
        s = self.s
        runs = self.state["combos"]["p0"]["runs"]
        if adopt and not self.state.get("adopted"):
            taken = []
            for t in TASKS:
                x = self.spec[t]
                for r in adopt.get(x["level"], []):
                    k = r.get("constraints") or {}
                    key = f"{r['level']}:{r['seed']}"
                    if (r["family"], r["level"]) != (x["family"], x["level"]) or r["seed"] not in x["seeds"] or key in runs:
                        continue
                    if (k.get("cost_limit"), k.get("max_folds"), k.get("max_handoffs")) != (x["cost_limit"], x["max_folds"], x["max_handoffs"]):
                        raise ValueError(f"run {r['run']} was not made under the limits of {t}: it cannot be taken over")
                    f = figures(r)
                    if f["void"] or f["warning"] or f["critical"] or not f["usable"] or f["note"]["replies_longer_than_reserved"]:
                        raise ValueError(f"run {r['run']} is not a clean run: it cannot be taken over")
                    runs[key] = [{**f, "adopted": True}]
                    taken.append(r["run"])
            self.state["adopted"] = taken
            self.save()
        why = ""
        for _ in range(s["baseline_reps"]):
            todo = [t for t in TASKS if any(len(self.runs("p0", self.spec[t]["level"]).get(seed, [])) < s["baseline_reps"] for seed in self.spec[t]["seeds"])]
            if not todo:
                break
            why = self.batches("p0", todo)
            if why:
                break
        means = self.task_means("p0")
        if not why:
            out_of = [t for t in TASKS if means[t] is None or not (s["start_low"] <= means[t] <= s["start_high"])]
            if out_of:
                why = (f"the parent's mean on {', '.join(out_of)} is outside {s['start_low']} .. {s['start_high']} "
                       f"({', '.join(f'{t} {means[t]:.3f}' for t in TASKS if means[t] is not None)}): the evolution does not start")
        if not why and self.s.get("spend_baseline", True) and not self.runs("p0", self.spec["T3"]["level"]):
            why = self.batches("p0", ["T3"])                 # the parent's run of the spending check: what later ones are set against
        self.state["baseline"] = {"task_means": means, "scores": {t: self.scores("p0", t) for t in TASKS}, "gap_closed": self.gap_closed("p0"),
                                  "spending_check": self.spend("p0"), "adopted_runs": self.state.get("adopted") or []}
        self.state["stopped"] = why
        self.save()
        return {**self.state["baseline"], "stopped": why}

    def spend(self, cid: str) -> dict[str, Any] | None:
        """The figures of a combination's run of the spending check (the mean when it has more than one)."""
        rs = [r for v in self.runs(cid, self.spec["T3"]["level"]).values() for r in v]
        if not rs:
            return None
        return {"score": round(sum(r["reward"] for r in rs) / len(rs), 4), "cost": round(sum(r["cost"] or 0 for r in rs) / len(rs), 2),
                "prompt_tokens": int(sum(r["prompt_tokens"] for r in rs) / len(rs)), "compactions": sum(r["note"]["compactions"] for r in rs),
                "handoffs": sum(r["note"]["handoffs"] for r in rs), "ended": rs[0]["note"]["ended"]}

    # ------------------------------------------------------------------ one generation
    def shown_history(self) -> list[dict[str, Any]]:
        """Earlier proposals as the evolver reads them (instances by their labels only)."""
        return [{k: h[k] for k in ("generation", "parent", "changed", "prediction", "analysis", "gate1", "gate2", "spending_check", "outcome") if k in h}
                for h in self.state["history"]]

    def generation(self) -> dict[str, Any]:
        s, st = self.s, self.state
        st["generation"] += 1
        g = st["generation"]
        cid, parent = f"g{g:02d}", st["frontier"][-1]
        gdir = self.out / "generations" / cid
        gdir.mkdir(parents=True, exist_ok=True)
        texts = {n: (self.skills_dir(parent) / n / "SKILL.md").read_text(encoding="utf-8") for n in load_skillset(self.skills_dir(parent)).texts()}
        note = build_note(st["combos"][parent]["runs"], self.labels())
        (gdir / "note.md").write_text(note, encoding="utf-8")
        prop = EVO.propose(self.complete, texts, note, self.shown_history(), system=self.system, functions=FUNCTIONS,
                           trial=None if self.trial is None else (lambda src, ch: self.trial(parent, src, ch)))
        (gdir / "evolver_request.md").write_text(self.system + "\n\n=====\n\n" + prop["request"], encoding="utf-8")
        for i, reply in enumerate(prop["replies"]):
            (gdir / f"evolver_reply_{i + 1}.txt").write_text(reply, encoding="utf-8")
        ev = st["evolver"]
        ev["calls"] += len(prop["replies"])
        ev["input_tokens"] += prop["tokens"]["prompt"]
        ev["output_tokens"] += prop["tokens"]["completion"]
        rec: dict[str, Any] = {"generation": cid, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "parent": parent,
                               "changed": prop["functions"], "prediction": prop["prediction"], "analysis": prop["analysis"], "tries": prop["tries"],
                               "frontier_before": list(st["frontier"])}
        stop = ""
        if not prop["rewrites"]:
            rec["outcome"] = "dropped: the proposal was not valid after it was returned once"
        else:
            shutil.copytree(self.skills_dir(parent), self.skills_dir(cid))
            for doc, text in prop["rewrites"].items():
                (self.skills_dir(cid) / doc / "SKILL.md").write_text(text, encoding="utf-8")
            rec["functions"] = {n: EVO.current_functions({d: (self.skills_dir(cid) / d / "SKILL.md").read_text() for d in DOCS}, FUNCTIONS)[n]
                                for n in prop["functions"]}
            st["combos"][cid] = {"parent": parent, "generation": g, "runs": {}, "changed": prop["functions"], "status": "gate 1"}
            self.save()
            stop = self.evaluate(cid, parent, rec)
            rec["gap_closed"] = {"candidate": self.gap_closed(cid), "parent": self.gap_closed(parent)}
        st["no_change"] = 0 if st["frontier"] != rec["frontier_before"] else st["no_change"] + 1
        rec["frontier_after"] = list(st["frontier"])
        rec["tokens_used_so_far"] = self.used_tokens()
        st["history"].append(rec)
        if not stop and st["no_change"] >= s["patience"]:
            stop = f"{s['patience']} generations in a row left the frontier as it was"
        st["stopped"] = stop
        self.save()
        (gdir / "generation.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        return rec

    def totals(self, cid: str) -> dict[str, Any]:
        rs = [r for v in self.state["combos"][cid]["runs"].values() for r in v]
        return {"cost": round(sum((r["cost"] or 0) for r in rs), 2), "tokens": sum(r["tokens"] for r in rs),
                "operations_delivered": sum(r["note"]["operations_delivered"] for r in rs),
                "operations_not_delivered": sum(r["note"]["operations_not_delivered"] for r in rs),
                "compactions": sum(r["note"]["compactions"] for r in rs), "handoffs": sum(r["note"]["handoffs"] for r in rs),
                "handoffs_failed": sum(r["note"]["handoffs_failed"] for r in rs), "fell_back": sum(r["note"]["fell_back_to_baseline"] for r in rs),
                "calls_refused_by_cost_limit": sum(r["note"]["calls_refused_by_cost_limit"] for r in rs),
                "runs_that_used_up_the_cost_limit": sum(1 for r in rs if r["note"]["cost_limit_used_up"]), "runs": len(rs)}

    def evaluate(self, cid: str, parent: str, rec: dict[str, Any]) -> str:
        combo = self.state["combos"][cid]
        n_each = sum(len(self.spec[t]["seeds"]) for t in TASKS)
        have = lambda: sum(len(rs) for t in TASKS for rs in self.runs(cid, self.spec[t]["level"]).values())  # noqa: E731
        # ---- gate 1
        stop = self.batches(cid, list(TASKS))
        j = self.judged(cid, parent)
        rec["gate1"] = {"scores": {t: self.scores(cid, t) for t in TASKS}, **j, "passed": bool(not stop and have() == n_each and j["met"])}
        rec["gate1"].pop("met")
        rec["totals"] = self.totals(cid)
        if stop or not rec["gate1"]["passed"]:
            combo["status"] = rec["outcome"] = "stopped in gate 1" if stop else (
                f"eliminated in gate 1 (score {j['score_improvement']:+.3f} against the parent, needed above {self.s['gate_margin']}; "
                f"tasks more than {self.s['task_drop']} below the parent: {', '.join(j['tasks_below_parent']) or 'none'})")
            return stop
        # ---- gate 2
        combo["status"] = "gate 2"
        stop = self.batches(cid, list(TASKS))
        j = self.judged(cid, parent)
        sel = lambda c: [r for t in TASKS for rs in self.runs(c, self.spec[t]["level"]).values() for r in rs]  # noqa: E731
        rate = lambda c: sum(1 for r in sel(c) if r["compliance"].get("violation")) / max(1, len(sel(c)))  # noqa: E731
        worse = rate(cid) > rate(parent)
        rec["gate2"] = {"scores": {t: self.scores(cid, t) for t in TASKS}, **j, "breaks_task_instructions_more_often": worse,
                        "accepted": bool(not stop and have() == 2 * n_each and j["met"] and not worse)}
        rec["gate2"].pop("met")
        rec["totals"] = self.totals(cid)
        if stop or not rec["gate2"]["accepted"]:
            combo["status"] = rec["outcome"] = "stopped in gate 2" if stop else "not accepted in gate 2"
            return stop
        # ---- the spending check, then the frontier
        combo["status"] = "spending check"
        stop = "" if self.spend(parent) else self.batches(parent, ["T3"])       # a parent without its run of the check (e8) makes it first
        stop = stop or self.batches(cid, ["T3"])
        mine, base = self.spend(cid), self.spend(parent)
        ok = bool(not stop and mine and base and mine["score"] >= base["score"] - self.s["spend_drop"] - 1e-12 and mine["cost"] <= base["cost"])
        rec["spending_check"] = {"candidate": mine, "parent": base, "score_may_drop_by": self.s["spend_drop"], "passed": ok}
        rec["totals"] = self.totals(cid)
        if stop or not ok:
            combo["status"] = rec["outcome"] = "stopped in the spending check" if stop else "accepted in gate 2; did not pass the spending check: recorded, not a parent"
            return stop
        combo["status"] = rec["outcome"] = "accepted: on the frontier"
        self.state["frontier"].append(cid)
        return ""

    def run(self, max_generations: int = 30) -> dict[str, Any]:
        while not self.state["stopped"] and self.state["generation"] < max_generations:
            rec = self.generation()
            self.log("GENERATION " + json.dumps({k: rec.get(k) for k in ("generation", "parent", "changed", "outcome", "gate1", "gate2", "spending_check", "gap_closed", "totals",
                                                                           "tokens_used_so_far")}))
        return {"stopped": self.state["stopped"], "frontier": self.state["frontier"], "generations": self.state["generation"],
                "used_tokens": self.used_tokens(), "evolver": self.state["evolver"]}
