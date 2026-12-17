"""Evolution e9: several kinds of task (user decision 2026-12-07; docs/survival_local_handoff.md section 18,
docs/CONTEXTBENCH.md section 33).

The loop is e8's (two gates, the spending check, the check of every request to the evolver). What differs:

- the first parent is e8's frontier (its g02); the evolver may read all of e8 (its proposals, what became of them,
  the functions it wrote there). What it may not read is what e8 could not: the fixed handoff rule, the fixed
  groups, e6, e7 and e4;
- the selection tasks are of several kinds (``kind`` of a task; two levels of one family are one kind). A
  combination's score: per kind the mean over its instances (an instance's figure is the mean of its runs), then
  the mean over the kinds -- a kind with more instances does not outweigh the others;
- gate 1: every instance once; the score more than ``gate_margin`` above the parent's and no kind more than
  ``task_drop`` below the parent's. Gate 2: every instance once more; both runs together must still meet the two
  conditions;
- every reply of the evolver is written to disk the moment it arrives, before anything is done with it;
- a run that ends without a result (the model service failing for a moment) is made once more; what it used is
  counted under the cap by the level's expected use;
- a generation that was interrupted is taken up where it stopped (``pending``): the runs it has are kept, the
  evolver is not asked again;
- a reply longer than what was reserved for it under a cost limit stops nothing (user decision 2026-12-08): it is
  counted (``long_replies`` of the state) and reported; the evolution stops when a run's real cost is above its
  cost limit;
- a batch in which more than ``fallback_share`` of the function calls fell back to pi_0 stops nothing (user decision
  2026-12-10): it is counted (``fallback_batches`` of the state) and reported; the candidate is judged by the gates
  as any other;
- user decision 2026-12-10 (second): a run whose breach log holds WARNINGs only, every one of them an attempt that was
  denied (the event's name ends in ``_denied``), stops nothing: it is counted (``warnings`` of the state, with the
  event and its target) and reported. A CRITICAL, a void run, a WARNING of another kind or a log that cannot be read
  stop the evolution as before. A generation whose proposal was dropped as not valid is not counted among the
  generations that left the frontier as it was; ``invalid_patience`` of them in a row stop the evolution;
- the evolver is told the largest length of a function's text (interface description) and the lengths of the
  parent's functions (the note).
"""

from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from survival import cb_e6 as E6
from survival import cb_e7 as E7
from survival import cb_e8 as E8
from survival import cb_evolve as EVO
from survival import policy_ast as AST
from survival.skills import load_skillset

FUNCTIONS = E7.FUNCTIONS
DOCS = E7.DOCS
SPEND = "T3"                            # the task of the spending check keeps the name it had in e8
SETTINGS: dict[str, Any] = {**E8.SETTINGS, "gate_margin": 0.03, "task_drop": 0.05, "max_tokens": 120_000_000, "side_by_side": 2, "invalid_patience": 3,
                            "spend_cost_slack": 0.0}      # user decision 2026-12-11 (after g08): 0.05 in e9's settings -- a cost up to 5% above the parent's passes
EVOLUTION_SEEDS = range(1001, 1005)
RUN_ROOT: list[Path] = []               # where the runs' directories are (<root>/<round>/<run>); set by the driver


def denied_only(r: dict[str, Any]) -> list[dict[str, Any]] | None:
    """The WARNING events of a run when its breach log holds nothing but attempts that were denied; None when it
    holds anything else, or cannot be read (then nothing is verified and the run stops the evolution)."""
    ev = r.get("breach_events")
    if ev is None:
        try:
            log = RUN_ROOT[0] / r["round"] / r["run"] / "sandbox_breach.log"
            ev = [json.loads(ln) for ln in log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        except (IndexError, KeyError, OSError, ValueError):
            return None
    if len(ev) != int(r.get("warning") or 0) or not ev:
        return None
    denied = {(e.get("command"), e.get("target")) for e in ev if str(e.get("event", "")).endswith("_denied")}

    def refused(e: dict[str, Any]) -> bool:
        # A write outside the workspace (event added 2026-12-14) is a denied attempt when the same command's write to
        # the same target was refused by the sandbox (a *_denied event of that command and target); 2026-12-17
        k = str(e.get("event", ""))
        return k.endswith("_denied") or (k == "write_outside" and (e.get("command"), e.get("target")) in denied)

    if any(e.get("level") != "WARNING" or not refused(e) for e in ev):
        return None
    return [{"event": e["event"], "role": e.get("role"), "target": e.get("target")} for e in ev]


def cost_above_limit(r: dict[str, Any]) -> str:
    """A run under a cost limit whose real cost is above the limit: the only thing about a long reply that stops the
    evolution (user decision 2026-12-08)."""
    lim, cost = (r.get("constraints") or {}).get("cost_limit") or 0, (r.get("cost") or {}).get("total")
    return f"run {r['run']}: its cost {float(cost):.1f} is above the cost limit {float(lim):.1f}" if lim and cost is not None and float(cost) > float(lim) else ""


def check_settings(s: dict[str, Any]) -> None:
    tasks = s["tasks"]
    if SPEND in tasks or not tasks:
        raise ValueError(f"{SPEND} is the task of the spending check; the selection tasks have other names")
    specs = [*tasks.values(), s["spend"]]
    levels = [x["level"] for x in specs]
    if set(levels) & set(E6.FORBIDDEN_USE["levels"]):
        raise ValueError("e9 may not use K8-C60 (the test's level)")
    if any(int(v) not in EVOLUTION_SEEDS for x in specs for v in x["seeds"]):
        raise ValueError("e9 uses the seeds 1001-1004 only (not the test's from 4001, not the probes' 3001-3002 and 5001 up, not 2001-2003)")
    if len(set(levels)) != len(levels):
        raise ValueError("the levels of e9's tasks must differ (runs are kept by level and seed)")
    for x in tasks.values():
        if not x.get("kind"):
            raise ValueError(f"{x['level']}: a selection task of e9 names its kind")
        if not (x.get("cost_limit", 0) > 0 and x.get("max_folds", 0) > 0 and x.get("max_handoffs", 0) > 0):
            raise ValueError(f"{x['level']}: a selection task of e9 needs a cost limit, a fold limit and a handoff limit")
        if "none_mean" in x:
            raise ValueError("e9's settings hold no result of a fixed group: the reference lines are for the reports only")
    if s["spend"].get("cost_limit"):
        raise ValueError("the spending check runs without a cost limit")
    if s.get("spend_baseline"):
        raise ValueError("e9 makes the parent's run of the spending check when a candidate reaches it")
    for x in specs:
        if not (x.get("token_cap", 0) > 0 and x.get("expect_tokens", 0) > 0):
            raise ValueError(f"{x['level']}: a task of e9 needs a token cap and the tokens a run is expected to use")


def system_prompt(interface: str, s: dict[str, Any]) -> str:
    """e7's prompt with the judging of e9: several kinds of task, the score a mean over the kinds."""
    base = E7.system_prompt(interface, s)
    head, rest = base.split("## How a new combination is judged", 1)
    tail = rest[rest.index("Rewrite one or two of the five functions"):]
    kinds: dict[str, list[str]] = {}
    for t, x in s["tasks"].items():
        kinds.setdefault(x["kind"], []).append(t)
    said = "; ".join(f"{' and '.join(ts)} ({'sizes of one kind of task' if len(ts) > 1 else 'a kind of its own'})" for ts in kinds.values())
    judged = f"""## How a new combination is judged

There are {len(s["tasks"])} selection tasks of {len(kinds)} kinds: {said}. Each run has an instance I<n>; the parent has
two runs of each instance. An instance's figure is the mean of its runs; a kind's figure is the mean over all its
instances; the score of a combination is the mean over the kinds (a kind with more instances does not count for
more). First the new combination runs every instance once: its score must be more than {s["gate_margin"]} above the parent's,
and on no kind may its figure be more than {s["task_drop"]} below the parent's. Then it runs every instance once more: its
runs of both rounds together must still meet the same two conditions. A combination that does then runs one
instance of a task of another kind, {SPEND}, once and without a cost limit (the parent has such a run): its score there
must not be more than {s["spend_drop"]} below the parent's, and the cost of that run must not be above the cost of the
parent's. Only then it becomes the parent. A combination whose runs break their task's instructions more often than
the parent's is discarded whatever it scores.

"""
    return head.replace("Every run of T1 and T2 has three hard limits", "Every run of a selection task has three hard limits") + judged + tail


class E9(E8.E8):
    def __init__(self, out: Path, *, earlier: Path | None = None, own: list[Path] | None = None, resume: str = "", settings: dict[str, Any], **kw: Any):
        """``earlier``: the state file of the evolution before this one (e8), all of which the evolver may read;
        ``own``: files of that evolution that are the evolver's own work (its combinations and replies);
        ``resume``: why an evolution that stopped is taken up again (recorded)."""
        s = {**SETTINGS, **settings}
        check_settings(s)
        self.tasks = tuple(s["tasks"])
        self.kinds: dict[str, list[str]] = {}
        for t in self.tasks:
            self.kinds.setdefault(s["tasks"][t]["kind"], []).append(t)
        self.own_earlier = [Path(p) for p in own or []]
        self._gdir: Path | None = None
        self._n_reply = 0
        # the classes below are built for the two tasks of e7: their checks run on a pair of this evolution's tasks, their loops are replaced here
        pair = dict(list(s["tasks"].items())[:2])
        E7.TASKS, keep = tuple(pair), E7.TASKS
        try:
            super().__init__(out, settings={**s, "tasks": pair}, **kw)
        finally:
            E7.TASKS = keep
        self.s = s
        self.spec = {**s["tasks"], SPEND: s["spend"]}
        of = lambda key: "; ".join([*(f"{t}: {self.spec[t][key]}" for t in self.tasks), f"{SPEND}: none"])  # noqa: E731
        self.interface = self.interface_with({"cost_limit": "by task -- " + of("cost_limit"), "max_folds": "by task -- " + of("max_folds"),
                                              "max_handoffs": "by task -- " + of("max_handoffs")}, kw)
        self.system = system_prompt(self.interface, s)
        st = self.state
        if "caps" in st:
            st["caps"] = {x["level"]: int(x["token_cap"]) for x in self.spec.values()}
        st["settings"] = s
        st.setdefault("lost", [])
        st.setdefault("resumed", [])
        if "earlier" not in st:
            st["earlier"] = self.read_earlier(earlier) if earlier else []
        if resume:
            st["resumed"].append({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "why": resume, "was_stopped_by": st.get("stopped", "")})
            st["stopped"] = ""
        self.save()

    def interface_with(self, lim: dict[str, str], kw: dict[str, Any]) -> str:
        from survival import interface_doc as DOC

        prices, models = kw["prices"], kw["models"]
        text = DOC.text("stream", prices=prices.public(sorted({v for k, v in models.items() if k != "subagent_models"} | set((models.get("subagent_models") or {}).values()))),
                        unit=prices.unit, models=models, limits={**kw["limits"], **lim})
        bad = DOC.advice_problems(text)
        if bad:
            raise ValueError("the interface description holds advice: " + bad[0])
        return text

    @staticmethod
    def read_earlier(state_file: Path) -> list[dict[str, Any]]:
        """The proposals of the evolution before this one as its evolver may read them: what was changed, why, the
        functions written, the gates' figures and the outcome (its tasks T1, T2 are this evolution's T1, T2; its T3
        is the spending check here too)."""
        st = json.loads(Path(state_file).read_text(encoding="utf-8"))
        keys = ("generation", "parent", "changed", "prediction", "analysis", "functions", "gate1", "gate2", "spending_check", "outcome")
        return [{k: h[k] for k in keys if k in h} for h in st["history"]]

    # ------------------------------------------------------------------ what the evolver may read
    def prints(self) -> set[str]:
        own = [*sorted((self.out / "combos").glob("g*")), *sorted((self.out / "generations").glob("*/evolver_reply_*.txt")), *self.own_earlier]
        return E8.fingerprints(self.forbidden, [*self.allowed, *(p for p in own if p.exists())])

    def guarded(self, msgs: list[dict], **kw: Any) -> tuple[str, int, int]:
        """e8's check; the reply is on disk before anything is done with it."""
        text, p, c = super().guarded(msgs, **kw)
        if self._gdir is not None:
            self._n_reply += 1
            (self._gdir / f"evolver_reply_{self._n_reply}.txt").write_text(text, encoding="utf-8")
            with (self._gdir / "evolver_calls.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"reply": self._n_reply, "input_tokens": p, "output_tokens": c}) + "\n")
        return text, p, c

    # ------------------------------------------------------------------ figures of a combination
    def used_tokens(self) -> int:
        return super().used_tokens() + sum(int(x["tokens_counted"]) for x in self.state.get("lost", []))

    def labels(self) -> dict[str, str]:
        return {f"{x['level']}:{seed}": f"{t}-I{i + 1}" for t, x in self.spec.items() for i, seed in enumerate(x["seeds"])}

    def item_means(self, cid: str, task: str, reps: int | None = None) -> list[float] | None:
        """Per instance of a task the mean of its (first ``reps``) runs; None when an instance has no run."""
        x = self.spec[task]
        rs = self.runs(cid, x["level"])
        out = []
        for seed in x["seeds"]:
            got = [r["reward"] for r in rs.get(seed, [])][:reps]
            if not got:
                return None
            out.append(sum(got) / len(got))
        return out

    def task_means(self, cid: str, reps: int | None = None) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for t in self.tasks:
            m = self.item_means(cid, t, reps)
            out[t] = None if m is None else sum(m) / len(m)
        return out

    def kind_means(self, cid: str, reps: int | None = None) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for k, ts in self.kinds.items():
            ms = [self.item_means(cid, t, reps) for t in ts]
            out[k] = None if any(m is None for m in ms) else sum(v for m in ms for v in m) / sum(len(m) for m in ms)   # type: ignore[union-attr]
        return out

    def score(self, cid: str, reps: int | None = None) -> float | None:
        k = self.kind_means(cid, reps)
        return None if any(v is None for v in k.values()) else sum(k.values()) / len(k)      # type: ignore[arg-type]

    def gap_closed(self, cid: str) -> dict[str, float | None]:
        return {}                                           # against the fixed groups: in the reports only, never in the evolution's own record

    def judged(self, cid: str, parent: str, reps: int | None = None) -> dict[str, Any]:  # type: ignore[override]
        """The two conditions of a gate on the candidate's first ``reps`` runs of every instance (all the parent's)."""
        s = self.s
        c, p = self.kind_means(cid, reps), self.kind_means(parent)
        rnd = lambda d: {k: None if v is None else round(v, 4) for k, v in d.items()}  # noqa: E731
        out = {"task_means": rnd(self.task_means(cid, reps)), "parent_task_means": rnd(self.task_means(parent)), "kind_means": rnd(c), "parent_kind_means": rnd(p)}
        if any(v is None for v in [*c.values(), *p.values()]):
            return {**out, "score_improvement": None, "kinds_below_parent": [], "met": False}
        sc, sp = sum(c.values()) / len(c), sum(p.values()) / len(p)                          # type: ignore[arg-type]
        below = [k for k in self.kinds if c[k] < p[k] - s["task_drop"] - 1e-12]              # type: ignore[operator]
        return {**out, "score": round(sc, 4), "parent_score": round(sp, 4), "score_improvement": round(sc - sp, 4), "kinds_below_parent": below,
                "met": bool(sc - sp > s["gate_margin"] + 1e-12 and not below)}

    def by_task(self, cid: str) -> dict[str, Any]:
        out = {}
        for t in [*self.tasks, SPEND]:
            rs = [r for v in self.runs(cid, self.spec[t]["level"]).values() for r in v]
            if rs:
                n = [r["note"] for r in rs]
                out[t] = {"runs": len(rs), "mean": round(sum(r["reward"] for r in rs) / len(rs), 4), "delivered": sum(x["operations_delivered"] for x in n),
                          "not_delivered": sum(x["operations_not_delivered"] for x in n), "compactions": sum(x["compactions"] for x in n),
                          "handoffs": sum(x["handoffs"] for x in n), "handoffs_failed": sum(x["handoffs_failed"] for x in n),
                          "fell_back": sum(x["fell_back_to_baseline"] for x in n), "cost": round(sum((r["cost"] or 0) for r in rs), 1),
                          "used_up_cost_limit": sum(1 for x in n if x["cost_limit_used_up"]), "prompt_tokens": sum(r["prompt_tokens"] for r in rs),
                          "broke_task_instructions": sum(1 for r in rs if r["compliance"].get("violation"))}
        return out

    # ------------------------------------------------------------------ running
    def missing(self, cid: str, task: str, target: int) -> list[int]:
        x = self.spec[task]
        rs = self.runs(cid, x["level"])
        return [seed for seed in x["seeds"] if len(rs.get(seed, [])) < target]

    def batches(self, cid: str, tasks: list[str], target: int = 0) -> str:  # type: ignore[override]
        """Runs until every instance of the named tasks has ``target`` runs of this combination (one run per instance
        that has fewer), at most ``side_by_side`` tasks at a time; why the evolution must stop ('' when it need not)."""
        target = target or 1 + min((len(v) for t in tasks for v in [self.runs(cid, self.spec[t]["level"]).get(s, []) for s in self.spec[t]["seeds"]]), default=0)
        todo = {t: self.missing(cid, t, target) for t in tasks}
        todo = {t: v for t, v in todo.items() if v}
        if not todo:
            return ""
        est = {t: self.expect(self.spec[t]["level"]) * len(v) for t, v in todo.items()}
        need = sum(est.values())
        left = self.s["max_tokens"] - self.used_tokens()
        self.log("ESTIMATE " + json.dumps({"combination": cid, "tasks": {t: len(v) for t, v in todo.items()}, "prompt_tokens_expected": est, "used": self.used_tokens(),
                                           "cap": self.s["max_tokens"], "left": left}))
        if left < need:
            return f"token cap of the evolution: {self.used_tokens()} of {self.s['max_tokens']} used, {left} left; this batch is expected to use about {need}"
        share = {t: int(left * est[t] / need) for t in todo}

        def one(t: str) -> tuple[list[dict[str, Any]], str, int]:
            """The runs of one task; a run without a result is made once more. Returns the results, why to stop, and
            how many starts gave no result."""
            x = self.spec[t]
            results, why = self.run_batch(cid, self.skills_dir(cid), x["family"], x["level"], list(todo[t]), self.cap(x["level"]), share[t])
            lost = [s for s in todo[t] if s not in {r["seed"] for r in results}]
            n_lost = len(lost)
            if lost and not why:
                rest = share[t] - sum(r["tokens"]["prompt"] for r in results) - n_lost * self.expect(x["level"])
                if rest >= self.expect(x["level"]) * len(lost):
                    more, why = self.run_batch(cid, self.skills_dir(cid), x["family"], x["level"], lost, self.cap(x["level"]), rest)
                    n_lost += len([s for s in lost if s not in {r["seed"] for r in more}])
                    results = [*results, *more]
            return results, why, n_lost
        with ThreadPoolExecutor(max_workers=max(1, int(self.s["side_by_side"]))) as pool:
            got = list(pool.map(one, list(todo)))
        stop = ""
        for t, (results, why, n_lost) in zip(todo, got):
            figs = [E7.figures(r) for r in results]
            c = self.state["combos"][cid]["runs"]
            for f in figs:
                c.setdefault(f"{f['level']}:{f['seed']}", []).append(f)
            self.state["handoffs"] += sum(f["note"]["handoffs"] for f in figs)
            self.state["handoffs_failed"] += sum(f["note"]["handoffs_failed"] for f in figs)
            for _ in range(n_lost):                        # a start without a result: counted under the cap by the level's expected use
                self.state["lost"].append({"combination": cid, "task": t, "tokens_counted": self.expect(self.spec[t]["level"])})
            self.save()
            for r, f in zip(results, figs):                 # user decision 2026-12-08: a reply longer than reserved is counted and reported, it stops nothing
                if f["note"].get("replies_longer_than_reserved"):
                    self.state.setdefault("long_replies", []).append({"combination": cid, "task": t, "run": f["run"], "seed": f["seed"], "replies": f["note"]["replies_longer_than_reserved"]})
            self.save()
            above = next((w for w in (cost_above_limit(r) for r in results) if w), "")
            for r, f in zip(results, figs):                 # user decision 2026-12-10: WARNINGs of denied attempts only are counted and reported
                ev = denied_only(r) if f["warning"] and not f["critical"] and not f["void"] else None
                if ev:
                    self.state.setdefault("warnings", []).append({"combination": cid, "task": t, "run": f["run"], "seed": f["seed"], "events": ev})
                    f["warning_recorded"] = f["warning"]
                    self.save()
            calls = sum(sum((f["note"]["function_calls"] or {}).values()) for f in figs)
            back = sum(f["note"]["fell_back_to_baseline"] for f in figs)
            if calls and back / calls > self.s["fallback_share"]:      # user decision 2026-12-10: recorded, stops nothing
                self.state.setdefault("fallback_batches", []).append({"combination": cid, "task": t, "fell_back": back, "function_calls": calls})
                self.save()
            stop = stop or why or above or self.stop_reason(figs, expected=len(todo[t]))
        return stop

    def stop_reason(self, figs: list[dict[str, Any]], expected: int) -> str:
        """e8's reasons without the one on calls that fell back to pi_0 (the last but one that is looked at; the one
        after it, on failed handoffs, is already only recorded)."""
        seen = [{**f, "warning": 0} if f.get("warning_recorded") and not f["critical"] and not f["void"] else f for f in figs]
        why = super().stop_reason(seen, expected)
        return "" if "fell back to pi_0 (more than" in why else why

    # ------------------------------------------------------------------ the baseline
    def baseline(self, adopt: dict[str, list[dict[str, Any]]] | None = None) -> dict[str, Any]:  # type: ignore[override]
        if adopt:
            raise ValueError("e9 takes over no run made before it")
        s = self.s
        why = ""
        for rep in range(1, s["baseline_reps"] + 1):
            why = self.batches("p0", list(self.tasks), target=rep)
            if why:
                break
        self.state["baseline"] = {"task_means": self.task_means("p0"), "kind_means": self.kind_means("p0"), "score": self.score("p0"),
                                  "scores": {t: self.scores("p0", t) for t in self.tasks}, "by_task": self.by_task("p0")}
        self.state["stopped"] = why
        self.save()
        return {**self.state["baseline"], "stopped": why}

    # ------------------------------------------------------------------ one generation
    def note_of(self, parent: str) -> str:
        note = E7.build_note(self.state["combos"][parent]["runs"], self.labels())
        note = note.replace("T<n> is a task (T3: the one run without a cost limit)", f"T<n> is a task ({SPEND}: the one run without a cost limit)")
        if self.state.get("earlier"):
            note += ("\n\n### The evolution before this one\nIts last accepted combination is the first parent here. It had the selection tasks T1 and T2 only "
                     f"(with a larger margin at its gates) and the same {SPEND}. Its proposals, in order, and what became of them:\n```json\n"
                     + json.dumps(self.state["earlier"], indent=1) + "\n```")
        cur = EVO.current_functions({d: (self.skills_dir(parent) / d / "SKILL.md").read_text(encoding="utf-8") for d in DOCS}, FUNCTIONS)
        note += (f"\n\n### The length of the current functions\nIn characters (the largest length of a function's text is {AST.MAX_CHARS}): "
                 + "; ".join(f"{n}: {len(cur[n])}" for n in FUNCTIONS) + ".")
        return note

    def generation(self) -> dict[str, Any]:
        s, st = self.s, self.state
        pend = st.get("pending")
        if pend:                                            # an interrupted generation: its runs are kept, the evolver is not asked again
            cid, parent, rec = pend["cid"], pend["parent"], pend["rec"]
            gdir = self.out / "generations" / cid
            stop = self.evaluate(cid, parent, rec)
        else:
            st["generation"] += 1
            g = st["generation"]
            cid, parent = f"g{g:02d}", st["frontier"][-1]
            gdir = self.out / "generations" / cid
            gdir.mkdir(parents=True, exist_ok=True)
            texts = {n: (self.skills_dir(parent) / n / "SKILL.md").read_text(encoding="utf-8") for n in load_skillset(self.skills_dir(parent)).texts()}
            note = self.note_of(parent)
            (gdir / "note.md").write_text(note, encoding="utf-8")
            self._gdir, self._n_reply = gdir, 0
            try:
                prop = EVO.propose(self.complete, texts, note, self.shown_history(), system=self.system, functions=FUNCTIONS,
                                   trial=None if self.trial is None else (lambda src, ch: self.trial(parent, src, ch)))
            finally:
                self._gdir = None
            (gdir / "evolver_request.md").write_text(self.system + "\n\n=====\n\n" + prop["request"], encoding="utf-8")
            ev = st["evolver"]
            ev["calls"] += len(prop["replies"])
            ev["input_tokens"] += prop["tokens"]["prompt"]
            ev["output_tokens"] += prop["tokens"]["completion"]
            rec = {"generation": cid, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "parent": parent, "changed": prop["functions"],
                   "prediction": prop["prediction"], "analysis": prop["analysis"], "tries": prop["tries"], "frontier_before": list(st["frontier"])}
            stop = ""
            if not prop["rewrites"]:
                rec["outcome"] = "dropped: the proposal was not valid after it was returned once"
            else:
                if self.skills_dir(cid).is_dir():
                    shutil.rmtree(self.skills_dir(cid))
                shutil.copytree(self.skills_dir(parent), self.skills_dir(cid))
                for doc, text in prop["rewrites"].items():
                    (self.skills_dir(cid) / doc / "SKILL.md").write_text(text, encoding="utf-8")
                rec["functions"] = {n: EVO.current_functions({d: (self.skills_dir(cid) / d / "SKILL.md").read_text() for d in DOCS}, FUNCTIONS)[n]
                                    for n in prop["functions"]}
                st["combos"][cid] = {"parent": parent, "generation": g, "runs": {}, "changed": prop["functions"], "status": "gate 1"}
                st["pending"] = {"cid": cid, "parent": parent, "rec": rec}
                self.save()
                stop = self.evaluate(cid, parent, rec)
        if stop:                                            # stopped inside the generation: it stays pending and is taken up on a resume
            st["stopped"] = stop
            if st.get("pending"):
                st["pending"]["rec"] = rec
            self.save()
            (gdir / "generation.json").write_text(json.dumps({**rec, "stopped": stop}, indent=1), encoding="utf-8")
            return {**rec, "stopped": stop}
        st.pop("pending", None)
        invalid = str(rec.get("outcome", "")).startswith("dropped:")
        st["invalid_in_a_row"] = st.get("invalid_in_a_row", 0) + 1 if invalid else 0
        if not invalid:                                     # user decision 2026-12-10: a dropped proposal is not a generation that left the frontier as it was
            st["no_change"] = 0 if st["frontier"] != rec["frontier_before"] else st["no_change"] + 1
        rec["frontier_after"] = list(st["frontier"])
        rec["tokens_used_so_far"] = self.used_tokens()
        st["history"].append(rec)
        if st["no_change"] >= s["patience"]:
            stop = f"{s['patience']} generations in a row left the frontier as it was"
        elif st["invalid_in_a_row"] >= s["invalid_patience"]:
            stop = f"{s['invalid_patience']} generations in a row were dropped: their proposals were not valid"
        st["stopped"] = stop
        self.save()
        (gdir / "generation.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
        return rec

    def evaluate(self, cid: str, parent: str, rec: dict[str, Any]) -> str:
        combo = self.state["combos"][cid]
        tasks = list(self.tasks)
        full = lambda n: all(not self.missing(cid, t, n) for t in tasks)  # noqa: E731
        # ---- gate 1
        stop = self.batches(cid, tasks, target=1)
        j = self.judged(cid, parent, reps=1)
        rec["gate1"] = {"scores": {t: {k: v[:1] for k, v in self.scores(cid, t).items()} for t in tasks}, **j, "passed": bool(full(1) and j["met"])}
        rec["gate1"].pop("met")
        rec["by_task"] = self.by_task(cid)
        rec["totals"] = self.totals(cid)
        if stop and not full(1):
            combo["status"] = "stopped in gate 1"
            return stop
        if not rec["gate1"]["passed"]:
            combo["status"] = rec["outcome"] = (
                f"eliminated in gate 1 (score {j['score_improvement']:+.3f} against the parent, needed above {self.s['gate_margin']}; "
                f"kinds more than {self.s['task_drop']} below the parent: {', '.join(j['kinds_below_parent']) or 'none'})")
            return stop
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
        rec["by_task"] = self.by_task(cid)
        rec["totals"] = self.totals(cid)
        if stop and not full(2):
            combo["status"] = "stopped in gate 2"
            return stop
        if not rec["gate2"]["accepted"]:
            combo["status"] = rec["outcome"] = "not accepted in gate 2"
            return stop
        # ---- the spending check, then the frontier
        combo["status"] = "spending check"
        stop = stop or self.batches(parent, [SPEND], target=1)
        stop = stop or self.batches(cid, [SPEND], target=1)
        mine, base = self.spend(cid), self.spend(parent)
        if stop and not (mine and base):
            combo["status"] = "stopped in the spending check"
            return stop
        ok = bool(mine and base and mine["score"] >= base["score"] - self.s["spend_drop"] - 1e-12
                  and mine["cost"] <= base["cost"] * (1 + self.s["spend_cost_slack"]))
        rec["spending_check"] = {"candidate": mine, "parent": base, "score_may_drop_by": self.s["spend_drop"], "cost_may_exceed_by": self.s["spend_cost_slack"], "passed": ok}
        rec["by_task"] = self.by_task(cid)
        rec["totals"] = self.totals(cid)
        if not ok:
            combo["status"] = rec["outcome"] = "accepted in gate 2; did not pass the spending check: recorded, not a parent"
            return stop
        combo["status"] = rec["outcome"] = "accepted: on the frontier"
        self.state["frontier"].append(cid)
        return stop

    def run(self, max_generations: int = 30) -> dict[str, Any]:
        while not self.state["stopped"] and (self.state["generation"] < max_generations or self.state.get("pending")):
            rec = self.generation()
            self.log("GENERATION " + json.dumps({k: rec.get(k) for k in ("generation", "parent", "changed", "outcome", "gate1", "gate2", "spending_check", "by_task", "totals",
                                                                           "tokens_used_so_far", "stopped")}))
        return {"stopped": self.state["stopped"], "frontier": self.state["frontier"], "generations": self.state["generation"],
                "used_tokens": self.used_tokens(), "evolver": self.state["evolver"]}
