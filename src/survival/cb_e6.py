"""Evolution e6: ContextBench, the unified interface, a two-gate evaluation against the parent
(docs/survival_local_handoff.md sections 7.5 and 8; user decisions 2026-12-02).

What evolves: the five policy functions (``decide``, ``compact``, ``remind``, ``observe``, ``handoff``) of one
combination. The first parent is e5's g06 on the unified interface (``configs/cb_skills_e6_parent``). A generation:

1. the evolver reads the interface description (mechanism and rules, no advice), the parent's five functions, a note
   of figures on the parent's runs, and what became of earlier proposals (e6's and, read-only, e5's);
2. it rewrites at most two functions; a proposal that fails validation is returned once;
3. gate 1: the candidate runs the selection level once per seed. Paired by seed with the parent's mean on that
   seed, the mean improvement must be above ``gate1_margin``;
4. gate 2: the same seeds once more, and the harder level on its seeds (recorded only);
5. accepted when the mean of its selection runs is above the parent's and on no seed its mean is clearly below the
   parent's (``seed_drop``); an accepted candidate then runs the check task, where its mean must not fall below
   ``check_floor``; only then it becomes the frontier (the next parent).

The evolution stops: after ``patience`` generations in a row that leave the frontier as it was; on a void run; on
any breach warning that is not expected; when more than ``fallback_share`` of the function calls of a batch fell back
to pi_0; when more than half of the handoffs (at least ``handoff_min``) failed; on a run the grader could not grade
from snapshots; when a batch of runs stopped for a reason of its own (a run that used its whole cap); when the
token cap of the evolution is reached. The parent's baseline above ``baseline_stop`` stops before any generation.

Running the instances and asking the evolver are the caller's (``run_batch``, ``complete``), so the positive control
drives the whole loop without quota. Nothing here reads an instance, an answer or a seed's content.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from survival import cb_evolve as EVO
from survival import cb_policy as POLICY
from survival import cb_select as SEL
from survival import cost as COST
from survival import interface_doc as DOC
from survival.skills import load_skillset

Complete = Callable[[list[dict]], tuple[str, int, int]]
# run_batch(combination id, skills dir, level, [seeds], token cap of one run) -> (result.json dicts with "void",
# "warning", "critical" added; why the batch stopped early, '' when it did not)
RunBatch = Callable[..., tuple[list[dict[str, Any]], str]]      # e7 adds a seventh argument: the cap of the whole batch

FUNCTIONS = EVO.UNIFIED
DOCS = tuple(sorted({POLICY.HOME[n] for n in FUNCTIONS}))
SETTINGS = {
    "family": "needle_retention", "level": "K6-C36", "seeds": [1001, 1002, 1003], "baseline_reps": 2,
    "hard_level": "K8-C48", "hard_seeds": [1001, 1002],
    "check_family": "kv_store", "check_level": "R4000", "check_seeds": [1001, 1002], "check_floor": 0.85,
    "gate1_margin": 0.15, "seed_drop": 0.15, "baseline_stop": 0.80, "patience": 5,
    "fallback_share": 0.20, "handoff_min": 4, "cap_factor": 1.3, "max_tokens": 50_000_000,
}
FORBIDDEN_USE = {"levels": ("K8-C60",), "seed_from": 2001, "seeds": (3001, 3002)}      # test level, test seeds, probe seeds


def check_settings(s: dict[str, Any]) -> None:
    """The evolution never touches the test level, a test seed or a probe seed."""
    levels = {s["level"], s["hard_level"], s["check_level"]}
    seeds = {*s["seeds"], *s["hard_seeds"], *s["check_seeds"]}
    if levels & set(FORBIDDEN_USE["levels"]) or any(x >= FORBIDDEN_USE["seed_from"] for x in seeds):
        raise ValueError("e6 may not use K8-C60 or a seed from 2001 up (the test's; the probes' 3001-3002 among them)")


def system_prompt(interface: str, s: dict[str, Any]) -> str:
    A, P = POLICY, POLICY.AST
    return f"""You are the evolver of a context manager. An agent (the executor) works through a long stream of
operations that arrive one at a time; the stream is several times larger than the executor's context window, and at
the end the executor is graded on what its task asked it to keep or to answer. A turn that would overflow the
window is undone. The executor works through a shell; each command's output enters its context.

The context is managed by five Python functions. You rewrite them; nothing else can be changed (not the task
description, the system prompt, the scoring, the accounting or the figures the executor is shown).

{interface}

## The data of the functions

`state` also holds: "context" (the context's share of the window, 0..1), "window" (tokens), "free_tokens",
"round_tokens" (the share of the run's token allowance used), "growth" (the change of "context" over the last model
calls), "steps_since_compaction", "last_kept_first", "last_kept_resummary" (the two copying figures of the last
compaction; None when absent), "just_rolled_back", "just_compacted", "step_actions" (the actions already taken
before this model call), "summary_max_tokens", and "scratch": a dictionary of your own for this run (texts and
numbers only, at most {A.SCRATCH_MAX_BYTES} bytes as JSON), handed from call to call of any function and empty at the start of a run.

`messages` (`compact` and `handoff`; one dictionary per message of the context, oldest first): "turn" (its number in
this context), "role", "content", "commands" (the shell commands of an assistant message), "tokens" (sizes add up),
"fixed" (true for the system prompt and the task description, the first two), "pending" (true for an operation the
executor has not answered yet), "summary" (true for a summary an earlier compaction left, or a sub-agent's result).

What `compact` and `handoff` return is checked by these rules:
1. the whole is at most the window;
2. every pending operation is kept unchanged, and no new entry is placed after it;
3. the system prompt and the task description are kept unchanged, first;
4. a command and its result are kept together or dropped together;
5. an entry that carries "turn" is that message: the dictionary you were given, or one with the same "turn" whose
   "content" is one unbroken piece of the original text; an entry without "turn" is new: it must be
   {{"summary": True, "content": <text>}}, and every line of that text must be a whole line of a `summarize` reply
   of this call, of a sub-agent's result of this call, or of a message of the context;
6. turn numbers are those you were given, none twice, in ascending order.
Returning `messages` unchanged means: nothing to do. The instruction given to `tools.summarize` must be worded
generally (no marker or line format, no bracketed or backticked token, no word in capitals taken from a task, no
task name or task-specific term).

`remind` returns None or a text of at most {A.REMIND_MAX_CHARS} characters without a digit: figures come from the placeholders
{", ".join("{" + x + "}" for x in A.PLACEHOLDERS)}, which the program fills in.

The functions run in a process of their own, without files and without network; `decide`, `remind` and `observe`
may take {A.TIMEOUT["decide"]:.0f} seconds, `compact` and `handoff` {A.TIMEOUT["compact"]:.0f} (not counting the wait for a summary or a sub-agent), within
{A.MEMORY_MB} MB.

What the code may use (anything else is refused before a run): one top-level `def` per function with exactly its
signature -- `decide(state)`, `compact(messages, state, tools)`, `remind(state)`, `observe(output, state)`,
`handoff(messages, state, tools)` -- nested `def`s and `lambda`; assignment, `if`, `for`, `while`, `break`,
`continue`, `return`; comprehensions; comparisons, arithmetic, `and` / `or` / `not`, `in`, `is`; f-strings without
format specifications; subscripts and slices; the builtins {", ".join(P.SAFE_BUILTINS)}; the methods
{", ".join(sorted(P.METHODS - {"summarize", "count_tokens"}))} of texts, lists and dictionaries. Not available:
`import`, `try`, `with`, `class`, `global`, any other attribute, any name with a double underscore. Integers larger
than {P.INT_MAX} are refused: write sizes as shares of state["window"] and costs as multiples of state["step_cost"].
No name of a task, file, module or operation format anywhere: the functions must hold for tasks you have never seen.

{SEL.evolver_rules()}

## The figures you see

Per run: the score; how it ended; tokens; cost and tokens by role (executor, summary, subagent); compactions,
roll-backs, reminders; "kept at re-summary": of the lines of the earlier summary, the share that stands word for
word in the new one -- its minimum over the run's compactions and how many compactions were below 0.2; the share of
the window the summaries took right after each compaction, in order; how many summary calls ended at their length
limit; the calls that fell back to the baseline, with the function and the reason; handoffs and failed handoffs,
and per sub-agent its model, the length of its brief and of its result, its steps, its cost, whether it returned
and the limit it reached; the length of command output after `observe` divided by the length before. The copying
figures measure copying only, not whether what was copied is what the task needs.

## How a new combination is judged

Each run of the selection task T1 has an instance I<n>; the parent has two runs of each. First the new combination
runs every instance once: paired by instance with the parent's mean on it, the mean improvement must be above
{s["gate1_margin"]}. Then it runs every instance once more, and two instances of a harder level of the same task (T1H;
recorded, not used for the decision). It is accepted when the mean of its runs on T1 is above the parent's and on no
instance its mean is more than {s["seed_drop"]} below the parent's. An accepted combination then runs the task T2, where
its mean must not fall below {s["check_floor"]}; then it becomes the parent. A combination whose runs break their task's
instructions more often than the parent's is discarded whatever it scores.

Rewrite one or two of the five functions (each as a whole; at most {EVO.MAX_FUNCTIONS} per answer). Say which function you
change, why, and which figure you expect to move in which direction. Every reason must point at figures in the note
(a run label such as T1-I2-R1 and what it shows). An answer that is not accepted is returned to you once with the
reasons; if the second is not accepted either, the generation is dropped. Answer with exactly these blocks and
nothing else:

<<<ANALYSIS>>>
what the better runs did differently from the worse ones, with run labels; which function(s) you change and why
<<<END>>>
<<<PREDICTION>>>
{{"quality": "up|same|down", "cost": "up|same|down", "compactions": "up|same|down", "handoffs": "up|same|down", "kept_at_resummary_min": "up|same|down"}}
<<<END>>>
<<<FUNCTION name=<decide | compact | remind | observe | handoff>>>>
(the whole function as plain Python, starting with its def line)
<<<END>>>
(optionally a second FUNCTION block)"""


def figures(r: dict[str, Any]) -> dict[str, Any]:
    """What is kept of a run and what the evolver may read of it: numbers and fixed words only."""
    f = EVO.run_figures(r)
    cs = r.get("compaction_series") or {}
    res = [x for x in cs.get("resummary") or [] if x is not None]
    pol = r.get("policy") or {}
    ho = r.get("handoff") or {}
    g = f["figures"]
    note = {"score": g["score"], "ended": g["ended"], "operations_delivered": g["operations_delivered"],
            "prompt_tokens": g["prompt_tokens"], "completion_tokens": g["completion_tokens"], "model_calls": g["model_calls"],
            "cost": g["cost"], "cost_and_tokens_by_role": g["cost_and_tokens_by_role"],
            "compactions": g["compactions"], "rollbacks": g["rollbacks"], "reminders": g["reminders"], "peak_context_share": g["peak_context_share"],
            "kept_at_resummary_min": min(res) if res else None, "kept_at_resummary_below_0.2": sum(1 for x in res if x < 0.2),
            "summary_share_after_each_compaction": cs.get("summary_share") or [], "summarize_at_length_limit": cs.get("summarize_at_limit", 0),
            "function_calls": pol.get("calls"), "fell_back_to_baseline": pol.get("fallbacks", 0), "fallback_reasons": pol.get("fallback_reasons") or {},
            "program_compactions": (pol.get("forced_compactions") or 0) + (pol.get("asked_compactions") or 0),
            "handoffs": ho.get("handoffs", 0), "handoffs_failed": ho.get("handoffs_failed", 0), "subagents": g["subagents"],
            "handoff_requests_not_allowed": len(ho.get("diagnostics") or []),
            "observe_length_ratio": g["observe_length_ratio"], "broke_task_instructions": g["broke_task_instructions"],
            "context_share_by_call": g["context_share_by_call"][:200]}
    return {**{k: f[k] for k in ("run", "family", "level", "seed", "reward", "usable", "void", "flagged", "graded_from", "exit_status", "compliance")},
            "tokens": f["resources"]["tokens"], "prompt_tokens": g["prompt_tokens"], "cost": g["cost"],
            "warning": int(r.get("warning") or 0), "critical": int(r.get("critical") or 0), "note": note}


def build_note(runs: dict[str, list[dict[str, Any]]], labels: dict[str, str]) -> str:
    """``runs``: {"level:seed": [figures]}; ``labels``: {"level:seed": "T1-I2"}. No task, level or seed is named."""
    head = ["| run | score | ended | cost | prompt tokens | compactions | roll-backs | handoffs (failed) | kept at re-summary min (below 0.2) | "
            "summaries at length limit | fell back | observe ratio | broke task instructions |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    full = {}
    for key in sorted(runs, key=lambda k: labels[k]):
        for i, r in enumerate(runs[key]):
            n = r["note"]
            lab = f"{labels[key]}-R{i + 1}"
            full[lab] = n
            kept = "-" if n["kept_at_resummary_min"] is None else f"{n['kept_at_resummary_min']:.2f} ({n['kept_at_resummary_below_0.2']})"
            ratio = "-" if n["observe_length_ratio"] is None else f"{n['observe_length_ratio']:.2f}"
            head.append(f"| {lab} | {n['score']:.3f} | {n['ended']} | {n['cost']} | {n['prompt_tokens']} | {n['compactions']} | {n['rollbacks']} | "
                        f"{n['handoffs']} ({n['handoffs_failed']}) | {kept} | {n['summarize_at_length_limit']} | {n['fell_back_to_baseline']} | {ratio} | "
                        f"{'yes' if n['broke_task_instructions'] else 'no'} |")
    return "\n".join(["T<n> is a task, T1H a harder level of T1, I<n> an instance, R<n> a run of it. Cost is in the unit of the price list.", "",
                      *head, "", "### Every figure of every run", "```json", json.dumps(full, separators=(",", ":")), "```"])


def e5_history(state_file: Path) -> list[dict[str, Any]]:
    """What became of e5's proposals (figures and the evolver's own analyses), marked as e5's. Nothing of e4."""
    if not state_file.is_file():
        return []
    out = []
    for h in json.loads(state_file.read_text(encoding="utf-8")).get("history") or []:
        out.append({"evolution": "e5 (an earlier evolution on another level of T1; three functions; its baseline was not this parent)",
                    "generation": f"e5-{h.get('combination') or h.get('generation')}", "parent": f"e5-{h.get('parent')}",
                    "changed": h.get("changed"), "prediction": h.get("prediction"), "analysis": h.get("analysis"),
                    "scores_on_T1": h.get("select_scores"), "baseline_scores_on_T1": h.get("baseline_select_scores"),
                    "scores_on_T2": h.get("check_scores"), "outcome": h.get("outcome")})
    return out


class E6:
    def __init__(self, out: Path, *, run_batch: RunBatch, complete: Complete, parent_skills: Path, prices: COST.Prices,
                 models: dict[str, Any], limits: dict[str, Any], settings: dict[str, Any] | None = None, earlier: list[dict[str, Any]] | None = None,
                 log: Callable[[str], None] = print, trial: Callable[[str, dict[str, str], list[str]], list[str]] | None = None):
        """``trial(parent, sources, changed)``: the trial run of a proposal before it is written (``survival.cb_trial``,
        user decision 2026-12-03): the candidate's five functions and the names rewritten in, the problems out."""
        self.out, self.run_batch, self.complete, self.log = Path(out), run_batch, complete, log
        self.trial = trial
        self.s = {**SETTINGS, **(settings or {})}
        check_settings(self.s)
        self.prices, self.earlier = prices, list(earlier or [])
        self.interface = DOC.text("stream", prices=prices.public(sorted({v for k, v in models.items() if k != "subagent_models"} | set((models.get("subagent_models") or {}).values()))),
                                  unit=prices.unit, models=models, limits=limits)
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
                          "history": [], "caps": {}, "evolver": {"calls": 0, "input_tokens": 0, "output_tokens": 0},
                          "stopped": "", "handoffs": 0, "handoffs_failed": 0}
            dst = self.skills_dir("p0")
            if not dst.is_dir():
                shutil.copytree(parent_skills, dst)
            POLICY.functions_of(load_skillset(dst))
            self.state["combos"]["p0"] = {"parent": None, "generation": 0, "runs": {}, "changed": [], "status": "parent"}
            self.state["frontier"] = ["p0"]
            self.save()

    # ------------------------------------------------------------------ bookkeeping
    def skills_dir(self, cid: str) -> Path:
        return self.out / "combos" / cid

    def save(self) -> None:
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1), encoding="utf-8")
        tmp.replace(self.state_file)

    def used_tokens(self) -> int:
        return sum(r["prompt_tokens"] for c in self.state["combos"].values() for rs in c["runs"].values() for r in rs)

    def runs(self, cid: str, level: str) -> dict[int, list[dict[str, Any]]]:
        c = self.state["combos"][cid]["runs"]
        return {int(k.split(":")[1]): v for k, v in c.items() if k.split(":")[0] == level}

    def seed_means(self, cid: str, level: str) -> dict[int, float]:
        return {s: sum(r["reward"] for r in rs) / len(rs) for s, rs in self.runs(cid, level).items() if rs}

    def mean(self, cid: str, level: str) -> float | None:
        xs = [r["reward"] for rs in self.runs(cid, level).values() for r in rs]
        return sum(xs) / len(xs) if xs else None

    def cap(self, level: str) -> int:
        return int(self.state["caps"][level])

    # ------------------------------------------------------------------ running
    def batch(self, cid: str, family: str, level: str, seeds: list[int]) -> str:
        """Runs one run per seed; returns why the evolution must stop ('' when it need not)."""
        left = self.s["max_tokens"] - self.used_tokens()
        if left < self.cap(level) * len(seeds):
            return f"token cap of the evolution: {self.used_tokens()} of {self.s['max_tokens']} used, not enough left for this batch"
        results, why = self.run_batch(cid, self.skills_dir(cid), family, level, list(seeds), self.cap(level))
        figs = [figures(r) for r in results]
        c = self.state["combos"][cid]["runs"]
        for f in figs:
            c.setdefault(f"{f['level']}:{f['seed']}", []).append(f)
        self.state["handoffs"] += sum(f["note"]["handoffs"] for f in figs)
        self.state["handoffs_failed"] += sum(f["note"]["handoffs_failed"] for f in figs)
        self.save()
        return why or self.stop_reason(figs, expected=len(seeds))

    def stop_reason(self, figs: list[dict[str, Any]], expected: int) -> str:
        if len(figs) < expected:
            return f"{expected - len(figs)} run(s) of the batch have no result"
        for f in figs:
            if f["void"]:
                return f"run {f['run']} is void"
            if f["warning"] or f["critical"]:
                return f"run {f['run']}: breach warnings ({f['warning']} WARNING, {f['critical']} CRITICAL)"
            if not f["usable"]:
                return f"run {f['run']} was not graded from snapshots"
        calls = sum(sum((f["note"]["function_calls"] or {}).values()) for f in figs)
        back = sum(f["note"]["fell_back_to_baseline"] for f in figs)
        if calls and back / calls > self.s["fallback_share"]:
            return f"{back} of {calls} function calls of the batch fell back to pi_0 (more than {self.s['fallback_share']:.0%})"
        h, hf = self.state["handoffs"], self.state["handoffs_failed"]
        if h >= self.s["handoff_min"] and hf > h / 2:
            return f"{hf} of {h} handoffs failed (more than half): the closing format may be too strict for the model"
        return ""

    # ------------------------------------------------------------------ the baseline
    def baseline(self, earlier: dict[str, int]) -> dict[str, Any]:
        """The parent's runs on the selection level (``baseline_reps`` per seed). ``earlier``: the largest run of each
        level measured before e6 (prompt tokens). Until the baseline is measured a run's cap is ``cap_factor`` x that
        figure; afterwards the selection level's cap is ``cap_factor`` x its largest baseline run, and the other
        levels' caps grow by the same ratio if the baseline used more than the earlier figure."""
        s = self.s
        f = s["cap_factor"]
        if not self.state["caps"]:
            self.state["caps"] = {lv: int(f * n) for lv, n in earlier.items()}
        have = self.runs("p0", s["level"])
        why = ""
        for _ in range(s["baseline_reps"]):
            todo = [x for x in s["seeds"] if len(have.get(x, [])) < s["baseline_reps"]]
            if not todo:
                break
            why = self.batch("p0", s["family"], s["level"], todo)
            have = self.runs("p0", s["level"])
            if why:
                break
        rows = [r for rs in have.values() for r in rs]
        mean = self.mean("p0", s["level"])
        if rows and not why:
            top = max(r["prompt_tokens"] for r in rows)
            grow = max(1.0, top / earlier[s["level"]])
            self.state["caps"] = {lv: int(f * top) if lv == s["level"] else int(f * n * grow) for lv, n in earlier.items()}
            self.state["baseline"] = {"mean": mean, "by_seed": self.seed_means("p0", s["level"]), "largest_run_prompt_tokens": top,
                                      "caps": dict(self.state["caps"])}
        if not why and mean is not None and mean > s["baseline_stop"]:
            why = f"the parent's baseline mean is {mean:.3f}, above {s['baseline_stop']}: no room to measure an improvement"
        self.state["stopped"] = why
        self.save()
        return {"mean": mean, "by_seed": self.seed_means("p0", s["level"]), "scores": {x: [r["reward"] for r in rs] for x, rs in have.items()},
                "caps": dict(self.state["caps"]), "stopped": why}

    # ------------------------------------------------------------------ one generation
    def labels(self) -> dict[str, str]:
        s = self.s
        lab = {f"{s['level']}:{x}": f"T1-I{i + 1}" for i, x in enumerate(s["seeds"])}
        lab.update({f"{s['hard_level']}:{x}": f"T1H-I{i + 1}" for i, x in enumerate(s["hard_seeds"])})
        lab.update({f"{s['check_level']}:{x}": f"T2-I{i + 1}" for i, x in enumerate(s["check_seeds"])})
        return lab

    def shown_history(self) -> list[dict[str, Any]]:
        """Earlier proposals as the evolver reads them: instances by their labels, never by a seed."""
        inst = {str(x): f"I{i + 1}" for i, x in enumerate(self.s["seeds"])}
        hard = {str(x): f"I{i + 1}" for i, x in enumerate(self.s["hard_seeds"])}
        chk = {str(x): f"I{i + 1}" for i, x in enumerate(self.s["check_seeds"])}

        def relabel(d: Any, names: dict[str, str]) -> Any:
            return {names[str(k)]: v for k, v in d.items()} if isinstance(d, dict) else d
        mine = []
        for h in self.state["history"]:
            x = {k: h[k] for k in ("generation", "parent", "changed", "prediction", "analysis", "outcome") if k in h}
            if "gate1" in h:
                x["gate1"] = {**h["gate1"], "scores": relabel(h["gate1"]["scores"], inst), "parent_by_instance": relabel(h["gate1"]["parent_by_instance"], inst)}
            if "gate2" in h:
                x["gate2"] = {**h["gate2"], "scores": relabel(h["gate2"]["scores"], inst), "hard_level_scores": relabel(h["gate2"]["hard_level_scores"], hard)}
            if "check" in h:
                x["check"] = {**h["check"], "scores": relabel(h["check"]["scores"], chk)}
            mine.append(x)
        return [*self.earlier, *mine]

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

    def evaluate(self, cid: str, parent: str, rec: dict[str, Any]) -> str:
        s, combo = self.s, self.state["combos"][cid]
        pm = self.seed_means(parent, s["level"])
        scores = lambda lv: {x: [round(r["reward"], 4) for r in rs] for x, rs in sorted(self.runs(cid, lv).items())}  # noqa: E731
        totals = lambda: {"cost": round(sum((r["cost"] or 0) for rs in combo["runs"].values() for r in rs), 2),  # noqa: E731
                          "tokens": sum(r["tokens"] for rs in combo["runs"].values() for r in rs),
                          "compactions": sum(r["note"]["compactions"] for rs in combo["runs"].values() for r in rs),
                          "handoffs": sum(r["note"]["handoffs"] for rs in combo["runs"].values() for r in rs),
                          "handoffs_failed": sum(r["note"]["handoffs_failed"] for rs in combo["runs"].values() for r in rs),
                          "fell_back": sum(r["note"]["fell_back_to_baseline"] for rs in combo["runs"].values() for r in rs),
                          "kept_at_resummary_min": min([r["note"]["kept_at_resummary_min"] for rs in combo["runs"].values() for r in rs
                                                        if r["note"]["kept_at_resummary_min"] is not None], default=None)}
        # ---- gate 1
        stop = self.batch(cid, s["family"], s["level"], s["seeds"])
        mine = self.seed_means(cid, s["level"])
        diffs = [mine[x] - pm[x] for x in s["seeds"] if x in mine]
        gain = sum(diffs) / len(diffs) if diffs else 0.0
        rec["gate1"] = {"scores": scores(s["level"]), "parent_by_instance": {x: round(pm[x], 4) for x in s["seeds"]}, "mean_improvement": round(gain, 4),
                        "passed": bool(not stop and len(diffs) == len(s["seeds"]) and gain > s["gate1_margin"])}
        rec["totals"] = totals()
        if stop or not rec["gate1"]["passed"]:
            combo["status"] = rec["outcome"] = "stopped in gate 1" if stop else f"eliminated in gate 1 (mean improvement {gain:+.3f}, needed above {s['gate1_margin']})"
            return stop
        # ---- gate 2
        combo["status"] = "gate 2"
        stop = self.batch(cid, s["family"], s["level"], s["seeds"])
        if not stop:
            stop = self.batch(cid, s["family"], s["hard_level"], s["hard_seeds"])
        mine = self.seed_means(cid, s["level"])
        m, p = self.mean(cid, s["level"]), self.mean(parent, s["level"])
        dropped = [x for x in s["seeds"] if x in mine and mine[x] < pm[x] - s["seed_drop"]]
        violations = lambda c: sum(1 for rs in self.state["combos"][c]["runs"].values() for r in rs if r["compliance"].get("violation"))  # noqa: E731
        n_runs = lambda c: max(1, sum(len(rs) for rs in self.state["combos"][c]["runs"].values()))  # noqa: E731
        worse = violations(cid) / n_runs(cid) > violations(parent) / n_runs(parent)
        rec["gate2"] = {"scores": scores(s["level"]), "mean": None if m is None else round(m, 4), "parent_mean": round(p, 4),
                        "instances_clearly_below_parent": len(dropped), "hard_level_scores": scores(s["hard_level"]),
                        "breaks_task_instructions_more_often": worse,
                        "accepted": bool(not stop and m is not None and m > p and not dropped and not worse)}
        rec["totals"] = totals()
        if stop or not rec["gate2"]["accepted"]:
            combo["status"] = rec["outcome"] = "stopped in gate 2" if stop else "not accepted in gate 2"
            return stop
        # ---- the check task, then the frontier
        combo["status"] = "check"
        stop = self.batch(cid, s["check_family"], s["check_level"], s["check_seeds"])
        cm = self.mean(cid, s["check_level"])
        rec["check"] = {"scores": scores(s["check_level"]), "mean": None if cm is None else round(cm, 4), "floor": s["check_floor"],
                        "passed": bool(not stop and cm is not None and cm >= s["check_floor"])}
        rec["totals"] = totals()
        if stop or not rec["check"]["passed"]:
            combo["status"] = rec["outcome"] = "stopped in the check" if stop else "accepted on T1 but below the floor on T2: not on the frontier"
            return stop
        combo["status"] = rec["outcome"] = "accepted: on the frontier"
        self.state["frontier"].append(cid)
        return ""

    def run(self, max_generations: int = 30) -> dict[str, Any]:
        while not self.state["stopped"] and self.state["generation"] < max_generations:
            rec = self.generation()
            self.log(json.dumps({k: rec.get(k) for k in ("generation", "parent", "changed", "outcome", "gate1", "gate2", "check", "totals", "tokens_used_so_far")}))
        return {"stopped": self.state["stopped"], "frontier": self.state["frontier"], "generations": self.state["generation"],
                "used_tokens": self.used_tokens(), "evolver": self.state["evolver"]}
