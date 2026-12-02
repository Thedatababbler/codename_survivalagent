"""Scoring, on the sealed side (docs/survival_local_handoff.md 2.6): the judge model reads a question, the sealed
answer and the session's final answer, and says whether the answer is correct.

Runs after the sessions, as a stage of its own (another model may have to be served for it). It writes only
per-question verdicts and summary numbers: no answer, no question text, nothing of the judge's reasoning. The
judge's model, prompt (by hash) and sampling settings are fixed by the configuration and recorded with every
scoring. Its calls are booked on a budget of their own, never on a session's.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from survival.lh import bcp as BCP
from survival import cost as COST
from survival.lh.backends import Client, OutOfBudget
from survival.lh.budget import Budget

VERDICT = re.compile(r"correct\s*:\s*\**\s*(yes|no)\b", re.I)


def verdict(reply: str) -> bool | None:
    m = VERDICT.findall(reply)
    return None if not m else m[-1].lower() == "yes"


def judge_run(run_dir: Path, ds: BCP.Dataset, client: Client, *, token_cap: float) -> dict[str, Any]:
    """Judge every session of a run that has a result and no verdicts yet; returns the run's summary."""
    run_dir = Path(run_dir)
    prompt = BCP.judge_prompt(ds)
    budget = Budget("judge", COST.units(token_cap, "the judge's cap"))       # in cost (the judge's prices), as every budget
    role = client.role("judge")
    for res_file in sorted(run_dir.glob("*/result.json")):
        out = res_file.with_name("judged.json")
        if out.is_file():
            continue
        res = json.loads(res_file.read_text(encoding="utf-8"))
        ids = [q["id"] for q in res["questions"]]
        gold = BCP.answers(ds, ids)
        rows = []
        for q in res["questions"]:
            row = {"position": q["position"], "id": q["id"], "status": q["status"], "correct": False, "judged": False}
            if q["status"] == "answered" and q["answer"].strip():
                text = prompt.format(question=gold[q["id"]]["text"], response=q["answer"], correct_answer=gold[q["id"]]["answer"])
                try:
                    reply, _, _ = client.call("judge", [{"role": "user", "content": text}], budget, meta={"session": res_file.parent.name})
                except OutOfBudget:
                    raise RuntimeError("the judge's cap is used up; raise it and run the stage again") from None
                v = verdict(reply)
                row.update(correct=bool(v), judged=True, unparsed=v is None)
            rows.append(row)
        out.write_text(json.dumps({"judge": role.public(), "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                                   "questions": rows}, indent=1), encoding="utf-8")
    return summarize(run_dir, ds)


def summarize(run_dir: Path, ds: BCP.Dataset | None = None) -> dict[str, Any]:
    """Numbers only: accuracy, the share not answered, by position in a chain and by stratum (when the dataset has
    one), and how the budget was used up along the positions."""
    run_dir = Path(run_dir)
    sessions = []
    for res_file in sorted(run_dir.glob("*/result.json")):
        j = res_file.with_name("judged.json")
        if j.is_file():
            sessions.append((json.loads(res_file.read_text(encoding="utf-8")), json.loads(j.read_text(encoding="utf-8"))))
    by_pos: dict[int, dict[str, float]] = {}
    by_stratum: dict[str, dict[str, float]] = {}
    total = {"questions": 0, "correct": 0, "unanswered": 0, "unparsed": 0}
    for res, judged in sessions:
        strata = BCP.strata(ds, [q["id"] for q in res["questions"]]) if ds is not None else {}
        for q, v in zip(res["questions"], judged["questions"]):
            total["questions"] += 1
            total["correct"] += int(v["correct"])
            total["unanswered"] += int(q["status"] != "answered")
            total["unparsed"] += int(bool(v.get("unparsed")))
            p = by_pos.setdefault(q["position"], {"n": 0, "correct": 0, "unanswered": 0, "cumulative_share": 0.0})
            p["n"] += 1
            p["correct"] += int(v["correct"])
            p["unanswered"] += int(q["status"] != "answered")
            p["cumulative_share"] += float(q["cumulative_share"])
            s = strata.get(q["id"]) or ""
            if s:
                b = by_stratum.setdefault(s, {"n": 0, "correct": 0, "unanswered": 0})
                b["n"] += 1
                b["correct"] += int(v["correct"])
                b["unanswered"] += int(q["status"] != "answered")
    rate = lambda a, b: round(a / b, 4) if b else None  # noqa: E731
    n = total["questions"]
    mean = lambda key: round(sum(r[0]["tokens"][key] if key in r[0]["tokens"] else r[0]["counts"][key] for r in sessions) / len(sessions), 2) if sessions else None  # noqa: E731
    summary = {"sessions": len(sessions), **total, "accuracy": rate(total["correct"], n), "unanswered_rate": rate(total["unanswered"], n),
               "by_position": {str(k): {"n": int(v["n"]), "accuracy": rate(v["correct"], v["n"]), "unanswered_rate": rate(v["unanswered"], v["n"]),
                                        "mean_cumulative_budget_share": rate(v["cumulative_share"], v["n"])} for k, v in sorted(by_pos.items())},
               "by_stratum": {k: {"n": int(v["n"]), "accuracy": rate(v["correct"], v["n"]), "unanswered_rate": rate(v["unanswered"], v["n"])}
                              for k, v in sorted(by_stratum.items())},
               "mean_cost": round(sum(r[0]["cost"]["session"] for r in sessions) / len(sessions), 4) if sessions else None,
               "mean_tokens": mean("session"), "mean_subagent_tokens": mean("subagents"), "mean_folds": mean("folds"),
               "mean_handoffs": mean("handoffs"), "mean_truncations": mean("truncations")}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary
