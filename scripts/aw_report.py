#!/usr/bin/env python3
"""AgentWorld baseline report (no model call): reads ``<out>/state.json`` and the run records.

Per group: success rate, reconstructed partial success (checkpoint_fraction_v1), mean rounds, cost per task (program
count and service count) with the spread of its 3 repetitions, chat messages per task, the share of cost that goes to
communication, how many calls hit the window, compactions; per task: the same; the paired differences pi0 - pi0_nocomm
(task means over the repetitions, 8 pairs, t with 7 degrees of freedom). C per task = pi0's mean program cost.

    .venv/bin/python scripts/aw_report.py --out outputs/aw_baseline [--json report.json]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from survival import aw_run as RUN  # noqa: E402
from survival import cost as COST  # noqa: E402

METHOD = {"none": "no context management; over the window an agent stops; broadcast chat",
          "pi0": "pi_0's decide/compact/remind on each agent's own context; broadcast chat",
          "pi0_nocomm": "pi_0's functions; communication cut (no chat, no transfer, no chat history, other players hidden)"}
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def load_run(batch: str, run: str) -> dict:
    d = RUN.RECORDS / batch / run
    res = json.loads((d / "result.json").read_text())
    calls = [json.loads(x) for x in (d / "calls.jsonl").read_text().splitlines()] if (d / "calls.jsonl").exists() else []
    prices = COST.load()
    pi, po = prices.of(res["model"])
    ex = [c for c in calls if c["kind"] == "executor"]
    sm = [c for c in calls if c["kind"] == "summary"]
    total = sum(c["units"] for c in ex + sm)
    server = sum(prices.cost(res["model"], int(c.get("server_in") or 0), int(c.get("server_out") or 0)) for c in ex + sm)
    chat_calls = sum(c["units"] for c in ex if c.get("tool") == "chat")
    chat_block = sum(int(c.get("chat_block_in") or 0) * pi for c in ex)
    rel = res.get("relay") or {}
    return {"run": run, "task": res["task"], "group": res["group"], "rep": res["rep"], "success": bool(res.get("success")),
            "psr": res.get("psr"), "rounds": res.get("rounds"), "cost": COST.shown(total), "server_cost": COST.shown(server),
            "ratio": (server / total) if total else None, "calls": len(ex), "summary_calls": len(sm),
            "chats": (rel.get("counts") or {}).get("chats", 0), "chat_actions": res.get("chat_actions", 0),
            "chat_call_share": chat_calls / total if total else 0.0, "chat_block_share": chat_block / total if total else 0.0,
            "over_window": (rel.get("counts") or {}).get("over_window", 0),
            "at_trigger": sum(1 for c in ex if (c.get("context") or 0) >= 0.75),
            "max_context": max([c.get("context") or 0 for c in ex] or [0]),
            "compactions": sum(a.get("compactions", 0) for a in (rel.get("agents") or {}).values()),
            "fallbacks": sum(a.get("fallbacks", 0) for a in (rel.get("agents") or {}).values()),
            "tokens": sum(int(c.get("server_in") or 0) + int(c.get("server_out") or 0) for c in ex + sm),
            "multi_tool_calls": (rel.get("counts") or {}).get("multi_tool_calls", 0),
            "retries": len((d / "service_retries.jsonl").read_text().splitlines()) if (d / "service_retries.jsonl").exists() else 0,
            "warnings": len(res.get("server_log_denials") or [])}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def sd(xs):
    xs = [x for x in xs if x is not None]
    return st.stdev(xs) if len(xs) > 1 else 0.0


def paired(a: dict[int, float], b: dict[int, float]) -> dict:
    ks = sorted(set(a) & set(b))
    d = [a[k] - b[k] for k in ks]
    n = len(d)
    if n < 2:
        return {"n": n}
    m, s = mean(d), sd(d)
    se = s / math.sqrt(n)
    t = T975.get(n - 1, 1.96)
    return {"n": n, "diff": round(m, 4), "se": round(se, 4), "ci95": [round(m - t * se, 4), round(m + t * se, 4)]}


def report(out: Path) -> dict:
    s = json.loads((out / "state.json").read_text())
    rows = [load_run(r.get("batch", "aw-baseline"), r["run"]) for r in s["runs"] if r["phase"] == "baseline" and not r["lost"]]
    groups: dict = {}
    for g in ("none", "pi0", "pi0_nocomm"):
        rs = [r for r in rows if r["group"] == g]
        if not rs:
            continue
        tasks = sorted({r["task"] for r in rs})
        per_task = {}
        for t in tasks:
            tr = [r for r in rs if r["task"] == t]
            costs = [r["cost"] for r in tr]
            per_task[t] = {"runs": len(tr), "success": mean([float(r["success"]) for r in tr]), "psr": mean([r["psr"] for r in tr]),
                           "rounds": mean([r["rounds"] for r in tr]), "cost_mean": mean(costs), "cost_min": min(costs),
                           "cost_max": max(costs), "cost_sd": round(sd(costs), 1),
                           "cost_cv": round(sd(costs) / mean(costs), 3) if mean(costs) else None,
                           "server_cost_mean": mean([r["server_cost"] for r in tr]),
                           "chats": mean([r["chats"] for r in tr]), "chat_call_share": mean([r["chat_call_share"] for r in tr]),
                           "chat_block_share": mean([r["chat_block_share"] for r in tr]), "over_window": sum(r["over_window"] for r in tr),
                           "at_trigger": sum(r["at_trigger"] for r in tr), "compactions": sum(r["compactions"] for r in tr),
                           "max_context": max(r["max_context"] for r in tr)}
        groups[g] = {"method": METHOD[g], "runs": len(rs), "SR": mean([float(r["success"]) for r in rs]),
                     "PSR": mean([r["psr"] for r in rs]), "psr_missing": sum(r["psr"] is None for r in rs),
                     "rounds": mean([r["rounds"] for r in rs]), "cost_per_task": mean([v["cost_mean"] for v in per_task.values()]),
                     "server_cost_per_task": mean([v["server_cost_mean"] for v in per_task.values()]),
                     "server_over_program": mean([r["ratio"] for r in rs]),
                     "mean_cost_cv": mean([v["cost_cv"] for v in per_task.values()]),
                     "chats_per_task": mean([v["chats"] for v in per_task.values()]),
                     "chat_call_share": mean([r["chat_call_share"] for r in rs]), "chat_block_share": mean([r["chat_block_share"] for r in rs]),
                     "calls": sum(r["calls"] for r in rs), "over_window": sum(r["over_window"] for r in rs),
                     "at_trigger": sum(r["at_trigger"] for r in rs), "compactions": sum(r["compactions"] for r in rs),
                     "summary_calls": sum(r["summary_calls"] for r in rs), "fallbacks": sum(r["fallbacks"] for r in rs),
                     "multi_tool_calls": sum(r["multi_tool_calls"] for r in rs), "retries": sum(r["retries"] for r in rs),
                     "max_context": max(r["max_context"] for r in rs), "tokens": sum(r["tokens"] for r in rs),
                     "warnings": sum(r["warnings"] for r in rs), "per_task": per_task}
    comp = {}
    if "pi0" in groups and "pi0_nocomm" in groups:
        a, b = groups["pi0"]["per_task"], groups["pi0_nocomm"]["per_task"]
        for k in ("success", "psr", "rounds", "cost_mean"):
            comp[k] = paired({t: v[k] for t, v in a.items() if v[k] is not None}, {t: v[k] for t, v in b.items() if v[k] is not None})
    C = {t: v["cost_mean"] for t, v in groups.get("pi0", {}).get("per_task", {}).items()}
    lost = [r for r in s["runs"] if r["phase"] == "baseline" and r["lost"]]
    return {"used_tokens": s["used"], "runs": len(rows), "lost_runs": len(lost), "smoke": s.get("smoke"), "groups": groups,
            "pi0_minus_pi0_nocomm": comp, "C": C, "stopped": s.get("stopped"), "finished": s.get("finished")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    r = report(ROOT / a.out)
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k != "groups"}, indent=1))
    for g, v in r["groups"].items():
        print(g, json.dumps({k: x for k, x in v.items() if k != "per_task"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
