#!/usr/bin/env python3
"""Report of the "complete-check" probe (user instruction 2026-12-26, docs/AGENTWORLD.md §8.2). No model call.

Compares pi0_verify (outputs/aw_verify) with the 24 pi0-broadcast baseline runs (outputs/aw_baseline): per group SR,
PSR, rounds, cost; paired differences per task (task means over 3 repetitions, 8 pairs, t with 7 df). For every
intercepted complete (relay events.jsonl, event complete_intercepted): what the agent did next (complete again at once,
or other actions first, or no further turn), and whether the run then succeeded. Needs scripts/aw_analyze.py first.

    .venv/bin/python scripts/aw_verify_report.py [--json outputs/aw_verify/report.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import aw_report as R  # noqa: E402

METHOD = {"pi0": "pi_0 functions on each agent's own context; broadcast chat; complete ends the agent at once",
          "pi0_verify": "same as pi0, but an agent's first complete returns its own inventory + the objective text; "
                        "a second complete ends it (once per agent)"}


def rows_of(out: str, phase: str, group: str) -> list[dict]:
    s = json.loads((ROOT / out / "state.json").read_text())
    return [R.load_run(r.get("batch", "aw-baseline"), r["run"]) for r in s["runs"]
            if r["phase"] == phase and not r["lost"] and r["group"] == group]


def summarise(rs: list[dict]) -> dict:
    per = {}
    for t in sorted({r["task"] for r in rs}):
        tr = [r for r in rs if r["task"] == t]
        per[t] = {"runs": len(tr), "success": R.mean([float(r["success"]) for r in tr]), "psr": R.mean([r["psr"] for r in tr]),
                  "rounds": R.mean([r["rounds"] for r in tr]), "cost_mean": R.mean([r["cost"] for r in tr]),
                  "server_cost_mean": R.mean([r["server_cost"] for r in tr]),
                  "succ": [int(r["success"]) for r in sorted(tr, key=lambda x: x["rep"])],
                  "psr_list": [r["psr"] for r in sorted(tr, key=lambda x: x["rep"])],
                  "rounds_list": [r["rounds"] for r in sorted(tr, key=lambda x: x["rep"])]}
    return {"runs": len(rs), "SR": R.mean([float(r["success"]) for r in rs]), "PSR": R.mean([r["psr"] for r in rs]),
            "rounds": R.mean([r["rounds"] for r in rs]), "cost_per_task": R.mean([v["cost_mean"] for v in per.values()]),
            "server_cost_per_task": R.mean([v["server_cost_mean"] for v in per.values()]),
            "server_over_program": R.mean([r["ratio"] for r in rs]), "tokens": sum(r["tokens"] for r in rs),
            "calls": sum(r["calls"] for r in rs), "compactions": sum(r["compactions"] for r in rs),
            "over_window": sum(r["over_window"] for r in rs), "max_context": max(r["max_context"] for r in rs),
            "retries": sum(r["retries"] for r in rs), "warnings": sum(r["warnings"] for r in rs), "per_task": per}


def intercepts() -> list[dict]:
    acts = defaultdict(list)
    for line in open(ROOT / "outputs/aw_analysis/actions.jsonl"):
        a = json.loads(line)
        if a["group"] == "pi0_verify":
            acts[a["run"]].append(a)
    runs = {r["run"]: r for r in json.loads((ROOT / "outputs/aw_analysis/runs.json").read_text()) if r["batch"] == "aw-verify"}
    out = []
    for run, info in sorted(runs.items()):
        d = ROOT / "outputs/aw_records/aw-verify" / run
        ev = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines()] if (d / "events.jsonl").exists() else []
        roles = info["roles"]  # agent_k -> username
        by_user = {u: a for a, u in roles.items()}
        for e in ev:
            if e.get("event") != "complete_intercepted":
                continue
            ag = by_user.get(e["agent"], e["agent"])
            mine = [a for a in acts[run] if a["agent"] == ag]
            idx = next((i for i, a in enumerate(mine) if a["tool"] == "complete" and "[COMPLETION CHECK]" in a["result"]), None)
            after = mine[idx + 1:] if idx is not None else []
            first_complete_again = next((i for i, a in enumerate(after) if a["tool"] == "complete"), None)
            between = after[:first_complete_again] if first_complete_again is not None else after
            if not after:
                what = "no_further_turn"
            elif first_complete_again == 0:
                what = "complete_again_at_once"
            else:
                what = "acted_then_complete" if first_complete_again is not None else "acted_no_second_complete"
            out.append({"run": run, "task": info["task"], "rep": info["rep"], "agent": ag, "role": e["agent"],
                        "round": mine[idx]["round"] if idx is not None else None, "what": what,
                        "actions_between": len(between), "kinds_between": dict(Counter(a["kind"] for a in between)),
                        "tools_between": dict(Counter(a["tool"] for a in between)),
                        "run_success": bool(info["success"]), "run_psr": info["psr"],
                        "inventory_line": e["text"].split("Your own inventory now: ")[-1].split("\n")[0]})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args()
    base, ver = rows_of("outputs/aw_baseline", "baseline", "pi0"), rows_of("outputs/aw_verify", "verify", "pi0_verify")
    g = {"pi0": summarise(base), "pi0_verify": summarise(ver)}
    for k in g:
        g[k]["method"] = METHOD[k]
    pa, pb = g["pi0_verify"]["per_task"], g["pi0"]["per_task"]
    paired = {k: R.paired({t: v[k] for t, v in pa.items() if v[k] is not None}, {t: v[k] for t, v in pb.items() if v[k] is not None})
              for k in ("success", "psr", "rounds", "cost_mean")}
    ic = intercepts()
    s = json.loads((ROOT / "outputs/aw_verify/state.json").read_text())
    rep = {"used_tokens": s["used"], "stopped": s.get("stopped"), "finished": s.get("finished"),
           "lost": sum(r["lost"] for r in s["runs"] if r["phase"] == "verify"), "groups": g,
           "verify_minus_pi0": paired, "intercepts": ic, "intercept_summary": dict(Counter(x["what"] for x in ic))}
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("groups", "intercepts")}, indent=1))
    for k, v in g.items():
        print(k, {x: (round(y, 4) if isinstance(y, float) else y) for x, y in v.items() if x != "per_task"})
        for t, p in v["per_task"].items():
            print("  ", t, p["succ"], p["psr_list"], p["rounds_list"], round(p["cost_mean"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
