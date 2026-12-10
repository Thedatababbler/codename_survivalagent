#!/usr/bin/env python3
"""What a report on a generation of e9 needs, from the state file alone (no quota; user decisions 2026-12-07 and
2026-12-08, docs/CONTEXTBENCH.md section 33).

    python scripts/cb_e9_report.py --out outputs/cb_evo/e9 [--generation g03]

Per combination (the candidate of the generation and its parent): the mean of every kind of task and the score, the
share of the gap to a full score that the candidate closes, the difference to the parent instance by instance
(every sudoku instance on a line of its own), operations delivered, folds, handoffs and failed handoffs, cost, the
runs with a reply longer than what was reserved. It also says when two generations in a row passed gate 1 and were
turned down in gate 2.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def figures(st: dict, cid: str) -> dict:
    tasks = st["settings"]["tasks"]
    runs = st["combos"][cid]["runs"]
    kinds: dict[str, list[float]] = {}
    inst, by_task = {}, {}
    for t, x in tasks.items():
        tot = {"runs": 0, "delivered": 0, "operations": 0, "folds": 0, "handoffs": 0, "handoffs_failed": 0, "cost": 0.0, "prompt_tokens": 0, "long_replies": 0,
               "broke_task_instructions": 0, "fell_back": 0}
        for i, seed in enumerate(x["seeds"], 1):
            rs = runs.get(f"{x['level']}:{seed}", [])
            if not rs:
                continue
            m = mean([r["reward"] for r in rs])
            inst[f"{t}-I{i}"] = {"mean": round(m, 4), "runs": [r["reward"] for r in rs]}
            kinds.setdefault(x["kind"], []).append(m)
            for r in rs:
                n = r["note"]
                tot["runs"] += 1
                tot["delivered"] += r["delivered"]
                tot["operations"] += r["ops_total"]
                tot["folds"] += n["compactions"]
                tot["handoffs"] += n["handoffs"]
                tot["handoffs_failed"] += n["handoffs_failed"]
                tot["cost"] += r["cost"]
                tot["prompt_tokens"] += r["prompt_tokens"]
                tot["long_replies"] += n.get("replies_longer_than_reserved", 0)
                tot["broke_task_instructions"] += bool(n.get("broke_task_instructions"))
                tot["fell_back"] += n.get("fell_back_to_baseline", 0)
        tot["cost"] = round(tot["cost"], 1)
        by_task[t] = tot
    km = {k: round(mean(v), 4) for k, v in kinds.items()}
    return {"kind_means": km, "score": round(mean(list(km.values())), 4) if km else None, "instances": inst, "by_task": by_task}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--generation", default="")
    a = ap.parse_args()
    st = json.loads((Path(a.out) / "state.json").read_text())
    hist = st["history"]
    out: dict = {"frontier": st["frontier"], "generation": st["generation"], "no_change": st["no_change"], "stopped": st["stopped"],
                 "lost": len(st.get("lost", [])), "long_replies": st.get("long_replies", []),
                 "fallback_batches": st.get("fallback_batches", [])}
    used = sum(r["prompt_tokens"] for c in st["combos"].values() for rs in c["runs"].values() for r in rs) + sum(x["tokens_counted"] for x in st.get("lost", []))
    out["prompt_tokens_used"] = {"runs": used, "cap": st["settings"]["max_tokens"]}
    recs = [h for h in hist if not a.generation or h["generation"] == a.generation]
    if recs:
        h = recs[-1]
        cid, parent = h["generation"], h["parent"]
        out["record"] = {k: h.get(k) for k in ("generation", "parent", "changed", "prediction", "analysis", "outcome", "gate1", "gate2", "spending_check", "frontier_after")}
        if cid in st["combos"]:
            c, p = figures(st, cid), figures(st, parent)
            out["candidate"], out["parent"] = c, p
            out["difference_by_kind"] = {k: round(c["kind_means"][k] - p["kind_means"][k], 4) for k in c["kind_means"]}
            out["gap_closed"] = {**{k: round((c["kind_means"][k] - p["kind_means"][k]) / (1 - p["kind_means"][k]), 4) for k in c["kind_means"] if p["kind_means"][k] < 1},
                                 "score": round((c["score"] - p["score"]) / (1 - p["score"]), 4)}
            out["difference_by_instance"] = {i: round(v["mean"] - p["instances"][i]["mean"], 4) for i, v in c["instances"].items() if i in p["instances"]}
    else:
        out["parent"] = figures(st, st["frontier"][-1])
    turned = [bool((h.get("gate1") or {}).get("passed")) and not (h.get("gate2") or {}).get("accepted", False) and "gate 2" in str(h.get("outcome", "")) for h in hist]
    out["gate1_passed_then_gate2_refused"] = [h["generation"] for h, t in zip(hist, turned) if t]
    out["ALERT_two_in_a_row"] = any(x and y for x, y in zip(turned, turned[1:]))
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
