#!/usr/bin/env python3
"""The spending check of a recorded generation of e9 judged again under a rule changed afterwards (user decision
2026-12-11: a cost up to 5% above the parent's passes). No run is made. What the check said before stays in the
record (``outcome_before``, ``passed_before``), and the change is written to ``interventions`` of the state.

    python scripts/cb_e9_rejudge.py --out outputs/cb_evo/e9 --generation g08 --why "<the decision>"
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rejudge(st: dict, gen: str, slack: float, why: str) -> dict:
    rec = next(h for h in st["history"] if h["generation"] == gen)
    sc = rec.get("spending_check")
    if not sc or sc.get("passed") or "accepted in gate 2" not in rec.get("outcome", ""):
        raise SystemExit(f"{gen}: not a generation that was accepted in gate 2 and did not pass the spending check")
    mine, base = sc["candidate"], sc["parent"]
    ok = bool(mine["score"] >= base["score"] - sc["score_may_drop_by"] - 1e-12 and mine["cost"] <= base["cost"] * (1 + slack))
    if not ok:
        raise SystemExit(f"{gen}: does not pass under the changed rule either")
    if rec["parent"] != st["frontier"][-1] or st.get("pending"):
        raise SystemExit(f"{gen}: its parent is not the last of the frontier, or a generation is pending")
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rec["outcome_before"], sc["passed_before"] = rec["outcome"], False
    sc["cost_may_exceed_by"], sc["passed"] = slack, True
    rec["outcome"] = "accepted: on the frontier"
    rec["rejudged"] = {"time": now, "why": why}
    st["frontier"].append(gen)
    st["combos"][gen]["status"] = rec["outcome"]
    rec["frontier_after"] = list(st["frontier"])
    st.setdefault("interventions", []).append({"time": now, "generation": gen, "what": f"spending check: a cost up to {slack:.0%} above the parent's passes (before: not above the parent's)",
                                               "before": rec["outcome_before"], "after": rec["outcome"], "why": why,
                                               "note": "the count of generations in a row that left the frontier as it was is left as the loop wrote it"})
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--generation", required=True)
    ap.add_argument("--why", required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    slack = float(json.loads((ROOT / "configs" / "cb_evolution_e9.json").read_text())["settings"]["spend_cost_slack"])
    st = json.loads((out / "state.json").read_text())
    rec = rejudge(st, a.generation, slack, a.why)
    (out / "state.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
    (out / "generations" / a.generation / "generation.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps({"generation": a.generation, "outcome_before": rec["outcome_before"], "outcome": rec["outcome"], "frontier": st["frontier"], "spending_check": rec["spending_check"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
