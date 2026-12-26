#!/usr/bin/env python3
"""Estimate for filtering the observation (docs/AGENTWORLD.md §7.4). Read-only; reruns nothing, starts no server.

The runs did not store the radius-64 observation each agent saw (the trajectory and the runner's observation log keep
a radius-1 one), so the size is reconstructed per call:

    observation_k ≈ n_in_k − history_k − chat_block_k − F_agent,
    F_agent = n_in_1 − observation_1 (measured 2026-12-24, outputs/aw_measure) − chat_block_1,

history_k = tokens of this agent's earlier tool calls and results as the runner log shows them (+8 per message).
The make-up of an observation comes from the same measurement: over 135 first-round observations, tokens ≈ core +
a·resources + b·mobs + c·players (least squares, R² printed). Filters are priced on that model:

* ``core only``         - keep position, inventory, status, portals (the fitted core): the upper bound;
* ``nearest 10 + 10``   - keep the 10 nearest resources and the 10 nearest mobs.

Removed tokens are priced at the input price with the program's counter. Whether agents would act the same with
less is not estimated.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import aw_measure_obs as OBS  # noqa: E402

MEASURE = ROOT / "outputs/aw_measure/20261224T223620Z/result.json"
PER_TOKEN_IN = 0.2 * 1e4  # units per input token (Sonnet priced as luna: 0.2 per million; cost = units / 1e4)
KEEP = 10


def main() -> int:
    m = json.loads(MEASURE.read_text())
    first: dict[tuple[int, str], dict] = {}
    xs, ys = [], []
    for t in m["tasks"]:
        n = int(t["task"].split("_")[1])
        for a in t["agents"]:
            first[(n, a["agent"])] = a
            xs.append([1, a["resources"], a["mobs_within_64"], a["players"]])
            ys.append(a["observation_tokens"])
    X, y = np.array(xs, float), np.array(ys, float)
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    r2 = 1 - ((y - X @ coef) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    core, per_res, per_mob, per_pl = coef

    acts = [json.loads(l) for l in open(ROOT / "outputs/aw_analysis/actions.jsonl")]
    calls = {}
    for d in (ROOT / "outputs/aw_records/aw-baseline").iterdir():
        rows = defaultdict(list)
        for line in (d / "calls.jsonl").read_text().splitlines():
            c = json.loads(line)
            if c.get("kind") == "executor":
                rows[c["agent"]].append(c)
        calls[d.name] = rows
    total_units = sum(c["units"] for r in calls.values() for v in r.values() for c in v)

    by = defaultdict(list)
    for a in acts:
        if a["run"].startswith("aw-baseline"):
            by[(a["run"], a["role"])].append(a)
    obs_tok = saved_core = saved_near = n_in_tot = 0.0
    shares, neg = [], 0
    per_group = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    for (run, role), rows in by.items():
        cs = calls[run][role]
        f = first[(rows[0]["task"], rows[0]["agent"])]
        hist = 0
        F = None
        res_frac = f["resources"] / max(1, f["resources"] + f["mobs_within_64"])
        for i, a in enumerate(rows):
            if i >= len(cs):
                break
            c = cs[i]
            if F is None:
                F = c["n_in"] - f["observation_tokens"] - c.get("chat_block_in", 0)
            o = c["n_in"] - hist - c.get("chat_block_in", 0) - F
            if o < core:
                neg += 1
                o = max(o, core)
            items = (o - core - per_pl * f["players"]) / ((per_res * res_frac) + per_mob * (1 - res_frac))
            r_k, m_k = items * res_frac, items * (1 - res_frac)
            kept = core + per_pl * f["players"] + per_res * min(KEEP, r_k) + per_mob * min(KEEP, m_k)
            obs_tok += o
            n_in_tot += c["n_in"]
            saved_core += o - core
            saved_near += max(0.0, o - kept)
            shares.append(o / c["n_in"])
            g = per_group[a["group"]]
            g[0] += c["units"]
            g[1] += o * PER_TOKEN_IN
            g[2] += (o - core) * PER_TOKEN_IN
            g[3] += max(0.0, o - kept) * PER_TOKEN_IN
            hist += OBS.ntok(a["call"]) + OBS.ntok(a["result"]) + 16
    out = {"fit": {"core": round(core), "per_resource": round(per_res, 1), "per_mob": round(per_mob, 1),
                   "per_player": round(per_pl, 1), "r2": round(r2, 4), "n": len(ys)},
           "calls": len(shares), "calls_clipped_to_core": neg,
           "observation_share_of_input_tokens": round(obs_tok / n_in_tot, 3),
           "observation_share_of_cost": round(obs_tok * PER_TOKEN_IN / total_units, 3),
           "saved_share_of_cost": {"core only (upper bound)": round(saved_core * PER_TOKEN_IN / total_units, 3),
                                   f"nearest {KEEP} resources + {KEEP} mobs": round(saved_near * PER_TOKEN_IN / total_units, 3)},
           "by_group": {g: {"observation": round(v[1] / v[0], 3), "core only": round(v[2] / v[0], 3),
                            f"nearest {KEEP}+{KEEP}": round(v[3] / v[0], 3)} for g, v in per_group.items()}}
    (ROOT / "outputs/aw_analysis/obs_filters.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
