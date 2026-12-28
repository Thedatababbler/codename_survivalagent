#!/usr/bin/env python3
"""Positive control for the e12 test (docs/AGENTWORLD.md section 9.6). Spends nothing: no model call, no run.

Checks: the variants' choice is reproducible from the manifest's names alone and only names test tasks; a test task or
its variant is refused without allow_test and resolves with it (files exist; none is opened); the frozen design
carries e12's sources unchanged and has exactly the four groups, 60 tasks, 2 runs; the driver refuses a changed
design on resume; the job order puts pi_0 first and interleaves the other groups by task; 3 x C limits pass the
ledger.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import aw_e12_test as T  # noqa: E402
import aw_test_variants as V  # noqa: E402
from survival import aw_score as S  # noqa: E402
from survival import cost as COST  # noqa: E402

checks: dict[str, bool] = {}
m = S.manifest()
tv = json.loads((S.SPLIT / "test_variants.json").read_text())["variants"]
checks["1 the variants' choice is reproduced from the manifest's names (seed 1227) and covers exactly the 30 test tasks"] = (
    V.choose(m) == tv and sorted(int(n) - 100 for n in tv) == sorted(m["test"]) and not set(int(n) - 100 for n in tv) & set(m["evo"]))
refused = []
for n in (m["test"][0], 100 + m["test"][0]):
    try:
        S.task_files(n)
        refused.append(False)
    except S.ScoreError:
        refused.append(True)
y, ck, u, key = S.task_files(100 + m["test"][0], allow_test=True)
checks["2 a test task and its variant are refused without allow_test; with it the variant's files resolve in the sealed test part"] = (
    all(refused) and y.is_file() and ck.is_file() and y.parent.name == "test" and key.endswith(("_v1", "_v2")))
y2, *_ = S.task_files(101, allow_test=True)
checks["3 an evolution variant still resolves to evo_variants"] = y2.parent.name == "evo_variants"
cfg = json.loads(T.CONFIG.read_text())
e12 = json.loads((ROOT / "outputs/aw_e12/state.json").read_text())
checks["4 the frozen design: 60 tasks (30 test + their variants), 2 runs, groups p0/g02/control/g06, sources equal e12's, allowance 4.6e8"] = (
    len(cfg["tasks"]) == 60 and cfg["main_tasks"] == sorted(m["test"]) and cfg["reps"] == 2 and list(cfg["groups"]) == ["p0", "g02", "control", "g06"]
    and all(cfg["groups"][g]["sources"] == e12["combos"][g]["sources"] for g in ("p0", "g02", "g06")) and cfg["max_tokens"] == 460_000_000
    and cfg["groups"]["g06"].get("reference_only") and cfg == T.build_config())
with tempfile.TemporaryDirectory() as td:
    T.OUT = Path(td)
    d = T.TestDriver(2, cfg)
    order = []
    d.pool = lambda jobs: order.append(jobs) or ""
    d.rows = lambda c, phase=None: [{"task": t, "cost": 1000.05} for t in cfg["tasks"]] if c == "p0" else []
    d.classify = lambda rows: {}
    d.run_all()
    first, second = order
    checks["5 pi_0's 120 runs come first; then 360 runs of g02/control/g06 interleaved by task"] = (
        len(first) == 120 and {j["combo"] for j in first} == {"p0"} and len(second) == 360
        and [j["combo"] for j in second[:6]] == ["g02", "control", "g06"] * 2 and second[0]["task"] == second[2]["task"])
    bad = dict(cfg, reps=3)
    try:
        T.TestDriver(2, bad)
        checks["6 a changed design is refused on resume"] = False
    except AssertionError:
        checks["6 a changed design is refused on resume"] = True
lims = [round(3 * c, 4) for c in (141010.7, 28839.3, 155204.9, 1000.05)]
ok = True
for x in lims:
    try:
        COST.units(x)
    except Exception:
        ok = False
checks["7 3 x C limits are taken by the ledger"] = ok
for k, v in checks.items():
    print("PASS" if v else "FAIL", k)
failed = [k for k, v in checks.items() if not v]
print(json.dumps({"failed": failed}))
raise SystemExit(1 if failed else 0)
